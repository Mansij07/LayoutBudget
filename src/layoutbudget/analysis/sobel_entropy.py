"""Compute bounded patch statistics and connected regions on the visual grid."""

from dataclasses import dataclass

import cv2
import numpy as np

from layoutbudget.config import LABELS, LayoutRules
from layoutbudget.preprocessing.image_loader import page_pixels


@dataclass
class Region:
    id: int
    label: str
    patches: np.ndarray
    bbox: tuple[int, int, int, int]
    entropy: float
    saliency: float


@dataclass
class Layout:
    labels: np.ndarray
    assignment: np.ndarray
    entropy: np.ndarray
    saliency: np.ndarray
    regions: list[Region]


def tiles(array):
    return array.reshape(32, 14, 32, 14).transpose(0, 2, 1, 3).reshape(1024, 196)


def patch_mean(array):
    return tiles(array).mean(axis=1, dtype=np.float32).reshape(32, 32)


def gradient_entropy(magnitude):
    codes = np.minimum((tiles(magnitude) * (16 / (1020 * np.sqrt(2)))).astype(np.int32), 15)
    counts = np.bincount((codes + 16 * np.arange(1024)[:, None]).ravel(), minlength=16384)
    probs = counts.reshape(1024, 16).astype(np.float32) / 196
    return -(probs * np.log2(np.maximum(probs, 1 / 196))).sum(axis=1) / 4


def analyze(image, rules: LayoutRules = LayoutRules()) -> Layout:
    rgb = page_pixels(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)
    magnitude = cv2.magnitude(dx, dy)
    entropy = gradient_entropy(magnitude)
    saliency = patch_mean(magnitude)
    saliency /= max(float(saliency.max()), 1e-8)
    ink = (gray < rules.ink_level).astype(np.uint8)
    coverage = patch_mean(ink)
    chroma = patch_mean(np.ptp(rgb, axis=2))
    openings = []
    for shape in ((1, rules.line_length), (rules.line_length, 1)):
        opened = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(shape, np.uint8))
        openings.append(opened)
    # A filled rectangle survives both openings. Count direction-exclusive
    # pixels so a solid logo cannot be mistaken for intersecting table rules.
    lines = [
        cv2.blur(patch_mean((a > b).astype(np.uint8)), (3, 3)) > rules.line_fraction
        for a, b in (openings, openings[::-1])
    ]
    labels = np.full((32, 32), 2, np.uint8)
    labels[coverage < rules.heading_ink] = 4
    labels[(chroma > rules.figure_chroma) | (entropy.reshape(32, 32) > rules.figure_entropy)] = 3
    labels[lines[0] & lines[1]] = 1
    labels[(coverage < rules.blank_ink) & (saliency < rules.blank_saliency)] = 0
    assignment = np.empty(1024, np.int32)
    regions = []
    for category, label in enumerate(LABELS):
        count, components = cv2.connectedComponents(
            (labels == category).astype(np.uint8), connectivity=8
        )
        for component in range(1, count):
            ids = np.flatnonzero(components.ravel() == component)
            y, x = np.divmod(ids, 32)
            rid = len(regions)
            assignment[ids] = rid
            bbox = (int(x.min()), int(y.min()), int(x.max() + 1), int(y.max() + 1))
            regions.append(
                Region(
                    rid,
                    label,
                    ids,
                    bbox,
                    float(entropy[ids].mean()),
                    float(saliency.ravel()[ids].mean()),
                )
            )
    return Layout(labels, assignment.reshape(32, 32), entropy, saliency.ravel(), regions)
