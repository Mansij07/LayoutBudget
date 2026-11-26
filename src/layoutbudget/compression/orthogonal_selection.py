"""Incrementally maintain the maximum overlap with selected anchors (Eqs. 7–9)."""

import numpy as np


def select(vectors, entropy, saliency, count, config, cells=None):
    vectors = np.asarray(vectors, dtype=np.float32)
    if not 0 <= count <= len(vectors):
        raise ValueError("anchor count exceeds region capacity")
    if count == 0:
        return vectors[:0], [], []
    if count == len(vectors):
        anchors = list(range(count))
        return vectors.copy(), anchors, [[a] for a in anchors]
    norms = np.linalg.norm(vectors, axis=1)
    unit = vectors / (norms[:, None] + 1e-8)
    weight = 0.10 * norms / max(float(norms.max()), 1e-8)
    if config.saliency:
        weight += 0.45 * entropy + 0.45 * saliency
    anchors = []
    available = np.ones(len(unit), dtype=bool)
    overlap = np.zeros(len(unit), np.float32)
    for _ in range(count):
        score = weight * np.maximum(0.05, 1 - 0.85 * overlap)
        anchor = int(np.argmax(np.where(available, score, -np.inf)))
        anchors.append(anchor)
        available[anchor] = False
        if config.orthogonal:
            cosine = np.einsum("ij,j->i", unit, unit[anchor])
            np.maximum(overlap, np.abs(cosine), out=overlap)
    out = vectors[anchors].copy()
    members = [[a] for a in anchors]
    if config.consolidate:
        similarities = unit @ unit[anchors].T
        if cells is not None:
            cells = np.asarray(cells)
            similarities[cells[:, None] != cells[anchors][None, :]] = -np.inf
        nearest = similarities.argmax(axis=1)
        # Equal embeddings can have multiple nearest anchors. Keep each anchor's own vote.
        nearest[anchors] = np.arange(count)
        for i, a in enumerate(anchors):
            ids = np.flatnonzero((nearest == i) & (similarities[:, i] > config.tau))
            if len(ids) and weight[ids].sum() > 0:
                out[i] = np.average(vectors[ids], axis=0, weights=weight[ids])
                members[i] = ids.tolist()
    return out, anchors, members
