"""Experiment controls. Each ablation changes one field."""

import math
from dataclasses import dataclass

BUDGETS = (32, 64, 96, 128, 192, 256, 384, 512)
LABELS = ("blank_margin", "table", "dense_text", "figure_chart", "heading_cap")
PRIORS = dict(zip(LABELS, (0, 2.35, 1.75, 1.50, 0.80)))


@dataclass(frozen=True)
class LayoutRules:
    ink_level: int = 225
    line_length: int = 21
    blank_ink: float = 0.018
    blank_saliency: float = 0.08
    line_fraction: float = 0.012
    figure_chroma: float = 18
    figure_entropy: float = 0.50
    heading_ink: float = 0.15

    def __post_init__(self):
        if not 1 <= self.line_length <= 448 or not 0 <= self.ink_level <= 255:
            raise ValueError("invalid morphology parameters")
        for value in (
            self.blank_ink,
            self.blank_saliency,
            self.line_fraction,
            self.figure_entropy,
            self.heading_ink,
        ):
            if not 0 <= value <= 1:
                raise ValueError("fractional thresholds must be in [0,1]")
        if not 0 <= self.figure_chroma <= 255:
            raise ValueError("invalid chroma threshold")


@dataclass(frozen=True)
class Config:
    budget: int = 128
    gamma: float = 0.60
    priors: bool = True
    registers: bool = True
    saliency: bool = True
    orthogonal: bool = True
    consolidate: bool = True
    mixed_precision: bool = True
    tau: float = 0.78
    rules: LayoutRules = LayoutRules()

    def __post_init__(self):
        if type(self.budget) is not int or self.budget not in BUDGETS:
            raise ValueError(f"budget must be one of {BUDGETS}")
        if not math.isfinite(self.gamma) or self.gamma < 0 or not 0 <= self.tau <= 1:
            raise ValueError("invalid exponent or similarity threshold")
        for name in (
            "priors",
            "registers",
            "saliency",
            "orthogonal",
            "consolidate",
            "mixed_precision",
        ):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"{name} must be boolean")


def configured(values):
    values = dict(values or {})
    return Config(rules=LayoutRules(**values.pop("rules", {})), **values)
