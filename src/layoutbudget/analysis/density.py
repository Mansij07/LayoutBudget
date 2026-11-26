"""Equation 5, with optional semantic priors."""

from layoutbudget.config import PRIORS


def density(region, gamma: float = 0.60, priors: bool = True) -> float:
    if not len(region.patches):
        return 0.0
    base = 0.5 * (region.entropy + region.saliency) * len(region.patches) ** gamma
    return base * (PRIORS[region.label] if priors else 1.0)
