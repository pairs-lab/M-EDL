"""M-EDL, calibrated confidence for image recognition from several opinions of one network."""

from .baselines import (
    fit_all,
    fit_dac,
    fit_ensemble,
    fit_lates,
    fit_network_temperature,
    fit_one_number,
    isotonic_prior,
    label,
    temperature,
    top_label,
)
from .data import CORRUPTIONS, PRIOR, K, draw_copies, fit_set, flat, load, take
from .fusion import fit_correlation, fuse
from .method import disagreement, fit_medl, lbfgs
from .metrics import brier, ece, nll, reliability
from .opinion import evidence, probs, uncertainty

__all__ = [
    "CORRUPTIONS",
    "brier",
    "disagreement",
    "draw_copies",
    "ece",
    "evidence",
    "fit_all",
    "fit_correlation",
    "fit_dac",
    "fit_ensemble",
    "fit_lates",
    "fit_medl",
    "fit_network_temperature",
    "fit_one_number",
    "fit_set",
    "flat",
    "fuse",
    "isotonic_prior",
    "K",
    "label",
    "lbfgs",
    "load",
    "nll",
    "PRIOR",
    "probs",
    "reliability",
    "take",
    "temperature",
    "top_label",
    "uncertainty",
]
