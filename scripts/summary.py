"""Reads the result files and summarizes them in percent. Used by make_tables.py and plot_data.py."""

import json
import pathlib

import numpy as np

results = pathlib.Path(__file__).resolve().parents[1] / "results"
read = lambda pattern: [json.load(open(f)) for f in sorted(results.glob(pattern))]

NETS = ("edl", "iedl", "redl", "reedl")
METHODS = (
    "original",
    "temperature scaling",
    "one tuned prior",
    "isotonic regression",
    "histogram binning",
    "network temperature",
    "isotonic prior",
    "DAC",
    "LATES",
    "M-EDL",
)
O, TS, ONE, ISO, BIN, PTS, ISP, DAC, LATES, M = METHODS
WEIGHTS = ("0", "0.125", "0.25", "0.5", "1", "2")  # weights of the perturbed copies in the fit
THRESHOLDS = (0.8, 0.9, 0.95)

R = {n: read(n + "_1*.json") for n in NETS}  # one file per training run
FEW = {n: read(f"few_images_{n}_*.json") for n in NETS}
A = {n: json.load(open(results / f"analysis_{n}.json")) for n in NETS}


def clean(r, q):
    """Score q on the clean test images."""
    return r["clean"][q]


def corrupted(r, q):
    """Score q on the corrupted test images, mean over the severities 1 to 5."""
    return np.mean(r["corrupted"][q])


def pick(r, m, w="0.5"):
    """Scores of a compared method or of a variant of the ablation study."""
    return r[w][m] if m in r[w] else r["ablation"][m]


def runs(score, n="reedl"):
    """One value in percent per training run of a network."""
    return 100 * np.array([score(r) for r in R[n]])


def gain(r, part, t=0.9):
    """Net benefit per image of accepting every label with a confidence above the threshold t.

    Every accepted right label counts 1, and every accepted wrong label counts -t / (1 - t).
    """
    a, k = (part(r, q) for q in (f"accepted_{t}", f"accepted_right_{t}"))
    return k - t / (1 - t) * (a - k)


def ranking(r, s):
    """AUPR of clean against out-of-distribution images (s is "svhn" or "c100") as in the Re-EDL article.

    Methods that return an opinion rank the images by the uncertainty, all others by the confidence.
    """
    return r["clean"].get(s + "_ranking_by_uncertainty", r["clean"][s + "_ranking"])


def c(m, q, n="reedl", w="0.5"):
    """Mean score of the method m on the clean images, for the weight w of the perturbed copies."""
    return runs(lambda r: clean(pick(r, m, w), q), n).mean()


def d(m, q, n="reedl", w="0.5"):
    """Mean score of the method m on the corrupted images, for the weight w of the perturbed copies."""
    return runs(lambda r: corrupted(pick(r, m, w), q), n).mean()


def sev(m, s, q="ece"):
    """Mean score of the method m at one severity."""
    return runs(lambda r: r["0.5"][m]["corrupted"][q][s - 1]).mean()


def few(m, k, q="ece", n="reedl"):
    """Mean score of the method m on the clean images after a fit with k labeled images."""
    return 100 * np.mean([r["0.5"][str(k)][m][q] for r in FEW[n]])


def prior(s):
    """Percentiles 5, 25, 50, 75, and 95 of the prior strength.

    s is a severity, 0 for clean images, "svhn", or "c100".
    """
    part = lambda r: (
        r["clean"]["prior" if s == 0 else s + "_prior"]
        if s in (0, "svhn", "c100")
        else r["corrupted"]["prior"][s - 1]
    )
    return np.mean([part(r["0.5"][M]) for r in R["reedl"]], 0)
