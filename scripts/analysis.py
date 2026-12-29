"""Tests the analysis of the prior strength on real images (Fig. 3).

usage: analysis.py OUTPUT_DIR NETWORK

The images of all five training runs are put into groups. The ideal prior strength of a group makes its mean
confidence equal to its accuracy. Every group also has the prior strength with the lowest Brier score
(Proposition 3).
network  groups by the total evidence that the network returns, one group per factor of two
M-EDL    groups by the novelty in steps of 0.25, with the evidence, labels, and prior strength of M-EDL
The set "all" joins the clean and the corrupted images. "novelty at equal evidence" divides every group of
"network" for this set into thirds by the novelty, and "evidence at equal novelty" divides every group of
"M-EDL" into thirds by the evidence.
"""

import json
import pathlib
import sys

import numpy as np
import torch
from torch.nn.functional import softplus

from medl import PRIOR, K, fit_medl, fit_set, flat, load


def ideal(top, E, ok):
    """Ideal prior strength of a group of images with the evidence top of the label and the total evidence
    E, 0 if every value is too large and infinity if every value is too small.
    """
    a = ok.mean()
    confidence = lambda k: ((top + k) / (E + K * k)).mean()
    if confidence(0.0) <= a:
        return 0.0
    if a <= 1 / K:
        return float("inf")
    lo, hi = np.log(1e-9), np.log(1e12)
    for _ in range(80):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if confidence(np.exp(m)) > a else (lo, m)
    return float(np.exp(lo))


def lowest_brier(E, S, T):
    """Shared prior strength of a group of images with the lowest Brier score.

    With v = 1 - u, the score of an image is v^2 S - 2 v T + 1 - 1 / K, where S = sum q_k^2 - 1 / K and T
    = q_true - 1 / K.
    """
    score = lambda x: np.mean((v := E / (E + K * np.exp(x))) * (v * S - 2 * T))
    lo, hi = np.log(1e-5), np.log(1e5)
    for _ in range(3):
        x = np.linspace(lo, hi, 60)
        i = int(np.argmin([score(a) for a in x]))
        lo, hi = x[max(i - 1, 0)], x[min(i + 1, 59)]
    return float(np.exp((lo + hi) / 2))


if __name__ == "__main__":
    folder, net, res, V = (
        sys.argv[1],
        sys.argv[2],
        pathlib.Path(__file__).resolve().parents[1] / "results",
        {},
    )
    torch.set_num_threads(1)
    strength = {}
    for seed in range(1000, 1005):
        D = load(folder, net, seed)
        y = D["test"]["y"]
        f = fit_medl(fit_set(D), PRIOR[net])
        sets = {"clean": (D["test"], y)} | {
            f"severity {s + 1}": (flat({q: v[:, s] for q, v in D["c10c"].items()}, 2), y[:2000].repeat(19))
            for s in range(5)
        }
        for name, (X, Y) in sets.items():
            P, e, k = f(X)
            own = softplus(X["z"])
            for kind, e, h in (("network", own, X["z"].argmax(1)), ("M-EDL", e, P.argmax(1))):
                e = e.double()
                E = e.sum(1)
                q = e / E.clamp_min(1e-12)[:, None]
                own_k = k.double() if kind == "M-EDL" else torch.full_like(E, PRIOR[net])
                top = e.gather(1, h[:, None])[:, 0]
                V.setdefault((kind, name), []).append(
                    torch.stack(
                        [
                            top,
                            E,
                            (h == Y).double(),
                            own_k.log(),
                            (q**2).sum(1) - 1 / K,
                            q.gather(1, Y[:, None])[:, 0] - 1 / K,
                            f.novelty(X).double(),
                            (top + own_k) / (E + K * own_k),
                        ],
                        1,
                    ).numpy()
                )
        for name, X in [*((n, X) for n, (X, _) in sets.items()), ("svhn", D["svhn"]), ("c100", D["c100"])]:
            strength.setdefault(name, []).append(np.percentile(f(X)[2].numpy(), (1, 25, 50, 75, 99)).tolist())
    V = {k: np.concatenate(v) for k, v in V.items()}
    R = {
        "prior strength, percentiles 1, 25, 50, 75, 99": {
            s: np.mean(v, 0).tolist() for s, v in strength.items()
        }
    }

    def tell(t):
        k = lowest_brier(t[:, 1], t[:, 4], t[:, 5])
        return {
            "evidence": float(np.exp(np.log(np.maximum(t[:, 1], 1e-6)).mean())),
            "novelty": float(t[:, 6].mean()),
            "ideal": ideal(*t[:, :3].T),
            "chosen": float(np.exp(t[:, 3].mean())),
            "accuracy": float(t[:, 2].mean()),
            "images": len(t),
            "confidence": float(t[:, 7].mean()),
            "lowest Brier score at": k,
            "confidence there": float(((t[:, 0] + k) / (t[:, 1] + K * k)).mean()),
        }

    steps = lambda kind, v: (
        np.floor(np.log2(np.maximum(v[:, 1], 1e-9) / 60)) if kind == "network" else np.floor(v[:, 6] / 0.25)
    )
    for kind in ("network", "M-EDL"):
        V[kind, "all"] = np.concatenate([V[kind, s] for s in sets])
    for (kind, name), v in V.items():
        g = steps(kind, v)
        R.setdefault(kind, {})[name] = [
            tell(v[g == i]) for i in np.unique(g) if (g == i).sum() >= (2000 if name == "all" else 500)
        ]
    for key, kind, column in (
        ("novelty at equal evidence", "network", 6),
        ("evidence at equal novelty", "M-EDL", 1),
    ):
        v = V[kind, "all"]
        g = steps(kind, v)
        R[key] = [
            [tell(p) for p in np.array_split(t[np.argsort(t[:, column], kind="stable")], 3)]
            for t in (v[g == i] for i in np.unique(g))
            if len(t) >= 6000
        ]
    json.dump(R, open(res / f"analysis_{net}.json", "w"), indent=1)
    for r in R["M-EDL"]["all"]:
        show = {q: round(r[q], 3) for q in ("novelty", "ideal", "chosen", "accuracy", "confidence")}
        print(net, show, "images", r["images"])
