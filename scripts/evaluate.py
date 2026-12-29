"""Fits every method on the held-out images of one public network and tests it on clean, corrupted,
out-of-distribution, and fused images. No fit uses a test image.

usage: evaluate.py OUTPUT_DIR NETWORK SEED

The corrupted images are the first 2,000 test images of CIFAR-10-C with 19 corruptions and 5 severities.
results/NETWORK_SEED.json holds {fit: {method: scores}}. The name of a fit is the weight of the perturbed
copies. "0" (clean held-out images only) and "0.5" (the setting of the article) have all scores, the other
weights only the calibration scores of the trade-off curves. "ablation" and "facts" complete the file.
"""

import json
import pathlib
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score as AP
from sklearn.metrics import roc_auc_score as AUC
from torch.nn.functional import softplus

from medl import (
    PRIOR,
    K,
    brier,
    draw_copies,
    ece,
    fit_all,
    fit_correlation,
    fit_medl,
    fit_set,
    flat,
    fuse,
    label,
    load,
    nll,
    probs,
    reliability,
    uncertainty,
)

folder, net, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(1)
D, lam0, T = load(folder, net, seed), PRIOR[net], (0.8, 0.9, 0.95)
test, C, corrupted = D["test"], D["c10c"], flat(D["c10c"], 3)
y, y2, S = test["y"], test["y"][:2000], C["z"].shape[:3]
hand = lambda P, h: P[torch.arange(len(P)), h]  # confidence in the label
quant = lambda k: np.quantile(k, (0.05, 0.25, 0.5, 0.75, 0.95)).tolist()
mean = lambda rows: {q: float(np.mean([r[q] for r in rows])) for q in rows[0]}


def scores(P, h, y):
    c, ok = hand(P, h), h == y
    r = {
        "acc": ok.float().mean().item(),
        "conf": c.mean().item(),
        "ece": ece(P, h, y),
        "nll": nll(P, y),
        "brier": brier(P, y),
    }
    for t in T:
        a = c >= t
        r[f"accepted_{t}"], r[f"accepted_right_{t}"] = a.float().mean().item(), (a & ok).float().mean().item()
    return r


def calibration(f):
    """Scores on clean images and on the 95 corrupted sets, given per severity (mean over the corruptions)
    and per corruption (mean over the severities).
    """
    P, Q = f(test)[0], f(corrupted)[0]
    h, H = label(f, test, P), label(f, corrupted, Q).reshape(S)
    Q = Q.reshape(*S, K)
    A = [[scores(Q[i, s], H[i, s], y2) for s in range(5)] for i in range(19)]
    by = [mean([A[i][s] for i in range(19)]) for s in range(5)]
    kind = [mean(a) for a in A]
    return {
        "clean": scores(P, h, y),
        "corrupted": {q: [r[q] for r in by] for q in by[0]}
        | {"by_corruption": {q: [r[q] for r in kind] for q in ("acc", "ece", "nll", "brier")}},
    }


def full(f):
    """All scores of one method."""
    R = calibration(f)
    P, e, k = f(test)
    h = label(f, test, P)
    c = hand(P, h)
    r = R["clean"]
    r |= {
        "ece_equal_mass": ece(P, h, y, equal_mass=True),
        "reliability": reliability(P, h, y),
        "same_label": (h == test["z"].argmax(1)).float().mean().item(),
    }
    for s in ("svhn", "c100"):
        Po, eo, ko = f(D[s])
        co = hand(Po, label(f, D[s], Po))
        lab = np.r_[np.ones(len(c)), np.zeros(len(co))]
        r[s + "_ranking"] = AP(lab, np.r_[c, co])
        if k is not None:
            r[s + "_ranking_by_uncertainty"], r[s + "_prior"] = AP(
                lab, -np.r_[uncertainty(e, k), uncertainty(eo, ko)]
            ), quant(ko)
        for t in T:
            r[f"{s}_accepted_{t}"] = (co >= t).float().mean().item()
    if k is not None:
        r["prior"] = quant(k)
        kc = f(corrupted)[2].reshape(S)
        R["corrupted"]["prior"] = [quant(kc[:, s].flatten()) for s in range(5)]
    # several corrupted copies of one image, mean over ten draws, fused by the common rule with one learned
    # number per method and by a plain average of the log-probabilities
    R["correlation"] = rho = fit_correlation(f, D)
    for n in (2, 3, 5):
        for draw in range(10):
            i, j, m = draw_copies(C, n, draw)
            P = f({q: v[i, j, m].flatten(0, 1) for q, v in C.items()})[0].reshape(n, len(m), K)
            for name, F in (
                ("fused", fuse(P, rho)),
                ("fused_average", torch.softmax(P.clamp_min(1e-12).log().mean(0), 1)),
            ):
                R.setdefault(name, {}).setdefault(n, []).append(scores(F, F.argmax(1), y2))
        for name in ("fused", "fused_average"):
            R[name][n] = mean(R[name][n])
    return R


main, R, M = ("0", "0.5"), {}, {}
for w in ("0", "0.125", "0.25", "0.5", "1", "2"):
    M[w] = fit_all(fit_set(D, float(w)), lam0, seed)
    R[w] = {m: (full if w in main else calibration)(f) for m, f in M[w].items()}

# one design choice changed at a time
F, ours = fit_set(D), M["0.5"]["M-EDL"]
V = {
    "output layer alone": dict(intermediate=None),
    "one shared prior strength": dict(rule=()),
    "output layer alone, one shared prior strength": dict(intermediate=None, rule=()),
    "with the total evidence": dict(rule=("total evidence", "novelty")),
    "with the disagreement of eleven prior strengths": dict(rule=("disagreement", "novelty")),
    "Gaussian likelihoods": dict(intermediate="gaussian"),
    "trained probes": dict(intermediate="probes"),
    "softplus evidence": dict(output="softplus"),
    "temperature per image": dict(adapt="temperature"),
}
V = {m: fit_medl(F, lam0, **a) for m, a in V.items()} | {
    "fitted on training images": fit_medl(D["train"], lam0)
}
R["ablation"] = {m: full(f) for m, f in V.items()}

# facts about the network and the fits
q, sets = np.linspace(0.1, 1, 100001), {
    k: flat(v, 3 if k == "c10c" else 2) if k in ("c10c", "copies") else v for k, v in D.items()
} | {f"severity {s + 1}": flat({q: v[:, s] for q, v in C.items()}, 2) for s in range(5)}
N = {k: ours.novelty(v) for k, v in sets.items()}
one = {k: probs(softplus(v["z"]), lam0).max(1)[0] for k, v in sets.items()}


def sure(*names):
    """Accuracy of the labels to which the original network gives a confidence above 0.9, for a novelty
    below and above the median of the clean held-out images.
    """
    lab = {
        "held_out": D["held_out"]["y"],
        "copies": D["held_out"]["y"].repeat(5),
        "test": y,
        "c10c": y2.repeat(95),
    }
    ok, a, low = (
        torch.cat(v)
        for v in zip(
            *[
                ((sets[s]["z"].argmax(1) == lab[s]).float(), one[s] > 0.9, N[s] <= N["held_out"].median())
                for s in names
            ]
        )
    )
    return [ok[a & low].mean().item(), ok[a & ~low].mean().item(), a.float().mean().item()]


R["facts"] = {
    "numbers": {w: M[w]["M-EDL"].numbers for w in M},
    "one tuned prior": {w: M[w]["one tuned prior"].number for w in M},
    "temperature": {w: M[w]["temperature scaling"].number for w in M},
    "weights of DAC": {w: M[w]["DAC"].weights for w in M},
    "weights of LATES": {w: M[w]["LATES"].weights for w in M},
    "learned parameters": {m: g.parameters for m, g in (M["0.5"] | V).items() if hasattr(g, "parameters")},
    # confidence at which nine in ten held-out labels are right
    "raised threshold": float(q[M["0"]["isotonic regression"].map(q) >= 0.9].min()),
    "accuracy": {
        k: (v["z"].argmax(1) == v["y"]).float().mean().item()
        for k, v in D.items()
        if k in ("train", "held_out", "test")
    },
    "total evidence, percentiles 0, 1, 5, 50, 99": {
        k: np.percentile(softplus(v["z"]).sum(1), (0, 1, 5, 50, 99)).tolist() for k, v in sets.items()
    },
    "novelty, percentiles 5, 25, 50, 75, 95": {k: quant(v) for k, v in N.items()},
    "area under the ROC curve of the novelty": {
        f"{a} against {b}": AUC(np.r_[np.zeros(len(N[a])), np.ones(len(N[b]))], np.r_[N[a], N[b]])
        for a, b in (("held_out", "copies"), ("test", "c10c"), ("test", "svhn"), ("test", "c100"))
    },
    "accuracy above 90% confidence with low and high novelty, share of images": {
        "held-out images and copies": sure("held_out", "copies"),
        "test images, clean and corrupted": sure("test", "c10c"),
    },
    "accuracy of the nearest class at each layer": {
        k: [(D[k]["c"][:, l].argmin(1) == D[k]["y"]).float().mean().item() for l in range(5)]
        for k in ("held_out", "test")
    }
    | {
        "c10c": [(sets["c10c"]["c"][:, l].argmin(1) == y2.repeat(95)).float().mean().item() for l in range(5)]
    },
}
out = pathlib.Path(__file__).resolve().parents[1] / "results"
out.mkdir(exist_ok=True)
json.dump(R, open(out / f"{net}_{seed}.json", "w"), indent=1)
