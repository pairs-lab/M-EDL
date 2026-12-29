"""Ensembles of the five training runs of one network, a reference that needs five networks and five passes per
image. "probabilities" averages the class probabilities of the networks, "M-EDL, probabilities" those of M-EDL.

usage: ensemble.py OUTPUT_DIR NETWORK
"""

import json
import pathlib
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score as AP
from torch.nn.functional import softplus

from medl import PRIOR, K, brier, ece, fit_medl, fit_set, flat, load, nll, probs

folder, net = sys.argv[1], sys.argv[2]
torch.set_num_threads(1)
here = pathlib.Path(__file__).resolve().parents[1]
lam0, S = PRIOR[net], {}
for seed in range(1000, 1005):
    D = load(folder, net, seed)
    y, f = D["test"]["y"], fit_medl(fit_set(D), lam0)
    for s, X in (("test", D["test"]), ("c10c", flat(D["c10c"], 3)), ("svhn", D["svhn"]), ("c100", D["c100"])):
        a = S.setdefault(s, [0, 0])
        a[0] = a[0] + probs(softplus(X["z"]), lam0) / 5
        a[1] = a[1] + f(X)[0] / 5


def scores(P, y):
    h = P.argmax(1)
    return {
        "acc": (h == y).float().mean().item(),
        "ece": ece(P, h, y),
        "nll": nll(P, y),
        "brier": brier(P, y),
    }


R = {}
for i, name in enumerate(("probabilities", "M-EDL, probabilities")):
    P = {s: a[i] for s, a in S.items()}
    C = P["c10c"].reshape(95, 2000, K)
    d = [scores(c, y[:2000]) for c in C]
    top = {s: P[s].max(1)[0].numpy() for s in ("test", "svhn", "c100")}
    R[name] = {
        "clean": scores(P["test"], y)
        | {
            s + "_ranking": AP(np.r_[np.ones(10000), np.zeros(len(top[s]))], np.r_[top["test"], top[s]])
            for s in ("svhn", "c100")
        },
        "corrupted": {q: float(np.mean([r[q] for r in d])) for q in d[0]},
    }
json.dump(R, open(here / f"results/ensemble_{net}.json", "w"), indent=1)
for m, r in R.items():
    print(f"{net:6s} {m:24s}", {p: {q: round(100 * v, 2) for q, v in r[p].items()} for p in r}, flush=True)
