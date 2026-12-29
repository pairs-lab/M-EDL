"""Repeats the test on corrupted images with images 4,001 to 6,000 of every CIFAR-10-C set. No version of M-EDL
was tested on them before. The fits are those of evaluate.py.

usage: fresh_images.py OUTPUT_DIR FRESH_OUTPUT_DIR NETWORK SEED      after evaluate.py
"""

import json
import pathlib
import sys

import numpy as np
import torch

from medl import (
    PRIOR,
    K,
    brier,
    draw_copies,
    ece,
    fit_all,
    fit_correlation,
    fit_set,
    flat,
    fuse,
    label,
    load,
    nll,
)

folder, new, net, seed = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
torch.set_num_threads(1)
here = pathlib.Path(__file__).resolve().parents[1]
C = load(new, net, seed)["fresh"]
y, F, S = C.pop("y"), flat(C, 3), C["z"].shape[:3]
D = load(folder, net, seed)
M = fit_all(fit_set(D), PRIOR[net], seed)
a, b = M["M-EDL"].numbers, json.load(open(here / f"results/{net}_{seed}.json"))["facts"]["numbers"]["0.5"]
assert np.allclose(
    np.r_[a["g0"], a["g"], a["b0"], a["b1"]], np.r_[b["g0"], b["g"], b["b0"], b["b1"]], rtol=1e-2, atol=1e-2
)
R = {}
for m, f in M.items():
    P = f(F)[0]
    H, P = label(f, F, P).reshape(S), P.reshape(*S, K)
    X = np.array(
        [
            [
                (
                    (H[i, s] == y).float().mean().item(),
                    ece(P[i, s], H[i, s], y),
                    nll(P[i, s], y),
                    brier(P[i, s], y),
                )
                for s in range(5)
            ]
            for i in range(19)
        ]
    )
    R[m] = {q: X[:, :, j].mean(0).tolist() for j, q in enumerate(("acc", "ece", "nll", "brier"))}
    rho = fit_correlation(f, D)  # mean over the corruptions for each severity
    for n in (2, 3, 5):
        A = []
        for draw in range(10):
            i, j, k = draw_copies(C, n, draw)
            Q = fuse(P[i, j, k], rho)
            A.append((ece(Q, Q.argmax(1), y), brier(Q, y)))
        R[m][f"fused_{n}"] = np.mean(A, 0).tolist()
json.dump(R, open(here / f"results/fresh_{net}_{seed}.json", "w"), indent=1)
print(
    net,
    seed,
    {
        m: [round(100 * float(np.mean(r[q])), 2) for q in ("acc", "ece", "nll", "brier")]
        + [np.round(100 * np.array(r[f"fused_{n}"]), 2).tolist() for n in (2, 3, 5)]
        for m, r in R.items()
    },
    flush=True,
)
