"""Quality against the number of labeled held-out images, with and without perturbed copies in the fit.

usage: few_images.py OUTPUT_DIR NETWORK SEED
"""

import json
import pathlib
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score as AP

from medl import PRIOR, K, brier, ece, fit_all, fit_set, flat, label, load, nll

folder, net, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(1)
D = load(folder, net, seed)
test, C = D["test"], D["c10c"]
y, Y, corrupted, S = test["y"], test["y"][:2000], flat(C, 3), C["z"].shape[:3]
hand = lambda P, h: P[torch.arange(len(P)), h]


def quality(f):
    P, Q, O = f(test)[0], f(corrupted)[0], f(D["svhn"])[0]
    h, H = label(f, test, P), label(f, corrupted, Q).reshape(S)
    Q = Q.reshape(*S, K)
    c, o = hand(P, h).numpy(), hand(O, label(f, D["svhn"], O)).numpy()
    A = np.mean(
        [[ece(Q[i, s], H[i, s], Y), nll(Q[i, s], Y), brier(Q[i, s], Y)] for i in range(19) for s in range(5)],
        0,
    )
    return {
        "ece": ece(P, h, y),
        "nll": nll(P, y),
        "brier": brier(P, y),
        "corrupted_ece": A[0],
        "corrupted_nll": A[1],
        "corrupted_brier": A[2],
        "svhn_ranking": AP(np.r_[np.ones(len(c)), np.zeros(len(o))], np.r_[c, o]),
    }


R, N = {}, len(D["held_out"]["y"])
for w in ("0", "0.5"):
    for n in (100, 250, 500, 1000, 2500):
        rows = {}
        for draw in range(1 if n == N else 5):  # five random subsets
            i = (
                torch.randperm(N, generator=torch.Generator().manual_seed(100 * seed + draw))[:n]
                if n < N
                else torch.arange(N)
            )
            for m, f in fit_all(fit_set(D, float(w), i), PRIOR[net], seed).items():
                rows.setdefault(m, []).append(quality(f))
        R.setdefault(w, {})[n] = {
            m: {q: float(np.mean([x[q] for x in r])) for q in r[0]} for m, r in rows.items()
        }
out = pathlib.Path(__file__).resolve().parents[1] / "results"
out.mkdir(exist_ok=True)
json.dump(R, open(out / f"few_images_{net}_{seed}.json", "w"), indent=1)
