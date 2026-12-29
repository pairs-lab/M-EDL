"""Small facts that the article states about M-EDL.

usage: details.py OUTPUT_DIR NETWORK SEED

results/details_NETWORK_SEED.json holds
factor   mean change of the confidence when the prior strength is 1.5 times too small and 1.5 times too large
scale    median ratio of the evidence of M-EDL to the softplus evidence of the network
lowest   number of test images whose lowest logit is positive
ceiling  mean largest proportion, which no prior strength can exceed, and accuracy
nearest  share of images whose label belongs to the class with the smallest mean log distance
equal    accuracy of the less and of the more novel half of the held-out images and their copies at equal
         evidence (groups of 1% of the images)
free     ECE, NLL, and Brier score of M-EDL when the novelty ignores the label
alone    AUPR of clean against out-of-distribution images when the novelty itself ranks them
drops    run 1000 of Re-EDL, share of the images of the same kind whose confidence falls less than that of the
         blurred image and of the house number in Fig. 1
"""

import json
import pathlib
import sys

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch.nn.functional import softplus

from medl import PRIOR, brier, ece, fit_medl, fit_set, flat, load, nll, probs

folder, net, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(1)
D = load(folder, net, seed)
F = fit_set(D)
medl = fit_medl(F, PRIOR[net])
C = D["c10c"]
y = D["test"]["y"]
yd = y[:2000].expand(19, 5, 2000)
sets = {"clean": D["test"], "corrupted": flat(C, 3), "svhn": D["svhn"], "c100": D["c100"]}
R = {q: {} for q in ("factor", "scale", "ceiling", "nearest")}
for s, X in sets.items():
    P, e, k = medl(X)
    c, h = P.max(1)
    R["scale"][s] = (e.sum(1) / softplus(X["z"]).sum(1).clamp_min(1e-9)).median().item()
    if s in ("clean", "corrupted"):
        t = y if s == "clean" else yd.flatten()
        R["factor"][s] = [
            (probs(e, k * f)[torch.arange(len(h)), h] - c).abs().mean().item() for f in (1 / 1.5, 1.5)
        ]
        R["ceiling"][s] = [
            (e / e.sum(1, keepdim=True)).max(1)[0].mean().item(),
            (h == t).float().mean().item(),
        ]
        R["nearest"][s] = (h == X["c"].mean(1).argmin(1)).float().mean().item()
N = {s: medl.novelty(X) for s, X in sets.items()}
R["alone"] = {
    s: float(
        average_precision_score(
            np.r_[np.ones(len(N["clean"])), np.zeros(len(N[s]))], -np.r_[N["clean"], N[s]]
        )
    )
    for s in ("svhn", "c100")
}
R["lowest"] = int(sum((X["z"].min(1)[0] > 0).sum() for X in sets.values()))
H = {q: torch.cat([D["held_out"][q], D["copies"][q].flatten(0, 1)]) for q in "zcn"}
t = D["held_out"]["y"].repeat(1 + len(D["copies"]["z"]))
ok, N = (H["z"].argmax(1) == t).float(), medl.novelty(H)
half = lambda i, high: ok[i[(N[i] > N[i].median()) == high]].mean().item()
R["equal"] = [
    float(np.mean([half(i, high) for i in torch.argsort(softplus(H["z"]).sum(1)).chunk(100)]))
    for high in (False, True)
]
free = fit_medl(F, PRIOR[net], rule=("novelty without the label",))
score = lambda P, t: [ece(P, P.argmax(1), t), nll(P, t), brier(P, t)]
R["free"] = {
    "clean": score(free(D["test"])[0], y),
    "corrupted": np.mean(
        [[score(free({q: v[i, j] for q, v in C.items()})[0], y[:2000]) for j in range(5)] for i in range(19)],
        (0, 1),
    ).tolist(),
}
if (net, seed) == ("reedl", 1000):
    own = lambda X: probs(softplus(X["z"]), PRIOR[net]).max(1)[0]
    drop = lambda X: own(X) - medl(X)[0].max(1)[0]
    blur = {q: v[6, 4] for q, v in C.items()}
    kind = {
        "blurred": (
            blur,
            504,
            (D["test"]["z"][:2000].argmax(1) == y[:2000])
            & (blur["z"].argmax(1) != y[:2000])
            & (own(blur) > 0.9),
        ),
        "ood": (D["svhn"], 11413, own(D["svhn"]) > 0.9),
    }
    R["drops"] = {s: ((v := drop(X))[m] < v[i]).float().mean().item() for s, (X, i, m) in kind.items()}
json.dump(
    R,
    open(pathlib.Path(__file__).resolve().parents[1] / "results" / f"details_{net}_{seed}.json", "w"),
    indent=1,
)
print(net, seed, json.dumps(R))
