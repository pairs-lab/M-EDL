"""Control experiments that test other explanations of the results of evaluate.py. The method stays unchanged.

usage: controls.py OUTPUT_DIR NETWORK SEED      after evaluate.py

results/controls_NETWORK_SEED.json holds
ablation    "logit mixing", a simplified form of the concurrent method of Ziomek et al. (2026)
convergent  the rule of Josang et al. (2022), a prior strength that follows from the total evidence without a fit
wrong       area under the ROC curve for wrong labels on corrupted images, over all sets together and as the mean
            over the 95 sets
decisions   share of wrong labels among the accepted ones at the highest severity, also for the original network
            when it accepts equally many of these images
floor       ECE of a perfectly calibrated confidence, from labels that are drawn with the confidence of M-EDL
equal evidence  accuracy of the less and of the more novel half of 100 groups of test images with a similar total
            evidence, averaged over the groups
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
    ece,
    fit_medl,
    fit_one_number,
    fit_set,
    flat,
    label,
    lbfgs,
    load,
    nll,
    probs,
    temperature,
    uncertainty,
)

folder, net, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
torch.set_num_threads(1)
here = pathlib.Path(__file__).resolve().parents[1]
D, lam0 = load(folder, net, seed), PRIOR[net]
F, test, corrupted = fit_set(D), D["test"], flat(D["c10c"], 3)
y, y2 = test["y"], test["y"][:2000]
yd = y2.repeat(95)
hand = lambda P, h: P[torch.arange(len(P)), h]
mean = lambda rows: {q: float(np.mean([r[q] for r in rows])) for q in rows[0]}


def scores(P, h, y):
    c, ok = hand(P, h), h == y
    a = c >= 0.9
    return {
        "acc": ok.float().mean().item(),
        "ece": ece(P, h, y),
        "nll": nll(P, y),
        "brier": brier(P, y),
        "accepted_0.9": a.float().mean().item(),
        "accepted_right_0.9": (a & ok).float().mean().item(),
    }


def calibration(f):
    """Scores as in evaluate.py, clean images, mean over the corruptions for each severity, and the
    ranking of out-of-distribution images.
    """
    P, Q = f(test)[0], f(corrupted)[0]
    h, H = label(f, test, P), label(f, corrupted, Q).reshape(19, 5, 2000)
    Q = Q.reshape(19, 5, 2000, K)
    by = [mean([scores(Q[i, s], H[i, s], y2) for i in range(19)]) for s in range(5)]
    r = scores(P, h, y)
    for s in ("svhn", "c100"):
        O = f(D[s])[0]
        c, o = hand(P, h), hand(O, label(f, D[s], O))
        r[s + "_ranking"] = AP(np.r_[np.ones(len(c)), np.zeros(len(o))], np.r_[c, o])
    return {"clean": r, "corrupted": {q: [b[q] for b in by] for q in by[0]}}


def raw_mix(F, train):
    """Simplified form of the concurrent method of Ziomek et al. (2026), which moves the logits after an
    affine map toward their mean on the training images.

    Here the trust in the network falls with the distance to all training images, and the fit minimizes
    the NLL, as in their article, on the same images and copies as all other methods. The first of the six
    learned parameters is a temperature.
    """
    t = fit_one_number(temperature, F["z"], F["y"], nll)
    z = lambda D: D["z"] / t
    m, s, mu, v, fits = F["n"].mean(), F["n"].std(), z(train).mean(0), z(train).var(0), []

    def P(D, p):
        T = torch.sigmoid(-(p[0] + p[1] ** 2 * (D["n"] - m) / s))[:, None]
        f = torch.exp(p[2]) * z(D) + p[3]
        return torch.softmax(
            (T * f + (1 - T) * mu)
            / torch.sqrt(1 + np.pi / 8 * (T * torch.exp(p[4]) + (1 - T) * v + T * (1 - T) * (f - mu) ** 2)),
            1,
        )

    for start in ((-2.0, 0.7, 0.0, 0.0, -2.0), (0.0, 1.0, 0.0, 0.0, 0.0), (-4.0, 1.0, 0.5, 0.0, -2.0)):
        p = torch.tensor(start, requires_grad=True)
        try:
            fits.append(
                (
                    lbfgs(
                        [p], lambda: -P(F, p)[torch.arange(len(F["y"])), F["y"]].clamp_min(1e-12).log().mean()
                    ),
                    p.detach().clone(),
                )
            )
        except RuntimeError:
            pass  # the line search can overflow from one start, the other starts are used then
    p = min((x for x in fits if np.isfinite(x[0])), key=lambda x: x[0])[1]
    return torch.no_grad()(lambda D: (P(D, p), None, None))


def convergent(D, C=2):
    """Prior weight of Josang et al., (K + C K E) / (1 + K E) for all classes together, which falls from K
    to C as the evidence grows.
    """
    e = softplus(D["z"])
    E = e.sum(1)
    k = (K + C * K * E) / (1 + K * E) / K
    return probs(e, k), e, k


original = lambda D: (probs(softplus(D["z"]), lam0), softplus(D["z"]), torch.full((len(D["z"]),), lam0))
ours = fit_medl(F, lam0)
a, b = ours.numbers, json.load(open(here / f"results/{net}_{seed}.json"))["facts"]["numbers"]["0.5"]
assert np.allclose(
    np.r_[a["g0"], a["g"], a["b0"], a["b1"]], np.r_[b["g0"], b["g"], b["b0"], b["b1"]], rtol=1e-2, atol=1e-2
)
R = {
    "ablation": {"logit mixing": calibration(raw_mix(F, D["train"]))},
    "convergent": calibration(convergent)
    | {"prior": [convergent(corrupted)[2].min().item(), convergent(corrupted)[2].max().item()]},
    "wrong": {},
}
keep = {}
for name, f in (("network", original), ("M-EDL", ours)):
    P, e, k = f(corrupted)
    h = label(f, corrupted, P)
    ok = h == yd
    keep[name] = hand(P, h), ok
    for q, x in (("confidence", -hand(P, h)), ("uncertainty", uncertainty(e, k))):
        S, O = x.reshape(95, 2000), ok.reshape(95, 2000)
        R["wrong"].setdefault(name, {})[q] = {
            "together": AUC(~ok, x),
            "per set": float(np.mean([AUC(~O[j], S[j]) for j in range(95)])),
        }
worst = torch.zeros(19, 5, 2000, dtype=bool)
worst[:, 4] = True
worst = worst.flatten()
(c, ok), (o, ok0) = [(c[worst], v[worst]) for c, v in (keep["M-EDL"], keep["network"])]
a = c >= 0.9
top = torch.argsort(-o, stable=True)[: int(a.sum())]
R["decisions"] = {
    "accepted": a.float().mean().item(),
    "wrong": 1 - ok[a].float().mean().item(),
    "wrong, original network that accepts equally many": 1 - ok0[top].float().mean().item(),
}
g = torch.Generator().manual_seed(seed)
P, Q = ours(test)[0].max(1)[0], keep["M-EDL"][0].reshape(95, 2000)


def drawn(c):
    """ECE when every label is correct with exactly the probability c."""
    return ece(
        c[:, None].double(),
        torch.zeros(len(c), dtype=torch.long),
        (torch.rand(len(c), generator=g) >= c).long(),
    )


R["floor"] = {
    "clean": float(np.mean([drawn(P) for _ in range(10)])),
    "corrupted": float(np.mean([drawn(q) for q in Q])),
}
E, n, k = (
    torch.cat([softplus(X["z"]).sum(1) for X in (test, corrupted)]),
    torch.cat([ours.novelty(test), ours.novelty(corrupted)]),
    torch.cat([test["z"].argmax(1) == y, keep["network"][1]]).float(),
)
half = lambda i, high: k[i[(n[i] > n[i].median()) == high]].mean().item()
R["equal evidence"] = {
    "accuracy": [
        float(np.mean([half(i, high) for i in torch.argsort(E).chunk(100)])) for high in (False, True)
    ]
}
json.dump(R, open(here / f"results/controls_{net}_{seed}.json", "w"), indent=1)
show = lambda r: " ".join(
    f"{100 * x:6.2f}"
    for x in (
        r["clean"]["ece"],
        r["clean"]["nll"],
        r["clean"]["brier"],
        *(np.mean(r["corrupted"][q]) for q in ("ece", "nll", "brier")),
    )
)
for m, r in (R["ablation"] | {"convergent prior": R["convergent"]}).items():
    print(f"{net} {seed} {m:20s}", show(r), flush=True)
print(
    net,
    seed,
    "wrong labels",
    {
        m: {q: {a: round(100 * z, 2) for a, z in v.items()} for q, v in w.items()}
        for m, w in R["wrong"].items()
    },
    "decisions",
    R["decisions"],
    "floor",
    R["floor"],
    "prior of the convergent rule",
    R["convergent"]["prior"],
    "equal evidence",
    R["equal evidence"],
)
