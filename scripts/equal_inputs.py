"""LATES and M-EDL with trained classifiers that read the same statistics as the class distances of M-EDL, the
channel means and log variances at five layers. The published LATES reads only channel means, but at all 13
convolutional layers. Every image passes the frozen network once more, because the stored outputs do not hold
these statistics.

usage: equal_inputs.py CHECKPOINTS DATA OUTPUT_DIR NETWORK SEED [THREADS]
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

from medl import PRIOR, brier, ece, fit_lates, fit_medl, fit_set, load, nll
from medl import network as extract

ckpt, data, folder, net, seed = *map(pathlib.Path, sys.argv[1:4]), sys.argv[4], int(sys.argv[5])
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 2)
start = time.time()
network, x, y = extract.load(ckpt / f"cifar10-{net}-test/{seed}_best", seed).to(
    memory_format=torch.channels_last
), *(np.load(data / "c10_train.npz")[q] for q in "xy")
train, held = extract.split(seed)
D = load(folder, net, seed)
probes = None


@torch.inference_mode()
def read(images, batch=250):
    """logits of the network and, once the probes are trained, their logits, otherwise the statistics."""
    Z, S = [], []
    for i in range(0, len(images), batch):
        z, s, _, _ = network(
            extract.tensor(images[i : i + batch]).contiguous(memory_format=torch.channels_last)
        )
        Z.append(z)
        S.append(
            torch.cat(s, 1).half()
            if probes is None
            else torch.stack([v @ W + b for v, (W, b) in zip(s, probes)], 1)
        )
    return torch.cat(Z).float().cpu(), torch.cat(S) if probes is None else torch.cat(S).float().cpu()


_, S = read(x[train])
cut = np.r_[0, np.cumsum([2 * w for w in (64, 128, 256, 512, 512)])]
probes = [
    extract.train_probe(S[:, a:b].float().contiguous(), torch.from_numpy(y[train].astype(np.int64)), l)
    for l, (a, b) in enumerate(zip(cut[:-1], cut[1:]))
]
del S
print(net, seed, "probes trained", round(time.time() - start), "s", flush=True)
C = np.load(data / "c10c.npy", mmap_mode="r")
sets = {
    "held_out": x[held],
    "copy": extract.perturbed_copy(extract.tensor(x[held]), seed),
    "test": np.load(data / "c10_test.npz")["x"],
    "c10c": C.reshape(-1, 32, 32, 3),
}
L = {}
known = {
    "held_out": D["held_out"]["z"],
    "copy": D["copies"]["z"][0],
    "test": D["test"]["z"],
    "c10c": D["c10c"]["z"].reshape(-1, 10),
}
for s, v in sets.items():
    z, L[s] = read(v)
    assert (z - known[s]).abs().max() < 0.05, (
        s,
        (z - known[s]).abs().max(),
    )  # the same outputs as in the other experiments
print(net, seed, "all images read", round(time.time() - start), "s", flush=True)
T, Y, F = D["test"], D["test"]["y"], fit_set(D)
w = len(F["y"]) - 2 * len(held)
assert w == len(held)  # two clean images for one copy


def swap(both):
    """The image sets with the new classifiers in place of the 13 published ones, or in addition to them."""
    new = {
        "fit": torch.cat([L["held_out"], L["held_out"], L["copy"]]),
        "test": L["test"],
        "c10c": L["c10c"].reshape(19, 5, 2000, 5, 10),
    }
    old = {"fit": F, "test": T, "c10c": D["c10c"]}
    return {s: old[s] | {"l": torch.cat([old[s]["l"], new[s]], -2) if both else new[s]} for s in old}


def scores(f, X):
    P, Q = f(X["test"])[0], [
        [f({q: v[i, s] for q, v in X["c10c"].items() if q != "y"})[0] for s in range(5)] for i in range(19)
    ]
    m = lambda P, y: [
        (P.argmax(1) == y).float().mean().item(),
        ece(P, P.argmax(1), y),
        nll(P, y),
        brier(P, y),
    ]
    return {
        "clean": dict(zip(("acc", "ece", "nll", "brier"), m(P, Y))),
        "corrupted": dict(
            zip(
                ("acc", "ece", "nll", "brier"),
                np.mean([[m(P, Y[:2000]) for P in q] for q in Q], (0, 1)).tolist(),
            )
        ),
    }


R, lam0, as_published = {}, PRIOR[net], {"fit": F, "test": T, "c10c": D["c10c"]}
for name, f, X in (
    ("LATES", fit_lates, as_published),
    ("LATES, equal inputs", fit_lates, swap(False)),
    ("LATES, both sets of classifiers", fit_lates, swap(True)),
    ("M-EDL", lambda F: fit_medl(F, lam0), as_published),
    ("M-EDL with these classifiers", lambda F: fit_medl(F, lam0, intermediate="probes"), swap(False)),
):
    R[name] = scores(f(X["fit"]), X)
    print(
        net,
        seed,
        f"{name:34s}",
        " | ".join(" ".join(f"{100 * v:6.2f}" for v in R[name][p].values()) for p in ("clean", "corrupted")),
        flush=True,
    )
json.dump(
    R,
    open(pathlib.Path(__file__).resolve().parents[1] / "results" / f"equal_{net}_{seed}.json", "w"),
    indent=1,
)
print(net, seed, "done", round(time.time() - start), "s", flush=True)
