"""Time of the fit, of M-EDL, and of the network on one processor core. Run it on an idle computer.

usage: timing.py CHECKPOINTS DATA OUTPUT_DIR
"""

import json
import pathlib
import sys
import time

import numpy as np
import torch

from medl import PRIOR, fit_medl, fit_set, load
from medl import network as extract
from medl.network import Reader, distances, split, tensor
from medl.network import load as load_network

ckpt, data, folder = map(pathlib.Path, sys.argv[1:4])
R, D, C = {}, load(folder, "reedl", 1000), np.load(data / "c10_train.npz")


def median(f, n):
    t = []
    for _ in range(n):
        a = time.perf_counter()
        f()
        t.append(time.perf_counter() - a)
    return float(np.median(t))


i = split(1000)[0]
a = time.perf_counter()
read = Reader(load_network(ckpt / "cifar10-reedl-test/1000_best", 1000), C["x"][i], C["y"][i])
R[f"one pass over the training images and the probes of LATES on {extract.DEVICE}, s"] = (
    time.perf_counter() - a
)
torch.set_num_threads(1)
torch.set_grad_enabled(False)
extract.DEVICE = "cpu"  # from here on one processor core
net, known, bank = (
    read.net.cpu(),
    [tuple(v.cpu() for v in k) for k in read.known],
    [b.cpu() for b in read.bank],
)
one = tensor(np.load(data / "c10_test.npz")["x"][:1])
z, S, F, _ = net(one)
d = {"z": z, "c": distances(S, known)[0]}
fit = torch.enable_grad()(lambda: fit_medl(fit_set(D), PRIOR["reedl"]))
f = fit()
R |= {
    "fit on 2500 images and their copies, s": median(fit, 10),
    "network on one image, ms": 1e3
    * median(lambda: net.sequential.classifier(net.sequential.features(one).flatten(1)), 200),
    "network and statistics on one image, ms": 1e3 * median(lambda: net(one), 200),
    "distances on one image, ms": 1e3 * median(lambda: distances(S, known), 500),
    "opinions and prior strength on one image, ms": 1e3 * median(lambda: f(d), 1000),
    "search of DAC in the training images for one image, ms": 1e3
    * median(lambda: [(q @ b.T).topk(50, 1) for q, b in zip(F, bank)], 100),
    "numbers stored for M-EDL": sum(m.numel() + W.numel() for m, W, _, _ in known),
    "numbers stored for DAC": sum(b.numel() for b in bank),
    "weights of the network": sum(p.numel() for p in net.parameters()),
}
(pathlib.Path(__file__).resolve().parents[1] / "results").mkdir(exist_ok=True)
json.dump(R, open(pathlib.Path(__file__).resolve().parents[1] / "results" / "timing.json", "w"), indent=1)
for k, v in R.items():
    print(f"{v:14.3f}  {k}")
