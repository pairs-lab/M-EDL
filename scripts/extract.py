"""Reads everything the experiments need from the public evidential networks, on a GPU or a CPU.

usage: extract.py CHECKPOINTS DATA OUTPUT_DIR NETWORK_SEED ...      for example reedl_1000 edl_1000

CHECKPOINTS  folder saved_models/ of the Re-EDL release with cifar10-{reedl,edl,iedl,redl}-test/{1000..1004}_best
DATA         folder written by prepare_data.py

OUTPUT_DIR/NETWORK_SEED.npz holds for each image set (held_out, copies, test, svhn, c100, train, c10c)
z  logits
c  log distance to the training images of each class at five layers
n  mean over these layers of the log distance to all training images
d  distance to the 50th nearest training image at six layers (DAC only)
l  logits of 13 linear probes (LATES only)
y  labels

copies has five perturbed copies of every held-out image, and train 12,000 training images. If DATA holds
c10c_fresh.npy, the outputs of the Re-EDL networks for these images go to OUTPUT_DIR_fresh.
"""

import pathlib
import sys

import numpy as np

from medl.network import Reader, augment, copies, load, split, tensor

if __name__ == "__main__":
    ckpt, data, out = map(pathlib.Path, sys.argv[1:4])
    out.mkdir(parents=True, exist_ok=True)
    files = {"train": "c10_train", "test": "c10_test", "svhn": "svhn_test", "c100": "c100_test"}
    D = {k: np.load(data / f"{f}.npz") for k, f in files.items()}
    D = {k: (d["x"], d["y"]) for k, d in D.items()}
    C, (x, y) = np.load(data / "c10c.npy", mmap_mode="r"), D.pop("train")
    shaped = lambda r, *s: {q: v.reshape(*s, *v.shape[1:]) for q, v in r.items()}
    for job in sys.argv[4:]:
        name, seed = job.split("_")[0], int(job.split("_")[1])
        train, held = split(seed)
        read = Reader(load(ckpt / f"cifar10-{name}-test/{seed}_best", seed), x[train], y[train])
        rng = np.random.default_rng(seed)
        k = rng.permutation(train)[:12000]
        R = {
            "held_out": read(x[held]) | {"y": y[held]},
            "copies": shaped(read(copies(tensor(x[held]), seed).flatten(0, 1)), 5, len(held)),
            "train": read(augment(x[k], rng)) | {"y": y[k]},
        } | {s: read(a) | {"y": b} for s, (a, b) in D.items()}
        R["c10c"] = shaped(read(C.reshape(-1, 32, 32, 3)), 19, 5, 2000)
        np.savez(out / f"{name}_{seed}.npz", **{f"{s}/{q}": v for s, r in R.items() for q, v in r.items()})
        accuracy = {s: 100 * float((R[s]["z"].argmax(-1) == R[s]["y"]).mean()) for s in ("held_out", "test")}
        print(name, seed, "accuracy", {s: round(a, 2) for s, a in accuracy.items()}, flush=True)
        if name == "reedl" and (data / "c10c_fresh.npy").exists():
            fresh = out.with_name(out.name + "_fresh")
            fresh.mkdir(exist_ok=True)
            r = shaped(
                read(np.load(data / "c10c_fresh.npy", mmap_mode="r").reshape(-1, 32, 32, 3)), 19, 5, 2000
            )
            r["y"] = D["test"][1][4000:6000]
            np.savez(fresh / f"{name}_{seed}.npz", **{f"fresh/{q}": v for q, v in r.items()})
