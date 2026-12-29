"""Images and numbers behind Figs. 1, 2, and 5, all from training run 1000 of Re-EDL.

usage: figure_data.py OUTPUT_DIR DATA FIGURE_DIR
"""

import json
import pathlib
import sys

import numpy as np
import torch
from PIL import Image
from torch.nn.functional import softplus

from medl import (
    CORRUPTIONS,
    PRIOR,
    evidence,
    fit_medl,
    fit_set,
    flat,
    load,
    probs,
    take,
    uncertainty,
)

folder, data, out = map(pathlib.Path, sys.argv[1:4])
(out / "img").mkdir(parents=True, exist_ok=True)
torch.set_num_threads(2)
lam0 = PRIOR["reedl"]
NAMES = "airplane automobile bird cat deer dog frog horse ship truck".split()
D = load(folder, "reedl", 1000)
medl = fit_medl(fit_set(D), lam0)
A, held = medl.numbers, medl.novelty(D["held_out"])
clean, y, C = take(D["test"], slice(2000)), D["test"]["y"][:2000], D["c10c"]
clean_x, corr_x = np.load(data / "c10_test.npz")["x"][:2000], np.load(data / "c10c.npy", mmap_mode="r")
own = lambda d: probs(softplus(d["z"]), lam0).max(1)[0]
corrupted = lambda i, s: {q: v[i, s] for q, v in C.items()}


def save(name, a):
    Image.fromarray(np.asarray(a)).resize((320, 320), Image.LANCZOS).save(out / "img" / f"{name}.png")


def describe(d, i):
    """Everything the figures print for image i of the set d.

    The rank gives the share of the clean held- out images with a lower novelty.
    """
    d = take({q: d[q] for q in ("z", "c")}, slice(i, i + 1))
    P, e, k = medl(d)
    o, r = softplus(d["z"]), evidence(d["z"])
    n = medl.novelty(d)
    g = torch.tensor(A["g"])
    # opinion of every layer on the class
    layers = [torch.softmax(-g[l] * d["c"][0, l], 0) for l in range(5)]
    b = r[0] / r.sum()
    output = b.clamp_min(1e-9) ** A["g0"]
    output = output / output.sum()
    return dict(
        evidence_own=o[0].tolist(),
        u_own=uncertainty(o, lam0).item(),
        conf_own=own(d).item(),
        label_own=NAMES[int(o.argmax())],
        P_own=probs(o, lam0)[0].tolist(),
        E=e.sum().item(),
        share_raw=b.tolist(),
        output=output.tolist(),
        layers=[v.tolist() for v in layers],
        nearest=[NAMES[int(d["c"][0, l].argmin())] for l in range(5)],
        shares=(e / e.sum())[0].tolist(),
        N=n.item(),
        rank_N=(held < n).float().mean().item(),
        lambda_f=k.item(),
        u_f=uncertainty(e, k).item(),
        P=P[0].tolist(),
        conf=P.max().item(),
        label=NAMES[int(P.argmax())],
    )


R = {"names": NAMES, "numbers": A}
i, j = CORRUPTIONS.index("motion_blur"), 504
R["sharp"], R["blurred"] = describe(clean, j), describe(corrupted(i, 4), j)
save("sharp", clean_x[j])
save("blurred", corr_x[i, 4, j])
# out-of-distribution example, SVHN image 11413, a readable digit whose total evidence is within 2% of the median
E = softplus(D["svhn"]["z"]).sum(1)
m, s = float(np.median(E)), 11413
assert abs(E[s] - m) < 0.02 * m
R["ood"] = describe(D["svhn"], s) | {"median_E": m}
save("ood", np.load(data / "svhn_test.npz")["x"][s])


def median_drop(d, ok):
    """Images of the mask ok, ordered by the drop in confidence from Re-EDL to M-EDL."""
    drop = own(d) - medl(d)[0].max(1)[0]
    k = torch.nonzero(ok)[:, 0]
    return k[torch.argsort(drop[k])].tolist()


# corrupted examples, among the images with a correct label when clean and a wrong label with a confidence above
# 0.9 at severity 5, the one with the median drop
R["strip"] = []
for name in ("shot_noise", "defocus_blur", "fog", "jpeg_compression", "contrast"):
    i = CORRUPTIONS.index(name)
    d = corrupted(i, 4)
    order = median_drop(d, (clean["z"].argmax(1) == y) & (d["z"].argmax(1) != y) & (own(d) > 0.9))
    k = order[len(order) // 2]
    a, b = describe(clean, k), describe(d, k)
    R["strip"].append(
        dict(
            corruption=name,
            index=k,
            n=len(order),
            truth=NAMES[y[k]],
            read_as=b["label_own"],
            label=b["label"],
            sharp=[a["conf_own"], a["conf"]],
            corrupted=[b["conf_own"], b["conf"]],
            rank=b["rank_N"],
            prior=b["lambda_f"],
        )
    )
    save(f"strip_{name}_sharp", clean_x[k])
    save(f"strip_{name}_corrupted", corr_x[i, 4, k])
# out-of-distribution examples, among the images with a confidence of Re-EDL above 0.9, a readable image within
# 1% of the median drop, chosen by eye
READABLE = {"svhn": 25439, "c100": 8765}
for name in ("svhn", "c100"):
    d = D[name]
    order = median_drop(d, own(d) > 0.9)
    near = order[int(0.49 * len(order)) + 1 : int(0.51 * len(order))]
    k = READABLE[name] or near[0]
    b = describe(d, k)
    place = order.index(k) / len(order)
    assert abs(place - 0.5) < 0.01, place
    R["strip"].append(
        dict(
            corruption=name,
            index=k,
            n=len(order),
            read_as=b["label_own"],
            label=b["label"],
            corrupted=[b["conf_own"], b["conf"]],
            rank=b["rank_N"],
            prior=b["lambda_f"],
            place=place,
            near=near,
        )
    )
    save(f"strip_{name}", np.load(data / f"{name}_test.npz")["x"][k])
# how often M-EDL corrects or spoils a label of the network
flips = lambda d, t: (
    lambda h, m: {
        "changed": (h != m).float().mean().item(),
        "corrected": ((h != t) & (m == t)).float().mean().item(),
        "spoiled": ((h == t) & (m != t)).float().mean().item(),
    }
)(d["z"].argmax(1), medl(d)[0].argmax(1))
R["labels"] = {"clean": flips(D["test"], D["test"]["y"]), "corrupted": flips(flat(C, 3), y.repeat(95))}
results = pathlib.Path(__file__).resolve().parents[1] / "results"
json.dump(R, open(results / "figure_examples.json", "w"), indent=1)
for k in ("sharp", "blurred", "ood"):
    print(
        k, {q: R[k][q] for q in ("label_own", "conf_own", "label", "conf", "rank_N", "lambda_f", "nearest")}
    )
for s in R["strip"]:
    print({q: v for q, v in s.items() if q != "near"})
print("parameters", A, "labels", R["labels"])
