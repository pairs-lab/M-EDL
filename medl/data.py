"""Loads the stored network outputs and builds the images of the fit.

An image set D is a dictionary of tensors.
z  logits of the network, images x classes
c  log distance of each image to the training images of each class at five layers, images x 5 x classes
n  mean log distance to all training images (ablation study only)
d  distances to the nearest training images at six layers (DAC only)
l  logits of 13 linear probes (LATES only)
y  labels
"""

from fractions import Fraction

import numpy as np
import torch

K = 10  # classes
PRIOR = {"edl": 1.0, "iedl": 1.0, "redl": 0.1, "reedl": 0.8}  # prior strength used to train each network

# corruptions of CIFAR-10-C, in the order of the stored outputs
CORRUPTIONS = (
    "gaussian_noise shot_noise impulse_noise speckle_noise defocus_blur glass_blur motion_blur zoom_blur "
    "gaussian_blur snow frost fog brightness spatter contrast elastic_transform pixelate jpeg_compression saturate"
).split()


def load(folder, net, seed):
    """All image sets of one training run.

    The corrupted test images have the shape corruption x severity x image, the perturbed copies copy x
    image.
    """
    D = {}
    for k, v in np.load(f"{folder}/{net}_{seed}.npz").items():
        s, q = k.split("/")
        D.setdefault(s, {})[q] = torch.tensor(v).long() if q == "y" else torch.tensor(v).float()
    return D


def take(D, i):
    """The images i of the set D."""
    return {k: v[i] for k, v in D.items()}


def flat(D, dims):
    """Joins the first dims dimensions of the logits and distances into one."""
    return {k: v.reshape(-1, *v.shape[dims:]) for k, v in D.items() if k != "y"}


def fit_set(D, copies=0.5, i=slice(None)):
    """The held-out images i and one perturbed copy of each.

    A copy counts `copies` times as much as a clean image, which is done by repetition.
    """
    f = Fraction(copies).limit_denominator(100)
    y = D["held_out"]["y"][i]
    copy = {k: v[0][i] for k, v in D["copies"].items()} | {"y": y}
    parts = [take(D["held_out"], i)] * f.denominator + [copy] * f.numerator
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def draw_copies(C, n, draw):
    """n corrupted copies of every photograph in C (corruption x severity x image), each with a random
    corruption and severity.
    """
    g, m = torch.Generator().manual_seed(1000 * n + draw), C["z"].shape[2]
    i, j = torch.randint(19, (n, m), generator=g), torch.randint(5, (n, m), generator=g)
    return i, j, torch.arange(m)
