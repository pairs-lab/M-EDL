"""Twelve perturbations of an image for the fit, none of them among the 19 corruptions of CIFAR-10-C. x is N x
3 x 32 x 32 in [0, 1]."""

import math

import torch
import torch.nn.functional as F


def warp(x, a, b, c, d, tx=0.0, ty=0.0):
    """Samples x at (a u + b v + tx, c u + d v + ty) with black outside.

    The entries are numbers or one value per image.
    """
    v = [torch.as_tensor(k, device=x.device, dtype=x.dtype).expand(len(x)) for k in (a, b, tx, c, d, ty)]
    return F.grid_sample(
        x,
        F.affine_grid(torch.stack(v, 1).reshape(-1, 2, 3), x.shape, align_corners=False),
        align_corners=False,
    )


def sign(x, g):
    return torch.randint(0, 2, (len(x),), generator=g).to(x) * 2 - 1


def rotate(x, s, g):
    t = sign(x, g) * math.radians((10, 20, 30, 45, 60)[s])
    return warp(x, t.cos(), -t.sin(), t.sin(), t.cos())


def shear(x, s, g):
    return warp(x, 1.0, sign(x, g) * (0.15, 0.3, 0.45, 0.6, 0.8)[s], 0.0, 1.0)


def shift(x, s, g):
    d, h = (3, 5, 7, 9, 12)[s] / 16, torch.randint(0, 2, (len(x),), generator=g).to(x)
    return warp(x, 1.0, 0.0, 0.0, 1.0, sign(x, g) * d * h, sign(x, g) * d * (1 - h))


def zoom(x, k):
    return warp(x, 1 / k, 0.0, 0.0, 1 / k)


def zoom_in(x, s, g):
    return zoom(x, (1.2, 1.4, 1.7, 2.0, 2.5)[s])


def zoom_out(x, s, g):
    return zoom(x, (0.85, 0.7, 0.6, 0.5, 0.4)[s])


def cover(x, s, g):
    w, r = (8, 11, 14, 17, 20)[s], torch.arange(32, device=x.device)
    a, b = (torch.randint(0, 33 - w, (len(x), 1), generator=g).to(x.device) for _ in range(2))
    hit = lambda o: (r >= o) & (r < o + w)
    return torch.where((hit(a)[:, :, None] & hit(b)[:, None])[:, None], torch.full_like(x, 0.5), x)


def posterize(x, s, g):
    k = (7, 5, 3, 2, 1)[s]
    return (x * k).round() / k


def solarize(x, s, g):
    return torch.where(
        x > (0.9, 0.8, 0.7, 0.6, 0.5)[s] + 1e-4, 1 - x, x
    )  # 204 / 255 is exactly 0.8, and a GPU rounds it up


def hue(x, s, g):
    t = sign(x, g) * math.radians((30, 60, 90, 135, 180)[s])
    c, q = t.cos()[:, None, None], t.sin()[:, None, None] / math.sqrt(3)
    M = (
        c * torch.eye(3, device=x.device)
        + (1 - c) / 3
        + q * torch.tensor([[0.0, -1, 1], [1, 0, -1], [-1, 1, 0]], device=x.device)
    )
    return torch.einsum("nij,njhw->nihw", M, x).clamp(0, 1)


def swirl(x, s, g):
    r = (torch.arange(32, device=x.device) + 0.5) / 16 - 1
    Y, X = torch.meshgrid(r, r, indexing="ij")
    a = sign(x, g)[:, None, None] * (0.8, 1.3, 1.9, 2.6, 3.5)[s] * (1 - (X**2 + Y**2).sqrt()).clamp_min(0)
    return F.grid_sample(
        x, torch.stack([X * a.cos() - Y * a.sin(), X * a.sin() + Y * a.cos()], -1), align_corners=False
    )


def stripes(x, s, g):
    k = (8, 6, 5, 4, 3)[s]
    o = torch.randint(0, k, (len(x), 1), generator=g).to(x.device)
    return torch.where(
        ((torch.arange(32, device=x.device) + o) % k == 0)[:, None, None], torch.zeros_like(x), x
    )


def blotches(x, s, g):
    n = F.interpolate(
        torch.randn(len(x), 3, 5, 5, generator=g).to(x), 32, mode="bicubic", align_corners=False
    )
    return (x + n * (0.1, 0.17, 0.25, 0.33, 0.45)[s]).clamp(0, 1)


PERTURBATIONS = (
    rotate,
    shear,
    shift,
    zoom_in,
    zoom_out,
    cover,
    posterize,
    solarize,
    hue,
    swirl,
    stripes,
    blotches,
)


def perturbed_copy(x, seed):
    """One perturbed copy of every image, with a random perturbation and a random strength."""
    g = torch.Generator().manual_seed(seed)
    kind, strength = torch.randint(12, (len(x),), generator=g), torch.randint(5, (len(x),), generator=g)
    y = torch.empty_like(x)
    for k, f in enumerate(PERTURBATIONS):
        for s in range(5):
            i = torch.nonzero((kind == k) & (strength == s))[:, 0].to(x.device)
            if len(i):
                y[i] = f(x[i], s, g)
    return y
