"""Checks of M-EDL on synthetic images, which need neither a network nor a data set."""

import torch

from medl import K, ece, evidence, fit_medl, fuse, probs, uncertainty


def synthetic(n=2000, seed=0):
    """Images whose logits and class distances point to the same class. Half of them are less reliable."""
    g = torch.Generator().manual_seed(seed)
    y = torch.randint(K, (n,), generator=g)
    hard = torch.rand(n, generator=g) < 0.5
    signal = torch.where(hard, 0.8, 4.0)[:, None] * torch.eye(K)[y]
    z = 5 * (signal + torch.randn(n, K, generator=g))
    c = 0.1 * (torch.randn(n, 5, K, generator=g) - signal[:, None]) + hard[:, None, None].float()
    return {"z": z, "c": c, "n": c.mean((1, 2)), "y": y}


def test_prior_strength_keeps_the_label():
    e = evidence(synthetic()["z"])
    for k in (0.01, 1.0, 100.0):
        assert (probs(e, k).argmax(1) == e.argmax(1)).all()
    assert (probs(e, 1.0).max(1)[0] >= probs(e, 10.0).max(1)[0]).all()
    assert (uncertainty(e, 1.0) < uncertainty(e, 10.0)).all()


def test_fit():
    f, test = fit_medl(synthetic(), 0.8), synthetic(seed=1)
    P, e, k = f(test)
    assert f.parameters == 8
    assert torch.allclose(P.sum(1), torch.ones(len(P)))
    assert torch.allclose(P, probs(e, k))
    assert f.numbers["b1"][0] > 0  # novel images are less reliable here, so the prior strength grows
    plain = probs(evidence(test["z"]), 0.8)
    assert ece(P, P.argmax(1), test["y"]) < 0.5 * ece(plain, plain.argmax(1), test["y"])


def test_one_copy_is_unchanged_by_the_fusion():
    P = probs(evidence(synthetic()["z"]), 1.0)
    assert torch.allclose(fuse(P[None], 0.3), P, atol=1e-5)


def test_calibration_error():
    y = torch.tensor([0, 0, 0, 1])
    P = torch.full((4, K), 0.25 / 9)
    P[:, 0] = 0.75
    assert abs(ece(P, P.argmax(1), y)) < 1e-6
