"""Subjective-logic opinions, that is evidence, class probabilities, and uncertainty."""

import torch

from .data import K


def evidence(z):
    """Evidence of every class, the logit above that of the least likely class.

    What all classes share says nothing about the label, so it counts as uncertainty.
    """
    return z - z.min(1, keepdim=True)[0]


def probs(e, k):
    """Class probabilities of the opinion (e, k). k is a number or one prior strength per image."""
    k = torch.as_tensor(k, dtype=e.dtype).reshape(-1, 1)
    return (e + k) / (e.sum(1, keepdim=True) + K * k)


def uncertainty(e, k):
    """Uncertainty mass u of the opinion (e, k)."""
    return K * k / (e.sum(1) + K * k)
