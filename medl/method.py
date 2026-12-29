"""M-EDL, the fit of its eight parameters, and the variants of the ablation study."""

import numpy as np
import torch
from torch.nn.functional import one_hot, softplus

from .data import K
from .opinion import evidence, probs


def lbfgs(p, loss, steps=200):
    """Minimizes loss() over the tensors p and returns the final value."""
    opt = torch.optim.LBFGS(p, max_iter=steps, line_search_fn="strong_wolfe", tolerance_change=1e-9)

    def closure():
        opt.zero_grad()
        v = loss()
        v.backward()
        return v

    opt.step(closure)
    return loss().item()


def disagreement(e, lam0, n=11, step=0.35):
    """Variance of the probabilities between n opinions on the same evidence, averaged over the classes.

    The prior strengths of the opinions are evenly spaced in log10 around lam0. Ablation study only.
    """
    lam = lam0 * 10 ** (step * (torch.arange(n, dtype=torch.float32) - n // 2))
    E = e.sum(1)
    s = ((e / E.clamp_min(1e-9)[:, None]) ** 2).sum(1)
    return (K * lam / (E[:, None] + K * lam)).var(1) * (s - 1 / K) / K


def fit_medl(
    D, lam0, intermediate="class distances", rule=("novelty",), output="raw", adapt="prior strength"
):
    """Fits M-EDL on the image set D and returns it as a function f(D) -> (P, e, k).

    The output layer and five intermediate layers of the network each give an opinion on the class.
    The evidence E of the network is distributed among the classes in proportion to

        q_k  ~  (e_k / E)^g0  prod_l D_lk^(-g_l),

    where D_lk is the squared Mahalanobis distance to the training images of class k at layer l.
    The prior strength grows with the novelty N, the mean log distance to the images of the predicted class,

        ln k  =  ln lam0 + b0 + b1 N.

    The eight parameters g0, g1 to g5, b0, and b1 minimize the Brier score on held-out images and their
    perturbed copies. The article writes e, E, and q of this function with a tilde.

    The other arguments select the variants of the ablation study.
    intermediate  "class distances", "gaussian" (likelihood of a Gaussian distribution for each class),
                  "probes" (trained linear classifiers), or None (output layer alone)
    rule          signals of the prior strength, "novelty", "total evidence", "disagreement" (of opinions with
                  different prior strengths), and "novelty without the label" (distance to
                  all training images)
    output        "raw" (logit above the smallest logit) or "softplus" (evidence of the training loss)
    adapt         "prior strength" or "temperature" (one exponent of the proportions per image)
    """
    target, n = one_hot(D["y"], K).float(), len(D["y"])
    layers = {None: 0, "probes": D["l"].shape[1] if "l" in D else 0}.get(intermediate, D["c"].shape[1])
    start = {"class distances": 5.0, "gaussian": 1.0, "probes": 0.05, None: 0.0}[intermediate]

    def excess(D):
        """Log distance to each class above that of the nearest class, images x layers x classes."""
        if intermediate == "probes":
            return D["l"].max(2, keepdim=True)[0] - D["l"]
        c = D["c"].exp() if intermediate == "gaussian" else D["c"]
        return c - c.min(2, keepdim=True)[0]

    def combine(D, g0, g):
        """Total evidence E of the network and the proportions q of the classes in all opinions."""
        e = evidence(D["z"]) if output == "raw" else softplus(D["z"])
        score = g0.exp() * (e / e.max(1, keepdim=True)[0].clamp_min(1e-9)).clamp_min(1e-9).log()
        if layers:
            score = score - (softplus(g)[:, None] * excess(D)).sum(1)
        return e.sum(1, keepdim=True).clamp_min(1e-9), torch.softmax(score, 1)

    def novelty(D, q):
        label = q.argmax(1)[:, None, None].expand(-1, D["c"].shape[1], 1)
        return D["c"].gather(2, label)[:, :, 0].mean(1)

    def signals(D, E, q):
        x = {
            "novelty": lambda: novelty(D, q),
            "total evidence": lambda: E[:, 0].log(),
            "disagreement": lambda: disagreement(E * q, lam0).clamp_min(1e-12).log(),
            "novelty without the label": lambda: D["n"],
        }
        return torch.stack([x[s]() for s in rule], 1) if rule else torch.zeros(len(q), 0)

    with torch.no_grad():  # the signals are standardized during the fit
        x = signals(D, *combine(D, torch.tensor(0.0), torch.full((layers,), start)))
        m, s = x.mean(0), x.std(0).clamp_min(1e-6)

    def apply(D, b, g0, g):
        E, q = combine(D, g0, g)
        t = (b[0] + (signals(D, E, q) - m) / s @ b[1:]).clamp(-20, 20)
        if adapt == "temperature":
            return torch.softmax(q.clamp_min(1e-30).log() * torch.exp(-t)[:, None], 1), None, None
        e, k = E * q, lam0 * t.exp()
        return probs(e, k), e, k

    def objective(b, g0, g):
        """Brier score with a small quadratic penalty."""
        score = ((apply(D, b, g0, g)[0] - target) ** 2).sum(1).mean()
        return score + ((b[1:] ** 2).sum() + 1e-3 * (softplus(g) ** 2).sum()) / n + 1e-5 * g0**2

    for scale in (1.0, 0.2, 0.04, 0.0):  # the further starts are used only when the fit diverges
        b = torch.zeros(1 + len(rule), requires_grad=True)
        g0 = torch.tensor(0.0, requires_grad=True)
        g = torch.full((layers,), start * scale, requires_grad=True)
        try:
            value = lbfgs([b, g0, g], lambda: objective(b, g0, g))
        except RuntimeError:
            continue
        if np.isfinite(value):
            break
    else:
        raise RuntimeError("the fit of M-EDL diverged from every start")
    b, g0, g = b.detach(), g0.detach(), g.detach()

    f = torch.no_grad()(lambda D: apply(D, b, g0, g))
    f.relabel, f.parameters = True, 2 + len(rule) + layers
    f.numbers = {
        "g0": g0.exp().item(),
        "g": softplus(g).tolist(),
        "b0": (b[0] - (b[1:] / s) @ m).item(),
        "b1": (b[1:] / s).tolist(),
        "weights of the standardized signals": b[1:].tolist(),
    }
    f.novelty = torch.no_grad()(lambda D: novelty(D, combine(D, g0, g)[1]) if "novelty" in rule else None)
    return f
