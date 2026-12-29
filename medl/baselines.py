"""The compared post-hoc methods.

Every fit returns a function f(D) -> (P, e, k) with the class probabilities P and, for methods that return an
opinion, the evidence e and the prior strength k of each image (None for the others). f.relabel is True for the
methods that choose the label themselves (M-EDL and LATES), all others keep the label of the network.
"""

import numpy as np
import torch
from scipy.optimize import minimize, minimize_scalar
from sklearn.isotonic import IsotonicRegression
from torch.nn.functional import one_hot, softplus

from .data import K
from .method import fit_medl
from .metrics import brier, nll
from .opinion import probs


def temperature(z, t):
    """Temperature scaling (Guo et al.) of the logits. t is a number or one value per image."""
    return torch.softmax(z / torch.as_tensor(t, dtype=z.dtype).reshape(-1, 1), 1)


def fit_one_number(family, z, y, criterion, lo=1e-4, hi=1e4):
    """Best single number of family(z, number) on the images of the fit.

    Coarse grid, then a bounded search around its best point.
    """
    f = lambda t: criterion(family(z, float(np.exp(t))), y)
    grid = np.linspace(np.log(lo), np.log(hi), 41)
    i = int(np.clip(np.argmin([f(t) for t in grid]), 1, 39))
    r = minimize_scalar(f, bounds=(grid[i - 1], grid[i + 1]), method="bounded", options={"xatol": 1e-4})
    return float(np.exp(r.x))


def fit_network_temperature(z, y, seed, steps=100_000, batch=1000, lr=5e-5):
    """Parameterized temperature scaling (Tomani et al.), one temperature per image from a network with
    two hidden layers of five units that reads the sorted outputs.

    Settings, loss, start values and optimizer (Adam) of the paper and its public code. The outputs are
    first divided by the number of temperature scaling, because those of evidential networks reach -1000
    and the method expects the range of softmax networks.
    """
    rng, t0 = np.random.default_rng(seed), fit_one_number(temperature, z, y, nll)
    P = [
        f((a, b))
        for a, b in ((K, 5), (5, 5), (5, 1))
        for f in (lambda d: rng.uniform(-1, 1, d) * np.sqrt(6 / sum(d)), lambda d: np.zeros(d[1]))
    ]
    P = [p.astype(np.float32) for p in P]
    first, second = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]

    def forward(s, W1, b1, W2, b2, W3, b3):  # s holds the outputs of each image in descending order
        h1 = np.maximum(s @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        t = h2 @ W3 + b3
        q = np.exp((s - s[:, :1]) / np.maximum(np.abs(t), 1e-12))
        return h1, h2, t, q / q.sum(1, keepdims=True)

    order = lambda z: z.argsort(1, descending=True)
    X, Y, i = (
        (z / t0).gather(1, order(z)).numpy(),
        one_hot(y, K).gather(1, order(z)).numpy().astype(np.float32),
        len(z),
    )
    for step in range(1, steps + 1):
        if i >= len(X):
            j, i = rng.permutation(len(X)), 0
        s, Yb = X[j[i : i + batch]], Y[j[i : i + batch]]
        i += batch
        # gradient of the mean squared error, by hand because 100,000 steps are slow otherwise
        h1, h2, t, Q = forward(s, *P)
        d = 2 / Q.size * (Q - Yb)
        d = Q * (d - (Q * d).sum(1, keepdims=True))
        d3 = -(d * s).sum(1, keepdims=True) / np.maximum(t * t, 1e-24) * np.sign(t)
        d2 = d3 @ P[4].T * (h2 > 0)
        d1 = d2 @ P[2].T * (h1 > 0)
        for p, g, m, v in zip(
            P, (s.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)), first, second
        ):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= lr * np.sqrt(1 - 0.999**step) / (1 - 0.9**step) * m / (np.sqrt(v) + 1e-7)

    def f(z):
        o = order(z)
        return torch.zeros_like(z).scatter(1, o, torch.tensor(forward((z / t0).gather(1, o).numpy(), *P)[-1]))

    f.parameters = sum(p.size for p in P)
    return f


def fit_ensemble(z, y):
    """Ensemble temperature scaling (Zhang et al.), w1 softmax(z / t) + w2 softmax(z) + w3 / K with
    weights that sum to one, both steps with the squared error.
    """
    t = fit_one_number(temperature, z, y, brier)
    terms = lambda z: torch.stack(
        [temperature(z, t), torch.softmax(z, 1), torch.full_like(z, 1 / K)]
    ).double()
    Q, Y = terms(z).numpy(), one_hot(y, K).double().numpy()
    A, b = np.einsum("ank,bnk->ab", Q, Q) / len(Y), np.einsum("ank,nk->a", Q, Y) / len(Y)
    w = minimize(
        lambda w: w @ A @ w - 2 * w @ b,
        (1.0, 0.0, 0.0),
        jac=lambda w: 2 * (A @ w - b),
        method="SLSQP",
        bounds=[(0, 1)] * 3,
        constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
        tol=1e-12,
    ).x
    return lambda z: (torch.tensor(w)[:, None, None] * terms(z)).sum(0).float()


def fit_dac(D, squared=True):
    """Density-aware calibration (Tomani et al., ICML 2023) followed by ensemble temperature scaling.

    The temperature of an image is a weighted sum of its distances to the 50th nearest training image at
    six layers plus a bias, with weights of at least zero. Loss, optimizer and bounds of the public code,
    and the better of two starts. The outputs are first divided by the number of temperature scaling, as
    for the network temperature.
    """
    t0 = fit_one_number(temperature, D["z"], D["y"], nll)
    dist = lambda D: ((2 * D["d"].clamp_min(0)) ** (1.0 if squared else 0.5)).double().numpy()
    s, y1, z = dist(D), one_hot(D["y"], K).double().numpy(), (D["z"] / t0).double().numpy()
    z = z - z.max(1, keepdims=True)
    T = lambda w, s: np.maximum(s @ w[:-1] + w[-1], 1e-20)

    def loss(w):
        t = T(w, s)
        q = np.exp(z / t[:, None])
        q /= q.sum(1, keepdims=True)
        g = 2 * (q - y1) * q
        d = -(g * (z - (q * z).sum(1, keepdims=True))).sum(1) / t**2 * (t > 1e-20)
        return ((q - y1) ** 2).sum(1).mean(), np.r_[(d[:, None] * s).mean(0), d.mean()]

    # from the public start alone, all temperatures collapse to zero on four EDL networks
    starts = np.ones(s.shape[1] + 1), np.r_[np.full(s.shape[1], 0.1), 1.0]
    w = min(
        (
            minimize(
                loss,
                x,
                jac=True,
                method="L-BFGS-B",
                bounds=[(0, 1e4)] * s.shape[1] + [(-100, 100)],
                tol=1e-12,
            )
            for x in starts
        ),
        key=lambda r: r.fun,
    ).x
    scaled = lambda D: (D["z"] / t0 / torch.tensor(T(w, dist(D)))[:, None]).float()
    g = fit_ensemble(scaled(D), D["y"])
    f = lambda D: (g(scaled(D)), None, None)
    f.parameters = len(w) + 3
    f.weights = w.round(3).tolist()
    return f


def fit_lates(D):
    """Layer-stack temperature scaling (Khalifa et al.).

    The logits of linear probes behind every convolutional layer and of the network are added with weights
    of at least zero, fitted with the negative log-likelihood, which is a convex problem. The probes were
    trained on the training images (extract.py).
    """
    stack = lambda D: torch.cat([D["l"], D["z"][:, None]], 1).double().numpy()
    x, y = stack(D), D["y"].numpy()
    s = np.abs(x).mean((0, 2))
    x = x / s[:, None]
    T, i = np.eye(K)[y], np.arange(len(y))

    def loss(b):
        u = np.einsum("nlk,l->nk", x, b)
        u -= u.max(1, keepdims=True)
        q = np.exp(u)
        q /= q.sum(1, keepdims=True)
        return -np.log(np.maximum(q[i, y], 1e-300)).mean(), np.einsum("nlk,nk->l", x, q - T) / len(y)

    b = (
        minimize(
            loss,
            np.full(len(s), 0.1),
            jac=True,
            method="L-BFGS-B",
            bounds=[(0, None)] * len(s),
            options={"maxiter": 2000, "ftol": 1e-12},
        ).x
        / s
    )
    f = lambda D: (torch.softmax(torch.tensor(np.einsum("nlk,l->nk", stack(D), b)), 1).float(), None, None)
    f.relabel, f.parameters, f.weights = True, len(b), b.tolist()
    return f


def top_label(z, y, lam, bins=0):
    """Isotonic regression (bins=0) or histogram binning of the confidence.

    The other classes keep their proportions.
    """
    conf = lambda z: probs(softplus(z), lam).max(1)[0].double().numpy()
    c, ok = conf(z), (z.argmax(1) == y).double().numpy()
    if bins:
        edges = np.quantile(c, np.linspace(0, 1, bins + 1)[1:-1])
        b = np.digitize(c, edges)
        value = np.array([ok[b == k].mean() if (b == k).any() else ok.mean() for k in range(bins)])
        g = lambda c: value[np.digitize(c, edges)]
    else:
        g = IsotonicRegression(y_min=1 / K, y_max=1, out_of_bounds="clip").fit(c, ok).predict

    def f(z):
        P = probs(softplus(z), lam)
        (old, h), new = P.max(1), torch.tensor(g(conf(z))).float().clamp(1 / K, 1 - 1e-6)
        P = P * ((1 - new) / (1 - old).clamp_min(1e-12))[:, None]
        P[torch.arange(len(P)), h] = new
        return P

    f.map = g
    return f


def isotonic_prior(z, y, lam, tie=0.01, reach=3.0):
    """Isotonic regression as a prior strength.

    Solving the probability of the predicted class for lam gives the strength that yields the fitted
    confidence, so the result is an opinion. A small share of the original confidence breaks the ties. The
    strength stays within a factor of 1000 of lam.
    """
    g = top_label(z, y, lam).map

    def f(D):
        e = softplus(D["z"])
        E, top, old = e.sum(1).double(), e.max(1)[0].double(), probs(e, lam).max(1)[0].double()
        c = (1 - tie) * torch.tensor(g(old.numpy())) + tie * old
        k = (
            torch.where(c < top / E, (top - c * E) / (K * c - 1).clamp_min(1e-9), 0.0)
            .clamp(lam * 10**-reach, lam * 10**reach)
            .float()
        )
        return probs(e, k), e, k

    return f


def fit_all(D, lam0, seed=0, network=True):
    """Every method of the main tables, fitted on the image set D. The first one is the network itself."""
    z, y, plain = D["z"], D["y"], lambda g: (lambda D: (g(D["z"]), None, None))
    one = lambda lam: (
        lambda D: (probs(softplus(D["z"]), lam), softplus(D["z"]), torch.full((len(D["z"]),), float(lam)))
    )
    t = fit_one_number(temperature, z, y, nll)
    l = fit_one_number(lambda z, l: probs(softplus(z), l), z, y, brier)
    iso = top_label(z, y, lam0)
    M = {
        "original": one(lam0),
        "temperature scaling": plain(lambda z: temperature(z, t)),
        "one tuned prior": one(l),
        "isotonic regression": plain(iso),
        "histogram binning": plain(top_label(z, y, lam0, 15)),
        "isotonic prior": isotonic_prior(z, y, lam0),
        "DAC": fit_dac(D),
        "LATES": fit_lates(D),
        "M-EDL": fit_medl(D, lam0),
    }
    if network:
        g = fit_network_temperature(z, y, seed)
        M["network temperature"] = plain(g)
        M["network temperature"].parameters = g.parameters
    M["temperature scaling"].number, M["one tuned prior"].number, M["isotonic regression"].map = t, l, iso.map
    return M


def label(f, D, P):
    """Label of the method f. Only M-EDL and LATES may differ from the network."""
    return P.argmax(-1) if getattr(f, "relabel", False) else D["z"].argmax(-1)
