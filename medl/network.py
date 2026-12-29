"""The public evidential networks (VGG-16) and everything that M-EDL and the compared methods read from them."""

import numpy as np
import torch
from torch import nn
from torch.nn.functional import normalize, one_hot

from .perturb import perturbed_copy

WIDTHS = [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"]
# first channel of every convolutional layer in the list of all channels
CUT = np.r_[0, np.cumsum([w for w in WIDTHS if w != "M"])].tolist()
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# full precision, so that GPU and CPU give the same outputs
torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False


class Net(nn.Module):
    """VGG-16 with batch normalization, as in the public code."""

    def __init__(self):
        super().__init__()
        layers, c = [], 3
        for w in WIDTHS:
            layers += (
                [nn.MaxPool2d(2, 2)]
                if w == "M"
                else [nn.Conv2d(c, w, 3, padding=1), nn.BatchNorm2d(w), nn.ReLU(inplace=True)]
            )
            c = c if w == "M" else w
        self.sequential = nn.Module()
        self.sequential.features = nn.Sequential(*layers)
        self.sequential.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(True),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        """Logits, the statistics that enter the last batch normalization of each of the five blocks,
        unit-length features at six layers (DAC) and the mean activation of all channels of the 13
        convolutional layers (LATES).

        The statistics are the mean and the log variance of every channel, relative to the values that
        the layer stored in training.
        """
        layers, stats, features, means = self.sequential.features, [], [], []
        for i, m in enumerate(layers):
            if isinstance(m, nn.BatchNorm2d) and isinstance(layers[i + 2], nn.MaxPool2d):
                var, mean = torch.var_mean(x, (2, 3), unbiased=False)
                stats.append(
                    torch.cat(
                        [(mean - m.running_mean) / m.running_var.sqrt(), (var / m.running_var + 1e-3).log()],
                        1,
                    )
                )
            x = m(x)
            if isinstance(m, nn.ReLU):
                means.append(x.mean((2, 3)))
            if isinstance(m, nn.MaxPool2d):
                features.append(normalize(x.mean((2, 3)), dim=1))
        z = self.sequential.classifier(x.flatten(1))
        return z, stats, features + [normalize(z, dim=1)], torch.cat(means, 1)


def load(path, seed):
    c = torch.load(path, map_location="cpu", weights_only=True)
    net = Net()
    net.load_state_dict(c["model_state_dict"])
    assert c["model_config_dict"]["seed"] == seed
    return net.eval().to(DEVICE)


def split(seed, n=50000):
    """Training and held-out indices, with the same calls as the public code."""
    i = list(range(n))
    np.random.seed(seed)
    np.random.shuffle(i)
    return np.array(i[: int(0.95 * n)]), np.array(i[int(0.95 * n) :])


def tensor(x):
    return (
        x
        if torch.is_tensor(x)
        else torch.from_numpy(np.array(x)).to(DEVICE).permute(0, 3, 1, 2).float().div(255).contiguous()
    )


# ---------------------------------------------------------------- what M-EDL keeps from the training images


def add(sums, S, y):
    """Adds the statistics S of a batch with the labels y to the sums per class and the cross products of
    every layer.
    """
    S = [s.double() for s in S]
    if sums is None:
        sums = [[torch.zeros(10, s.shape[1]).to(s), torch.zeros(s.shape[1], s.shape[1]).to(s)] for s in S]
    for s, (a, b) in zip(S, sums):
        a.index_add_(0, y, s)
        b += s.T @ s
    return sums


def summarize(sums, count):
    """For every layer the mean of each class and the inverse of the covariance within the classes, which
    all classes share, and the same for all training images together (for the ablation study).
    """
    ridge, known, n = (
        lambda c: torch.linalg.inv(c + 1e-3 * c.diagonal().mean() * torch.eye(len(c)).to(c)).float(),
        [],
        count.sum(),
    )
    for a, b in sums:
        mu, m = a / count[:, None], a.sum(0) / n
        known.append(
            (
                mu.float(),
                ridge((b - (mu * count[:, None]).T @ mu) / n),
                m[None].float(),
                ridge(b / n - m[:, None] * m),
            )
        )
    return known


def distances(S, known):
    """Log of the squared Mahalanobis distance per dimension, to each class at each layer and to all
    training images as a mean over the layers.
    """

    def d(s, mu, W):
        v = s @ W
        return (
            (((v * s).sum(1, keepdim=True) - 2 * v @ mu.T + ((mu @ W) * mu).sum(1)) / s.shape[1])
            .clamp_min(1e-6)
            .log()
        )

    return torch.stack([d(s, mu, W) for s, (mu, W, _, _) in zip(S, known)], 1), torch.stack(
        [d(s, m, W)[:, 0] for s, (_, _, m, W) in zip(S, known)], 1
    ).mean(1)


def train_probe(x, y, layer, epochs=50, batch=128):
    """Linear probe of LATES behind one convolutional layer, on the mean activation of every channel.

    SGD with momentum 0.9 and the learning rate 0.01, which is halved every 10 epochs, as in the article.
    """
    W, b, T, g = (
        torch.zeros(x.shape[1], 10).to(x),
        torch.zeros(10).to(x),
        one_hot(y, 10).to(x),
        torch.Generator().manual_seed(layer),
    )
    vW, vb = torch.zeros_like(W), torch.zeros_like(b)
    for epoch in range(epochs):
        lr, order = 0.01 * 0.5 ** (epoch // 10), torch.randperm(len(x), generator=g).to(x.device)
        for i in range(0, len(x) - batch + 1, batch):
            j = order[i : i + batch]
            q = x[j]
            e = (torch.softmax(q @ W + b, 1) - T[j]) / batch
            vW.mul_(0.9).add_(q.T @ e)
            vb.mul_(0.9).add_(e.sum(0))
            W.sub_(vW, alpha=lr)
            b.sub_(vb, alpha=lr)
    return W, b


class Reader:
    """A frozen network with what M-EDL, DAC and LATES keep from its training images."""

    @torch.inference_mode()
    def __init__(self, net, x, y, batch=500):
        self.net, self.batch, self.bank, n, sums = net, batch, None, len(x), None
        y = torch.from_numpy(np.asarray(y, np.int64)).to(DEVICE)
        for i in range(0, n, batch):
            _, S, F, A = net(tensor(x[i : i + batch]))
            sums = add(sums, S, y[i : i + batch])
            if self.bank is None:
                self.bank = [torch.empty(n, f.shape[1]).to(f) for f in F]
                means = torch.empty(n, CUT[-1]).to(A)
            means[i : i + batch] = A
            for f, b in zip(F, self.bank):
                b[i : i + batch] = f
        self.known = summarize(sums, torch.bincount(y, minlength=10).double())
        self.probes = [
            train_probe(means[:, a:b].contiguous(), y, l) for l, (a, b) in enumerate(zip(CUT[:-1], CUT[1:]))
        ]

    @torch.inference_mode()
    def look(self, x):
        z, S, F, A = self.net(tensor(x))
        c, n = distances(S, self.known)
        return {
            "z": z,
            "c": c,
            "n": n,
            "d": torch.stack([1 - (f @ b.T).topk(50, 1)[0][:, -1] for f, b in zip(F, self.bank)], 1),
            "l": torch.stack([A[:, a:b] @ W + v for (W, v), a, b in zip(self.probes, CUT[:-1], CUT[1:])], 1),
        }

    def __call__(self, x):
        R = [self.look(x[i : i + self.batch]) for i in range(0, len(x), self.batch)]
        return {
            q: torch.cat([r[q] for r in R]).cpu().numpy().astype(np.float32 if q in "zcn" else np.float16)
            for q in R[0]
        }


def copies(x, seed, n=5):
    """n perturbed copies of every image."""
    return torch.stack([perturbed_copy(x, seed + 10_000 * i) for i in range(n)])


def augment(x, rng):
    """Flip, crop with padding 4 and rotation up to 15 degrees, as in the public training code."""
    import torchvision.transforms as T
    from PIL import Image

    torch.manual_seed(int(rng.integers(1 << 31)))
    t = T.Compose([T.RandomHorizontalFlip(), T.RandomCrop(32, 4), T.RandomRotation(15)])
    return np.stack([np.asarray(t(Image.fromarray(a))) for a in x])
