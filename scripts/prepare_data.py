"""Downloads CIFAR-10, CIFAR-100, and SVHN and writes all image sets in the format of extract.py.

usage: prepare_data.py CIFAR10C DATA

CIFAR10C  folder with the .npy files of CIFAR-10-C (https://zenodo.org/records/2535967)
DATA      output folder. The downloads of torchvision go to DATA/downloads and can be deleted afterwards.

c10_train.npz, c10_test.npz, svhn_test.npz, c100_test.npz   images x (N x 32 x 32 x 3, uint8) and labels y
c10c.npy        first 2,000 test images of CIFAR-10-C, 19 corruptions x 5 severities x 2,000 images
c10c_fresh.npy  the same for the images 4,001 to 6,000
"""

import pathlib
import sys

import numpy as np
from torchvision.datasets import CIFAR10, CIFAR100, SVHN

from medl import CORRUPTIONS


def corrupted_images(folder, first, n=2000):
    """The images first to first + n of every corruption and severity. Each file holds five blocks of 10,000."""
    blocks = lambda f: [np.load(f, mmap_mode="r")[s * 10000 + first :][:n] for s in range(5)]
    return np.stack([np.stack(blocks(pathlib.Path(folder) / f"{name}.npy")) for name in CORRUPTIONS])


if __name__ == "__main__":
    source, data = map(pathlib.Path, sys.argv[1:3])
    data.mkdir(parents=True, exist_ok=True)
    get = dict(root=data / "downloads", download=True)
    for name, d in (
        ("c10_train", CIFAR10(train=True, **get)),
        ("c10_test", CIFAR10(train=False, **get)),
        ("c100_test", CIFAR100(train=False, **get)),
    ):
        np.savez(data / f"{name}.npz", x=d.data, y=np.array(d.targets))
    d = SVHN(split="test", **get)
    np.savez(data / "svhn_test.npz", x=d.data.transpose(0, 2, 3, 1), y=np.array(d.labels))
    np.save(data / "c10c.npy", corrupted_images(source, 0))
    np.save(data / "c10c_fresh.npy", corrupted_images(source, 4000))
