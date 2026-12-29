import os

import numpy as np
import pandas as pd
import torch
import torch.utils.data as td
import torchvision.datasets as tvd
import torchvision.transforms as tvt
import sklearn.datasets as skd
from PIL import Image
from torch.utils.data.sampler import SubsetRandomSampler


curr_dir = os.getcwd()
DATASET_DIR = './data/'

CIFAR10C_CORRUPTIONS = [
    'gaussian_noise', 'shot_noise', 'impulse_noise', 'defocus_blur',
    'glass_blur', 'motion_blur', 'zoom_blur', 'snow', 'frost', 'fog',
    'brightness', 'contrast', 'elastic_transform', 'pixelate',
    'jpeg_compression', 'speckle_noise', 'gaussian_blur', 'spatter',
    'saturate',
]


def _targets_for_dataset(dataset):
    if isinstance(dataset, td.ConcatDataset):
        return np.concatenate([_targets_for_dataset(part) for part in dataset.datasets])
    if not hasattr(dataset, 'targets'):
        raise TypeError(
            f"Cannot construct a long-tailed split for {type(dataset).__name__}: "
            "dataset does not expose targets."
        )
    targets = dataset.targets
    if torch.is_tensor(targets):
        targets = targets.detach().cpu().numpy()
    return np.asarray(targets).reshape(-1)


def _long_tail_indices(dataset, num_classes, imbalance_factor, seed):
    if not 0 < imbalance_factor <= 1:
        raise ValueError("imbalance_factor must be in the interval (0, 1].")

    targets = _targets_for_dataset(dataset)
    if len(targets) != len(dataset):
        raise ValueError(
            f"Dataset target count ({len(targets)}) does not match its length "
            f"({len(dataset)})."
        )

    rng = np.random.RandomState(seed)
    max_samples = max(
        np.count_nonzero(targets == class_id)
        for class_id in range(num_classes)
    )
    selected_indices = []
    for class_id in range(num_classes):
        class_indices = np.flatnonzero(targets == class_id)
        rng.shuffle(class_indices)
        class_count = int(
            max_samples * imbalance_factor ** (class_id / (num_classes - 1.0))
        )
        selected_indices.extend(class_indices[:class_count])
    return selected_indices


class CIFAR10CDataset(td.Dataset):
    def __init__(self, corruption, severity, transform):
        if corruption not in CIFAR10C_CORRUPTIONS:
            raise ValueError(f"Unsupported CIFAR-10-C corruption: {corruption}")
        if severity not in range(1, 6):
            raise ValueError("CIFAR-10-C severity must be an integer from 1 to 5.")

        root = os.path.join(DATASET_DIR, 'CIFAR-10-C')
        data_path = os.path.join(root, f'{corruption}.npy')
        labels_path = os.path.join(root, 'labels.npy')
        if not os.path.isfile(data_path) or not os.path.isfile(labels_path):
            raise FileNotFoundError(
                "CIFAR-10-C data is missing. Expected "
                f"{data_path} and {labels_path}."
            )

        self.data = np.load(data_path, mmap_mode='r')
        self.labels = np.load(labels_path, mmap_mode='r')
        self.start = (severity - 1) * 10000
        self.end = severity * 10000
        if len(self.data) < self.end:
            raise ValueError(
                f"{data_path} has {len(self.data)} samples; severity {severity} "
                "requires at least 50000 samples."
            )
        if len(self.labels) not in (10000, 50000):
            raise ValueError(
                f"{labels_path} must contain either 10000 or 50000 labels, "
                f"found {len(self.labels)}."
            )
        self.transform = transform

    def __len__(self):
        return 10000

    def __getitem__(self, index):
        data_index = self.start + index
        image = Image.fromarray(np.array(self.data[data_index]))
        label_index = index if len(self.labels) == 10000 else data_index
        label = int(self.labels[label_index])
        return self.transform(image), label


def get_dataset_info(dataset_name):
    dims = (1, 28, 28)
    if dataset_name == 'segment_window_sky_missing':
        dataset = Dataset.segment_window_sky_missing(train=True)
        test_set = Dataset.segment_window_sky_missing(train=False)
        num_classes = 5
    elif dataset_name == 'segment_window_only':
        dataset = Dataset.segment_window_only()
        test_set = Dataset.segment_window_only()
        num_classes = 7
    elif dataset_name == 'segment_sky_only':
        dataset = Dataset.segment_sky_only()
        test_set = Dataset.segment_sky_only()
        num_classes = 7
    elif dataset_name == 'sensorless_drive_9_10_11_missing':
        dataset = Dataset.sensorless_drive_9_10_11_missing(train=True)
        test_set = Dataset.sensorless_drive_9_10_11_missing(train=False)
        num_classes = 8
    elif dataset_name == 'sensorless_drive_9_only':
        dataset = Dataset.sensorless_drive_9_only()
        test_set = Dataset.sensorless_drive_9_only()
        num_classes = 11
    elif dataset_name == 'sensorless_drive_10_11_only':
        dataset = Dataset.sensorless_drive_10_11_only()
        test_set = Dataset.sensorless_drive_10_11_only()
        num_classes = 11
    elif dataset_name == 'MNIST':
        dataset = Dataset.mnist(train=True)
        test_set = Dataset.mnist(train=False)
        num_classes = 10
    elif dataset_name == 'KMNIST':
        dataset = Dataset.kmnist(train=True)
        test_set = Dataset.kmnist(train=False)
        num_classes = 10
    elif dataset_name == 'FMNIST':
        dataset = Dataset.fashion_mnist(train=True)
        test_set = Dataset.fashion_mnist(train=False)
        num_classes = 10
    elif dataset_name == 'CIFAR10':
        dataset = Dataset.cifar10(
            train=True,
            image_transforms=[
                tvt.RandomHorizontalFlip(),
                tvt.RandomCrop(32, 4),
                tvt.RandomRotation(degrees=15),
            ],
        )
        test_set = Dataset.cifar10(train=False)
        num_classes = 10
        dims = (3, 32, 32)
    elif dataset_name == 'CIFAR10_oodom':
        dataset = Dataset.cifar10(
            train=True,
            image_transforms=[
                tvt.RandomHorizontalFlip(),
                tvt.RandomCrop(32, 4),
                tvt.RandomRotation(degrees=15),
            ],
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        test_set = Dataset.cifar10(
            train=False,
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        num_classes = 10
        dims = (3, 32, 32)
    elif dataset_name == 'CIFAR100':
        dataset = Dataset.cifar100(
            train=True,
            image_transforms=[
                tvt.RandomHorizontalFlip(),
                tvt.RandomCrop(32, 4),
                tvt.RandomRotation(degrees=15),
            ],
        )
        test_set = Dataset.cifar100(train=False)
        num_classes = 100
        dims = (3, 32, 32)
    elif dataset_name == 'CIFAR100_oodom':
        dataset = Dataset.cifar100(
            train=True,
            image_transforms=[
                tvt.RandomHorizontalFlip(),
                tvt.RandomCrop(32, 4),
                tvt.RandomRotation(degrees=15),
            ],
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        test_set = Dataset.cifar100(
            train=False,
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        num_classes = 100
        dims = (3, 32, 32)
    elif dataset_name == 'SVHN':
        dataset = Dataset.svhn(train=True)
        test_set = Dataset.svhn(train=False)
        num_classes = 10
        dims = (3, 32, 32)
    elif dataset_name == 'SVHN_oodom':
        dataset = Dataset.svhn(
            train=True,
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        test_set = Dataset.svhn(
            train=False,
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        num_classes = 10
        dims = (3, 32, 32)
    elif dataset_name == 'LSUN':
        dataset = Dataset.svhn(train=True)
        test_set = Dataset.svhn(train=False)
        num_classes = 10
    elif dataset_name == 'FAKE':
        dataset = Dataset.fake(train=True)
        test_set = Dataset.fake(train=False)
        num_classes = 10
    else:
        raise NotImplementedError

    return len(dataset), len(test_set), num_classes, dims


def get_dataset(
    dataset_name,
    batch_size,
    split=[.8, .2],
    seed=1,
    test_shuffle_seed=None,
    batch_size_eval=1024,
    n_test_data=None,
    id_dataset=None,
    use_legacy_aug=False,
    imbalance_factor=0.0,
):
    if dataset_name.startswith('CIFAR10C_'):
        try:
            corruption, severity_text = dataset_name[len('CIFAR10C_'):].rsplit('_S', 1)
            severity = int(severity_text)
        except (ValueError, TypeError) as error:
            raise ValueError(
                "CIFAR-10-C dataset names must use "
                "'CIFAR10C_<corruption>_S<severity>'."
            ) from error

        normalize = tvt.Normalize(
            (0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261)
        )
        test_set = CIFAR10CDataset(
            corruption,
            severity,
            tvt.Compose([tvt.ToTensor(), normalize]),
        )
        if n_test_data is not None:
            test_set = td.Subset(test_set, np.arange(min(n_test_data, len(test_set))))
        empty_dataset = td.Subset(test_set, [])
        empty_loader = td.DataLoader(
            empty_dataset, batch_size=batch_size, shuffle=False, num_workers=0
        )
        test_loader = td.DataLoader(
            test_set, batch_size_eval, shuffle=False, num_workers=0
        )
        return empty_loader, empty_loader, test_loader, torch.zeros(10, dtype=torch.long), 10

    cifar_norm = (
        [tvt.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))]
        if not use_legacy_aug else []
    )
    mnist_ood_norm = (
        [tvt.Normalize((0.1307,), (0.3081,))]
        if id_dataset == 'DMNIST' and dataset_name in ('KMNIST', 'FMNIST')
        else []
    )

    # A separate validation dataset is created for datasets whose training
    # transform contains random augmentation. It shares the same underlying
    # examples and indexing as `dataset`, but uses deterministic transforms.
    val_dataset = None

    if dataset_name == 'segment_window_sky_missing':
        dataset = Dataset.segment_window_sky_missing(train=True)
        test_set = Dataset.segment_window_sky_missing(train=False)
        output_dim = 5
    elif dataset_name == 'segment_window_only':
        dataset = Dataset.segment_window_only()
        test_set = Dataset.segment_window_only()
        output_dim = 7
    elif dataset_name == 'segment_sky_only':
        dataset = Dataset.segment_sky_only()
        test_set = Dataset.segment_sky_only()
        output_dim = 7
    elif dataset_name == 'sensorless_drive_9_10_11_missing':
        dataset = Dataset.sensorless_drive_9_10_11_missing(train=True)
        test_set = Dataset.sensorless_drive_9_10_11_missing(train=False)
        output_dim = 8
    elif dataset_name == 'sensorless_drive_9_only':
        dataset = Dataset.sensorless_drive_9_only()
        test_set = Dataset.sensorless_drive_9_only()
        output_dim = 11
    elif dataset_name == 'sensorless_drive_10_11_only':
        dataset = Dataset.sensorless_drive_10_11_only()
        test_set = Dataset.sensorless_drive_10_11_only()
        output_dim = 11
    elif dataset_name == 'MNIST':
        dataset = Dataset.mnist(train=True)
        test_set = Dataset.mnist(train=False)
        output_dim = 10
    elif dataset_name == 'DMNIST':
        dataset = Dataset.dirty_mnist(train=True)
        test_set = Dataset.dirty_mnist(train=False)
        output_dim = 10
    elif dataset_name == 'KMNIST':
        dataset = Dataset.kmnist(train=True, tensor_transforms=mnist_ood_norm)
        test_set = Dataset.kmnist(train=False, tensor_transforms=mnist_ood_norm)
        output_dim = 10
    elif dataset_name == 'FMNIST':
        dataset = Dataset.fashion_mnist(train=True, tensor_transforms=mnist_ood_norm)
        test_set = Dataset.fashion_mnist(train=False, tensor_transforms=mnist_ood_norm)
        output_dim = 10
    elif dataset_name == 'EMNIST':
        dataset = Dataset.emnist(train=True)
        test_set = Dataset.emnist(train=False)
        output_dim = 26
    elif dataset_name == 'CIFAR10':
        if use_legacy_aug:
            # Legacy training augmentation, with a separate deterministic
            # validation view over the same CIFAR-10 training examples.
            dataset = Dataset.cifar10(
                train=True,
                image_transforms=[
                    tvt.RandomHorizontalFlip(),
                    tvt.RandomCrop(32, 4),
                    tvt.RandomRotation(degrees=15),
                ],
            )
            val_dataset = Dataset.cifar10(train=True)
            test_set = Dataset.cifar10(train=False)
        else:
            cifar_norm = [
                tvt.Normalize(
                    (0.4914, 0.4822, 0.4465),
                    (0.247, 0.243, 0.261),
                )
            ]
            dataset = Dataset.cifar10(
                train=True,
                image_transforms=[
                    tvt.RandomCrop(32, 4),
                    tvt.RandomHorizontalFlip(),
                ],
                tensor_transforms=cifar_norm,
            )
            # Validation has no RandomCrop / RandomHorizontalFlip.
            val_dataset = Dataset.cifar10(
                train=True,
                tensor_transforms=cifar_norm,
            )
            test_set = Dataset.cifar10(
                train=False,
                tensor_transforms=cifar_norm,
            )
        output_dim = 10
    elif dataset_name == 'CIFAR10_oodom':
        oodom_norm = [tvt.Lambda(lambda x: x * 255.)]
        dataset = Dataset.cifar10(
            train=True,
            image_transforms=[
                tvt.RandomHorizontalFlip(),
                tvt.RandomCrop(32, 4),
                tvt.RandomRotation(degrees=15),
            ],
            tensor_transforms=oodom_norm,
        )
        val_dataset = Dataset.cifar10(
            train=True,
            tensor_transforms=oodom_norm,
        )
        test_set = Dataset.cifar10(
            train=False,
            tensor_transforms=oodom_norm,
        )
        output_dim = 10
    elif dataset_name == 'CIFAR100':
        if not use_legacy_aug:
            c100_norm = [
                tvt.Normalize(
                    (0.5071, 0.4867, 0.4408),
                    (0.2675, 0.2565, 0.2761),
                )
            ]
            dataset = Dataset.cifar100(
                train=True,
                image_transforms=[
                    tvt.RandomCrop(32, 4),
                    tvt.RandomHorizontalFlip(),
                ],
                tensor_transforms=c100_norm,
            )
            # Validation has deterministic transforms only.
            val_dataset = Dataset.cifar100(
                train=True,
                tensor_transforms=c100_norm,
            )
            test_set = Dataset.cifar100(
                train=False,
                tensor_transforms=c100_norm,
            )
        else:
            dataset = Dataset.cifar100(
                train=True,
                image_transforms=[
                    tvt.RandomHorizontalFlip(),
                    tvt.RandomCrop(32, 4),
                    tvt.RandomRotation(degrees=15),
                ],
            )
            val_dataset = Dataset.cifar100(train=True)
            test_set = Dataset.cifar100(train=False)
        output_dim = 100
    elif dataset_name == 'CIFAR100_oodom':
        oodom_norm = [tvt.Lambda(lambda x: x * 255.)]
        dataset = Dataset.cifar100(
            train=True,
            image_transforms=[
                tvt.RandomHorizontalFlip(),
                tvt.RandomCrop(32, 4),
                tvt.RandomRotation(degrees=15),
            ],
            tensor_transforms=oodom_norm,
        )
        val_dataset = Dataset.cifar100(
            train=True,
            tensor_transforms=oodom_norm,
        )
        test_set = Dataset.cifar100(
            train=False,
            tensor_transforms=oodom_norm,
        )
        output_dim = 100
    elif dataset_name == 'SVHN':
        dataset = Dataset.svhn(train=True, tensor_transforms=cifar_norm)
        test_set = Dataset.svhn(train=False, tensor_transforms=cifar_norm)
        output_dim = 10
    elif dataset_name == 'DTD':
        dataset = Dataset.dtd(
            train=True,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.dtd(
            train=False,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 47
    elif dataset_name == 'GTSRB':
        dataset = Dataset.GTSRB(
            train=True,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.GTSRB(
            train=False,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 50
    elif dataset_name == 'OxfordIIITPet':
        dataset = Dataset.OxfordIIITPet(
            train=True,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.OxfordIIITPet(
            train=False,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 37
    elif dataset_name == 'FGVCAircraft':
        dataset = Dataset.FGVCAircraft(
            train=True,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.FGVCAircraft(
            train=False,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 100
    elif dataset_name == 'SVHN_oodom':
        dataset = Dataset.svhn(
            train=True,
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        test_set = Dataset.svhn(
            train=False,
            tensor_transforms=[tvt.Lambda(lambda x: x * 255.)],
        )
        output_dim = 10
    elif dataset_name == 'LSUN':
        dataset = Dataset.lsun(train=True)
        test_set = Dataset.lsun(train=False)
        output_dim = 10
    elif dataset_name == 'FAKE':
        dataset = Dataset.fake(train=True)
        test_set = Dataset.fake(train=False)
        output_dim = 10
    elif dataset_name == 'LFWPeople':
        dataset = Dataset.LFWPeople(
            train=True,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.LFWPeople(
            train=False,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 5749  # ?
    elif dataset_name == 'Places365':
        dataset = Dataset.Places365(
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.Places365(
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 5749  # ?
    elif dataset_name == 'Flowers102':
        dataset = Dataset.Flowers102(
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.Flowers102(
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 211  # ?
    elif dataset_name == 'Food101':
        dataset = Dataset.Food101(
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        test_set = Dataset.Food101(
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=cifar_norm,
        )
        output_dim = 101  # ?
    elif dataset_name == 'TinyImageNet':
        c100_norm = [
            tvt.Normalize(
                (0.5071, 0.4867, 0.4408),
                (0.2675, 0.2565, 0.2761),
            )
        ]
        dataset = Dataset.TinyImageNet(
            train=True,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=c100_norm,
        )
        test_set = Dataset.TinyImageNet(
            train=False,
            image_transforms=[tvt.Resize((32, 32))],
            tensor_transforms=c100_norm,
        )
        output_dim = 200
    elif dataset_name == 'random_noise':
        train_num_images, test_num_images, num_classes, dims = get_dataset_info(id_dataset)
        dataset = Dataset.random_noise_image_dataset(
            num_classes=num_classes,
            num_images_per_class=train_num_images // num_classes,
            dims=dims,
        )
        test_set = Dataset.random_noise_image_dataset(
            num_classes=num_classes,
            num_images_per_class=test_num_images // num_classes,
            dims=dims,
        )
        output_dim = num_classes
    else:
        raise NotImplementedError(f"Unsupported dataset: {dataset_name}")

    indices = list(range(len(dataset)))
    if not np.isclose(np.sum(split), 1.0):
        raise ValueError(f"split must sum to 1.0, got {split}")
    train_fraction = split[0]

    if imbalance_factor:
        if dataset_name != 'CIFAR10':
            raise ValueError("Long-tailed sampling is currently supported only for CIFAR10.")
        indices = _long_tail_indices(dataset, output_dim, imbalance_factor, seed)

    np.random.seed(seed)
    torch.manual_seed(seed)
    np.random.shuffle(indices)

    split_index = int(len(indices) * train_fraction)
    train_indices, val_indices = indices[:split_index], indices[split_index:]

    train_sampler = SubsetRandomSampler(train_indices)

    train_loader = td.DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=0,
    )

    # Crucial: validation uses a deterministic transform for CIFAR datasets.
    # The indices are shared with the training dataset, preserving the exact
    # train/validation split (including long-tail sampling).
    validation_source = val_dataset if val_dataset is not None else dataset
    if len(validation_source) != len(dataset):
        raise RuntimeError(
            "Training and validation datasets must have the same length for "
            "shared train/validation indices: "
            f"train={len(dataset)}, validation={len(validation_source)}."
        )

    val_subset = td.Subset(validation_source, val_indices)
    val_loader = td.DataLoader(
        val_subset,
        batch_size=batch_size_eval,
        shuffle=False,
        num_workers=0,
    )

    if n_test_data is not None:
        test_set = td.Subset(test_set, np.arange(min(n_test_data, len(test_set))))
    test_loader = td.DataLoader(
        test_set,
        batch_size_eval,
        shuffle=False,
        num_workers=0,
    )

    N = torch.zeros(output_dim, dtype=torch.long)
    for _, Y in train_loader:
        N.scatter_add_(0, Y, torch.ones_like(Y))

    return train_loader, val_loader, test_loader, N, output_dim


class Dataset:
    """
    The dataset class provides static methods to use different datasets and their splits.

    All image transforms are applied before ToTensor; tensor transforms are applied
    after ToTensor. Training and validation splits are created by get_dataset().
    """

    @classmethod
    def toy_classification(cls):
        X, y = skd.make_blobs(
            3072,
            2,
            centers=[(-1, 0), (1, 0), (0.5, 0.5)],
            cluster_std=0.25,
            random_state=42,
        )
        return cls._tensor_dataset(X.astype(np.float32), y.astype(np.int64))

    @classmethod
    def _tensor_dataset(cls, X, y):
        return td.TensorDataset(torch.from_numpy(X), torch.from_numpy(y))

    @classmethod
    def segment_window_sky_missing(cls, train=True):
        directory_dataset = '/nfs/staff-hdd/charpent/dirichlet-robustness/datasets/segmentation/'
        values = pd.read_csv(
            directory_dataset + 'segment_window_sky_missing.csv',
            header=0,
            index_col=0,
        ).values
        n_data, input_dim = values.shape[0], values.shape[1] - 1
        if train:
            X, y = values[:int(.8 * n_data), :-1], np.squeeze(values[:int(.8 * n_data), -1:])
        else:
            X, y = values[int(.8 * n_data):, :-1], np.squeeze(values[int(.8 * n_data):, -1:])
        return cls._tensor_dataset(X.astype(np.float32), y.astype(np.int64))

    @classmethod
    def segment_window_only(cls):
        directory_dataset = '/nfs/staff-hdd/charpent/dirichlet-robustness/datasets/segmentation/'
        values = pd.read_csv(
            directory_dataset + 'segment_window_only.csv', header=0, index_col=0
        ).values
        X, y = values[:, :-1], np.squeeze(values[:, -1:])
        return cls._tensor_dataset(X.astype(np.float32), y.astype(np.int64))

    @classmethod
    def segment_sky_only(cls):
        directory_dataset = '/nfs/staff-hdd/charpent/dirichlet-robustness/datasets/segmentation/'
        values = pd.read_csv(
            directory_dataset + 'segment_sky_only.csv', header=0, index_col=0
        ).values
        X, y = values[:, :-1], np.squeeze(values[:, -1:])
        return cls._tensor_dataset(X.astype(np.float32), y.astype(np.int64))

    @classmethod
    def sensorless_drive_9_10_11_missing(cls, train=True):
        directory_dataset = '/nfs/staff-hdd/charpent/dirichlet-robustness/datasets/sensorless_drive/'
        values = pd.read_csv(
            directory_dataset + 'sensorless_drive_9_10_11_missing.csv',
            header=0,
            index_col=0,
        ).values
        n_data, input_dim = values.shape[0], values.shape[1] - 1
        if train:
            X, y = values[:int(.8 * n_data), :-1], np.squeeze(values[:int(.8 * n_data), -1:])
        else:
            X, y = values[int(.8 * n_data):, :-1], np.squeeze(values[int(.8 * n_data):, -1:])
        return cls._tensor_dataset(X.astype(np.float32), y.astype(np.int64))

    @classmethod
    def sensorless_drive_9_only(cls):
        directory_dataset = '/nfs/staff-hdd/charpent/dirichlet-robustness/datasets/sensorless_drive/'
        values = pd.read_csv(
            directory_dataset + 'sensorless_drive_9_only.csv', header=0, index_col=0
        ).values
        X, y = values[:, :-1], np.squeeze(values[:, -1:])
        return cls._tensor_dataset(X.astype(np.float32), y.astype(np.int64))

    @classmethod
    def sensorless_drive_10_11_only(cls):
        directory_dataset = '/nfs/staff-hdd/charpent/dirichlet-robustness/datasets/sensorless_drive/'
        values = pd.read_csv(
            directory_dataset + 'sensorless_drive_10_11_only.csv', header=0, index_col=0
        ).values
        X, y = values[:, :-1], np.squeeze(values[:, -1:])
        return cls._tensor_dataset(X.astype(np.float32), y.astype(np.int64))

    @classmethod
    def _load_tvd_dataset(cls, dataset_cls, *args, download=False, **kwargs):
        try:
            return dataset_cls(*args, download=download, **kwargs)
        except Exception:
            return dataset_cls(*args, download=True, **kwargs)

    @classmethod
    def LFWPeople(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'test'  # only the test split is used here
        transform = tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms)
        try:
            return tvd.LFWPeople(
                DATASET_DIR, download=download, split=split, transform=transform
            )
        except Exception:
            for path in [
                os.path.join(DATASET_DIR, 'lfw_home', 'lfw_funneled'),
                os.path.join(DATASET_DIR, 'lfw_funneled'),
                os.path.join(DATASET_DIR, 'lfw-py', 'lfw_funneled'),
                os.path.join(DATASET_DIR, 'lfw_home'),
                os.path.join(DATASET_DIR, 'lfw'),
            ]:
                if os.path.exists(path):
                    try:
                        return tvd.ImageFolder(path, transform=transform)
                    except Exception:
                        pass
            raise RuntimeError(f"Could not load LFWPeople dataset from {DATASET_DIR}")

    @classmethod
    def Places365(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'val'  # only the validation split is used here
        transform = tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms)
        try:
            return tvd.Places365(
                DATASET_DIR,
                download=download,
                split=split,
                small=True,
                transform=transform,
            )
        except Exception:
            for path in [
                os.path.join(DATASET_DIR, 'val_256'),
                os.path.join(DATASET_DIR, 'places365'),
                os.path.join(DATASET_DIR, 'Places365'),
            ]:
                if os.path.exists(path):
                    try:
                        return tvd.ImageFolder(path, transform=transform)
                    except Exception:
                        pass
            raise RuntimeError(f"Could not load Places365 dataset from {DATASET_DIR}")

    @classmethod
    def Flowers102(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'test'  # only the test split is used here
        return cls._load_tvd_dataset(
            tvd.Flowers102,
            DATASET_DIR,
            download=download,
            split=split,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def Food101(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'test'  # only the test split is used here
        transform = tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms)
        try:
            return tvd.Food101(
                DATASET_DIR, download=download, split=split, transform=transform
            )
        except Exception:
            for path in [
                os.path.join(DATASET_DIR, 'food-101', 'images'),
                os.path.join(DATASET_DIR, 'food-101'),
                os.path.join(DATASET_DIR, 'food101', 'images'),
                os.path.join(DATASET_DIR, 'food101'),
                os.path.join(DATASET_DIR, 'Food101', 'images'),
                os.path.join(DATASET_DIR, 'Food101'),
            ]:
                if os.path.exists(path):
                    try:
                        return tvd.ImageFolder(path, transform=transform)
                    except Exception:
                        pass
            raise RuntimeError(f"Could not load Food101 dataset from {DATASET_DIR}")

    @classmethod
    def _ensure_tinyimagenet(cls):
        import urllib.request
        import zipfile

        tin_root = os.path.join(DATASET_DIR, 'tiny-imagenet-200')
        val_dir = os.path.join(tin_root, 'val')
        zip_path = os.path.join(DATASET_DIR, 'tiny-imagenet-200.zip')

        if os.path.isdir(val_dir) and any(
            os.path.isdir(os.path.join(val_dir, directory))
            for directory in os.listdir(val_dir)
            if not directory.startswith('.')
        ):
            return val_dir

        if not os.path.exists(zip_path):
            url = 'http://cs231n.stanford.edu/tiny-imagenet-200.zip'
            print(f"[TinyImageNet] Downloading (~235 MB) to {zip_path} ...")
            os.makedirs(DATASET_DIR, exist_ok=True)

            def _reporthook(block_num, block_size, total_size):
                pct = min(block_num * block_size / total_size * 100, 100) if total_size > 0 else 0
                print(f"\r[TinyImageNet] {pct:.1f}%", end='', flush=True)

            urllib.request.urlretrieve(url, zip_path, reporthook=_reporthook)
            print()

        if not os.path.isdir(tin_root):
            print(f"[TinyImageNet] Extracting to {tin_root} ...")
            with zipfile.ZipFile(zip_path, 'r') as archive:
                archive.extractall(DATASET_DIR)
            print("[TinyImageNet] Extraction done.")

        annotations = os.path.join(tin_root, 'val', 'val_annotations.txt')
        images_flat = os.path.join(tin_root, 'val', 'images')
        if os.path.exists(annotations) and os.path.isdir(images_flat):
            print("[TinyImageNet] Reorganising val/ structure ...")
            with open(annotations, encoding='utf-8') as annotation_file:
                for line in annotation_file:
                    parts = line.strip().split('\t')
                    filename, class_name = parts[0], parts[1]
                    class_dir = os.path.join(tin_root, 'val', class_name)
                    os.makedirs(class_dir, exist_ok=True)
                    src = os.path.join(images_flat, filename)
                    dst = os.path.join(class_dir, filename)
                    if os.path.exists(src) and not os.path.exists(dst):
                        os.rename(src, dst)
            try:
                os.rmdir(images_flat)
            except OSError:
                pass
            print("[TinyImageNet] val/ reorganised.")

        return val_dir

    @classmethod
    def TinyImageNet(cls, train=True, download=True, image_transforms=[], tensor_transforms=[]):
        transform = tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms)
        search_paths = [
            os.path.join(DATASET_DIR, 'tiny-imagenet-200', 'val'),
            os.path.join(DATASET_DIR, 'tiny-imagenet-200'),
            os.path.join(DATASET_DIR, 'TinyImageNet'),
            os.path.join(DATASET_DIR, 'tiny_imagenet'),
        ]
        home = os.path.expanduser('~')
        for candidate in [
            'EDL/moev4', 'EDL/moe', 'EDL/exp1', 'EDL/moe_us', 'EDL/moe_usv1'
        ]:
            search_paths.append(
                os.path.join(home, candidate, 'data', 'tiny-imagenet-200', 'val')
            )

        for path in search_paths:
            if os.path.isdir(path):
                try:
                    dataset = tvd.ImageFolder(path, transform=transform)
                    if len(dataset) > 0:
                        return dataset
                except Exception:
                    pass

        val_dir = cls._ensure_tinyimagenet()
        return tvd.ImageFolder(val_dir, transform=transform)

    @classmethod
    def mnist(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        return cls._load_tvd_dataset(
            tvd.MNIST,
            DATASET_DIR,
            download=download,
            train=train,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def dirty_mnist(cls, train=True):
        try:
            from ddu_dirty_mnist import DirtyMNIST
        except ModuleNotFoundError as error:
            if error.name != 'ddu_dirty_mnist':
                raise
            raise ImportError(
                "DMNIST requires the ddu_dirty_mnist package used by F-EDL. "
                "Install that package before running the DMNIST experiment."
            ) from error
        return DirtyMNIST(root=DATASET_DIR, train=train, download=True)

    @classmethod
    def kmnist(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        return cls._load_tvd_dataset(
            tvd.KMNIST,
            DATASET_DIR,
            download=download,
            train=train,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def emnist(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        return cls._load_tvd_dataset(
            tvd.EMNIST,
            DATASET_DIR,
            download=download,
            train=train,
            split='letters',
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def fashion_mnist(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        return cls._load_tvd_dataset(
            tvd.FashionMNIST,
            DATASET_DIR,
            download=download,
            train=train,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def cifar10(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        return cls._load_tvd_dataset(
            tvd.CIFAR10,
            DATASET_DIR,
            download=download,
            train=train,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def cifar100(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        return cls._load_tvd_dataset(
            tvd.CIFAR100,
            DATASET_DIR,
            download=download,
            train=train,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def svhn(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'train' if train else 'test'
        return cls._load_tvd_dataset(
            tvd.SVHN,
            DATASET_DIR,
            download=download,
            split=split,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def lsun(cls, train=True, image_transforms=[], tensor_transforms=[]):
        split = 'test'  # only the test set is downloaded
        return tvd.LSUN(
            DATASET_DIR,
            classes=split,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def fake(cls, train=True, image_transforms=[], tensor_transforms=[]):
        return tvd.FakeData(
            size=10000,
            image_size=(3, 32, 32),
            num_classes=10,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def random_noise_image_dataset(
        cls,
        num_classes,
        num_images_per_class,
        mean=0,
        sigma=1,
        dims=(1, 28, 28),
        bounds=None,
    ):
        if bounds is None:
            bounds = torch.tensor([0.0, 1.0], dtype=torch.float32)
        clip_lower, clip_upper = bounds
        import random

        random_ixs = list(range(num_classes * num_images_per_class))
        random.shuffle(random_ixs)
        generate_dims = (num_classes * num_images_per_class,) + dims
        X = torch.randn(generate_dims) * sigma + mean
        X = X.clamp(clip_lower, clip_upper)
        y = torch.repeat_interleave(
            torch.arange(0, num_classes), num_images_per_class
        )
        return td.TensorDataset(X[random_ixs], y[random_ixs])

    @classmethod
    def dtd(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'train' if train else 'test'
        return cls._load_tvd_dataset(
            tvd.DTD,
            DATASET_DIR,
            download=download,
            split=split,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def GTSRB(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'train' if train else 'test'
        return cls._load_tvd_dataset(
            tvd.GTSRB,
            DATASET_DIR,
            download=download,
            split=split,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def OxfordIIITPet(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'trainval' if train else 'test'
        return cls._load_tvd_dataset(
            tvd.OxfordIIITPet,
            DATASET_DIR,
            download=download,
            split=split,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )

    @classmethod
    def FGVCAircraft(cls, train=True, download=False, image_transforms=[], tensor_transforms=[]):
        split = 'train' if train else 'test'
        return cls._load_tvd_dataset(
            tvd.FGVCAircraft,
            DATASET_DIR,
            download=download,
            split=split,
            transform=tvt.Compose(image_transforms + [tvt.ToTensor()] + tensor_transforms),
        )
