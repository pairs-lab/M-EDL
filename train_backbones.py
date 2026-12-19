"""
train_backbones.py — Training script for baseline and improved M-EDL variants.

Trains and saves MEDL-pipeline backbone checkpoints for the supported dataset
variants, including CIFAR-10 baseline, CIFAR-10-LT, and CIFAR-100 no-SP.

Lambda sweeps (to find the best single lambda for each variant):
  MNIST:    [0.05, 0.10, 0.15, 0.20]
  CIFAR-10: [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
  CIFAR-100: [0.01..0.20 step 0.01] + [0.3..1.0 step 0.1]

All runs use the MEDL data pipeline. Re-EDL is the default loss; MNIST uses Adam at 1e-3 with a 0.1 decay every 15 epochs. Five seeds are used by default.

Checkpoints are saved per lambda under saved_models_medl/.

Usage:
  # Single lambda (best known):
    python train_backbones.py --variant cifar10_baseline --medl

  # Full lambda sweep:
    python train_backbones.py --variant cifar10_baseline --sweep --medl

  # Custom seeds or lambda override:
    python train_backbones.py --variant mnist_fedl --seeds 1000 1001 --lamb2 0.1 --medl

  # Evaluate saved CIFAR-10 backbone checkpoints without retraining:
    python train_backbones.py --variant cifar10_baseline \\
      --checkpoint /path/to/checkpoint_directory --eval-only --eval-cifar10c
    # A checkpoint directory defaults to seeds 1000 through 1004; use --seeds
    # to select a subset.
"""

import os
import random
import argparse
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import pandas as pd
from pprint import pprint
from collections import OrderedDict

import torch
from sklearn import metrics as sk_metrics
from tqdm import tqdm

from dataset import CIFAR10C_CORRUPTIONS, get_dataset
from models.NewBackboneNet import NewBackboneNet
from models.ModifiedEvidentialN import ModifiedEvidentialNet
from train import train as train_baseline_model
from utils.io_utils import DataWriter
from utils.metrics import accuracy, our_confidence, our_anomaly_detection, name2abbrv
from main import is_ood_result_done
from utils import plot_utils


# ── Lambda sweep ranges ───────────────────────────────────────────────────────

def _frange(start, stop, step):
    """Float range helper (inclusive stop, rounded to avoid float drift)."""
    vals = []
    v = start
    while v <= stop + 1e-9:
        vals.append(round(v, 4))
        v = round(v + step, 4)
    return vals


LAMBDA_SWEEPS = {
    'mnist_fedl': _frange(0.05, 0.20, 0.05),
    'mnist_baseline': [0.05, 0.10, 0.15, 0.20],
    'dmnist_baseline': [0.05, 0.10, 0.15, 0.20],
    'dmnist_fedl': _frange(0.05, 0.20, 0.05),
    'cifar10_baseline': [0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
    'cifar10_lt_0.1': _frange(0.4, 0.9, 0.1),
    'cifar10_lt_0.01': _frange(0.4, 0.9, 0.1),
    'dmnist_medl': _frange(0.05, 0.20, 0.05),
    'cifar100_nosp':   _frange(0.01, 0.20, 0.01)         # [0.01..0.20] fine
                  + _frange(0.3, 1.0, 0.1),         # + [0.3..1.0] coarse
}

DEFAULT_SEEDS = [1000, 1001, 1002, 1003, 1004]
LOSS_CHOICES = [
    'Re-EDL',
    'I-EDL',
    'I-Re-EDL',
    'I-Re-EDL+Fisher',
    'I-Re-EDL+KL',
    'I-Re-EDL+Fisher+KL',
    'I-MSE+Fisher',
    'I-MSE+KL',
    'Re-EDL+Fisher',
    'Re-EDL+Fisher+KL',
]


# ── Variant base configurations ───────────────────────────────────────────────

VARIANT_CONFIGS = {
    'mnist_baseline': {
        'model_type':       'menet',
        'dataset_name':     'MNIST',
        'ood_dataset_names': ['KMNIST', 'FMNIST'],
        'split':            [0.95, 0.05],
        'architecture':     'conv',
        'input_dims':       [28, 28, 1],
        'output_dim':       10,
        'hidden_dims':      [64, 64, 64],
        'kernel_dim':       5,
        'k_lipschitz':      None,
        'lr':               0.001,
        'max_epochs':       60,
        'patience':         10,
        'frequency':        2,
        'scheduler_step_size': 15,
        'scheduler_gamma':  0.1,
        'batch_size':       64,
        'lamb1':            1.0,
        'default_lamb2':    0.01,
        'loss':             'Re-EDL',
        'kl_c':             -1.0,
        'fisher_c':         0.05,
        'base_save_dir':    './saved_models/baseline/mnist/',
    },
    'cifar10_baseline': {
        'model_type':       'menet',
        'dataset_name':     'CIFAR10',
        'ood_dataset_names': ['SVHN', 'CIFAR100', 'GTSRB', 'Places365'],
        'split':            [0.95, 0.05],
        'architecture':     'vgg',
        'input_dims':       [32, 32, 3],
        'output_dim':       10,
        'hidden_dims':      [64, 64, 64],
        'kernel_dim':       5,
        'k_lipschitz':      None,
        'lr':               0.0001,
        'max_epochs':       200,
        'patience':         10,
        'frequency':        2,
        'batch_size':       64,
        'lamb1':            1.0,
        'default_lamb2':    0.7,
        'loss':             'Re-EDL',
        'kl_c':             -1.0,
        'fisher_c':         0.05,
        'base_save_dir':    './saved_models/baseline/cifar10/',
    },
    'mnist_fedl': {
        'dataset_name':     'MNIST',
        'ood_dataset_names': ['KMNIST', 'FMNIST'],
        'split':            [0.95, 0.05],      # F-EDL: 95/5
        'architecture':     'conv_sn',
        'input_dims':       [28, 28, 1],
        'output_dim':       10,
        'hidden_dims':      [64, 64],
        'kernel_dim':       5,
        'k_lipschitz':      1.0,
        'p_drop':           0.0,
        'lr':               5e-4,
        'max_epochs':       100,
        'scheduler_milestones': [100, 150],
        'scheduler_gamma':   0.1,
        'batch_size':       64,
        'lamb1':            1.0,
        'default_lamb2':    0.04,               # midpoint of sweep range
        'loss':             'Re-EDL',
        'kl_c':             -1.0,
        'fisher_c':         0.05,
        'base_save_dir':    './saved_models/baseline/mnist_fedl/',
    },
    'cifar100_nosp': {
        'dataset_name':     'CIFAR100',
        'ood_dataset_names': ['SVHN', 'TinyImageNet'],
        'split':            [0.95, 0.05],

        'architecture':     'resnet18_fedl',
        'input_dims':       [32, 32, 3],
        'output_dim':       100,
        'hidden_dims':      [64, 64, 64],
        'kernel_dim':       5,
        'k_lipschitz':      0.0,
        'p_drop':           0.0,               # F-EDL: dropout_rate=0 for ResNet
        'lr':               3e-4,              # F-EDL setting
        'max_epochs':       200,               # Extended for CIFAR-100
        'batch_size':       64,
        'lamb1':            1.0,
        'default_lamb2':    0.7,
        'loss':             'Re-EDL',
        'kl_c':             -1.0,
        'fisher_c':         0.05,
        'base_save_dir':    './saved_models/baseline/cifar100_nosp/',
    },
}

VARIANT_CONFIGS['dmnist_medl'] = {
    **VARIANT_CONFIGS['mnist_fedl'],
    'dataset_name': 'DMNIST',
    'base_save_dir': './saved_models_medl/baseline/dmnist_medl/',
}
VARIANT_CONFIGS['dmnist_baseline'] = {
    **VARIANT_CONFIGS['mnist_baseline'],
    'dataset_name': 'DMNIST',
    'base_save_dir': './saved_models/baseline/dmnist_baseline/',
}
VARIANT_CONFIGS['dmnist_fedl'] = {
    **VARIANT_CONFIGS['mnist_fedl'],
    'dataset_name': 'DMNIST',
    'base_save_dir': './saved_models/baseline/dmnist_fedl/',
}

for _imbalance_factor, _variant_name in (
    (0.1, 'cifar10_lt_0.1'),
    (0.01, 'cifar10_lt_0.01'),
):
    VARIANT_CONFIGS[_variant_name] = {
        **VARIANT_CONFIGS['cifar10_baseline'],
        'ood_dataset_names': ['SVHN', 'CIFAR100'],
        'imbalance_factor': _imbalance_factor,
        'base_save_dir': (
            f'./saved_models/baseline/cifar10_lt_p{_imbalance_factor:g}/'
        ),
    }

# ── Training utilities ────────────────────────────────────────────────────────

def set_seed(seed):
    """Set all RNG seeds for reproducibility."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loss_setting_directory(loss_name, cfg):
    loss_tag = str(loss_name).replace('+', '_plus_').replace('/', '_').replace(' ', '_')
    return (
        f"{loss_tag}_lr{cfg['lr']:g}"
        f"_fisher{cfg['fisher_c']:g}_kl{cfg['kl_c']:g}"
    )



def get_evidence_stats(
    dataset_name,
    model,
    model_name,
    sample_type,
    loader=None,
    evidence_values=None,
):
    """Print total-evidence statistics for one split and return its values."""
    device = next(model.parameters()).device
    model.eval()

    if not hasattr(model, 'lamb2') or not hasattr(model, 'output_dim'):
        raise AttributeError(
            f"Model '{model_name}' does not expose lamb2/output_dim."
        )

    lamb2 = model.lamb2
    K = model.output_dim

    if evidence_values is None:
        if loader is None:
            raise ValueError("A loader or evidence_values must be provided.")
        all_E = []
        with torch.no_grad():
            for X, _ in tqdm(loader, desc=f"{dataset_name} {sample_type}"):
                X = X.to(device)
                alpha = model(X, return_output='alpha', compute_loss=False)
                evidence = alpha - lamb2
                all_E.append(evidence.sum(dim=-1).detach().cpu().numpy())
        if not all_E:
            raise RuntimeError(
                f"No {sample_type} samples produced for {dataset_name}."
            )
        all_E = np.concatenate(all_E)
    else:
        all_E = evidence_values.sum(dim=-1).detach().cpu().numpy()
    all_E = all_E[np.isfinite(all_E)]
    if all_E.size == 0:
        raise RuntimeError(
            f"No finite E values produced for {dataset_name}/{sample_type}/{model_name}."
        )

    counts, bin_edges = np.histogram(all_E, bins=100)
    mode_bin_idx = int(np.argmax(counts))
    mode_E = float(
        (bin_edges[mode_bin_idx] + bin_edges[mode_bin_idx + 1]) / 2.0
    )

    print(f"\n{'=' * 60}")
    print(f"  {dataset_name} {sample_type} Evidence Statistics — {model_name}")
    print(f"{'=' * 60}")
    print(f"  lamb2 (trained with):  {float(lamb2):.6g}")
    print(f"  K (num classes):       {K}")
    print(f"  N samples:             {len(all_E)}")
    print("  ---")
    print(f"  Mean E:                {all_E.mean():.2f}")
    print(f"  Median E:              {np.median(all_E):.2f}")
    print(f"  Mode E (approx):       {mode_E:.2f}")
    print(f"  Std E:                 {all_E.std():.2f}")
    print(f"  Min E:                 {all_E.min():.2f}")
    print(f"  Max E:                 {all_E.max():.2f}")
    print(f"  P10 E:                 {np.percentile(all_E, 10):.2f}")
    print(f"  P90 E:                 {np.percentile(all_E, 90):.2f}")
    print("  ---")
    print(f"  E/K (mean):            {all_E.mean() / K:.6g}")
    print(f"  E/K (mode):            {mode_E / K:.6g}")
    print(f"  0.1*E_mode/K:          {0.1 * mode_E / K:.6g}")
    print(f"  0.9*E_mode/K:          {0.9 * mode_E / K:.6g}")
    print("  ---")

    lam_low = 0.1 * mode_E / K
    lam_high = 0.9 * mode_E / K
    prior_mean = K * float(lamb2) / (all_E.mean() + K * float(lamb2))
    prior_low = K * lam_low / (all_E.mean() + K * lam_low)
    prior_high = K * lam_high / (all_E.mean() + K * lam_high)

    print(f"  Prior fraction at lamb2={float(lamb2):.6g}:")
    print(f"    K*lamb2 / (E_mean + K*lamb2) = {prior_mean * 100:.1f}%")
    print(f"  Prior fraction if lamb2 = 0.1*E_mode/K = {lam_low:.6g}:")
    print(f"    K*lam / (E_mean + K*lam) = {prior_low * 100:.1f}%")
    print(f"  Prior fraction if lamb2 = 0.9*E_mode/K = {lam_high:.6g}:")
    print(f"    K*lam / (E_mean + K*lam) = {prior_high * 100:.1f}%")
    print(f"{'=' * 60}")

    statistics = {
        'dataset': dataset_name,
        'sample_type': sample_type,
        'n_samples': int(all_E.size),
        'mean_E': float(all_E.mean()),
        'median_E': float(np.median(all_E)),
        'mode_E': mode_E,
        'std_E': float(all_E.std()),
        'min_E': float(all_E.min()),
        'max_E': float(all_E.max()),
        'p10_E': float(np.percentile(all_E, 10)),
        'p90_E': float(np.percentile(all_E, 90)),
        'mean_E_per_class': float(all_E.mean() / K),
        'mode_E_per_class': float(mode_E / K),
        'prior_fraction_at_lamb2': float(prior_mean),
        'lamb2_low': float(lam_low),
        'lamb2_high': float(lam_high),
        'prior_fraction_at_lamb2_low': float(prior_low),
        'prior_fraction_at_lamb2_high': float(prior_high),
    }
    return all_E, statistics


def save_evidence_histogram(distributions, output_path):
    """Save an overlaid density histogram for the collected evidence splits."""
    values = [sample_values for sample_values in distributions.values() if sample_values.size]
    if not values:
        raise RuntimeError("No evidence values available for the histogram.")

    bins = np.histogram_bin_edges(np.concatenate(values), bins=100)
    fig, ax = plt.subplots(figsize=(10, 6))
    for label, sample_values in distributions.items():
        ax.hist(
            sample_values,
            bins=bins,
            density=True,
            histtype='step',
            linewidth=1.6,
            label=label,
        )
    ax.set_xlabel('Total evidence (E)')
    ax.set_ylabel('Density')
    ax.set_title('Evidence distributions by data split')
    ax.grid(True, linestyle='--', alpha=0.35)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"Saved evidence histogram to {output_path}")


def _json_safe(value):
    """Convert numpy/PyTorch values and non-finite floats to JSON-safe values."""
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if torch.is_tensor(value):
        return _json_safe(value.detach().cpu().tolist())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def compute_val_metrics(model, val_loader, device, epoch):
    """Compute validation loss and accuracy in a single pass."""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for X, Y in val_loader:
            X, Y = X.to(device), Y.to(device)
            preds = model(X, Y, return_output='hard', compute_loss=True, epoch=epoch)
            total_loss += model.grad_loss.item() * X.size(0)
            correct += (preds == Y).sum().item()
            total += X.size(0)
    model.train()
    return correct / total, total_loss / total


def compute_alpha_and_evidence(model, loader, device, noise_epsilon=None):
    """Collect aligned labels, alpha, and direct evidence for evaluation."""
    labels_all = []
    alpha_all = []
    evidence_all = []

    with torch.no_grad():
        for X, Y in loader:
            X = X.to(device)
            if noise_epsilon is not None:
                X = X + noise_epsilon.to(device) * torch.randn_like(X)
            evidence = model(X, return_output='evidence', compute_loss=False)
            alpha = evidence + model.lamb2
            labels_all.append(Y.cpu())
            alpha_all.append(alpha.cpu())
            evidence_all.append(evidence.cpu())

    return (
        torch.cat(labels_all),
        torch.cat(alpha_all),
        torch.cat(evidence_all),
    )


def _save_seed_evaluation_rows(results_path, rows, seed):
    """Replace one seed's rows in an evaluation CSV while preserving other seeds."""
    existing = pd.read_csv(results_path) if os.path.isfile(results_path) else pd.DataFrame()
    preserved = existing[existing['seed'] != seed] if not existing.empty else existing
    updated = pd.concat([preserved, pd.DataFrame(rows)], ignore_index=True)
    temp_path = f'{results_path}.tmp'
    updated.to_csv(temp_path, index=False)
    os.replace(temp_path, results_path)


def resolve_checkpoint_path(checkpoint_path, requested_seed=None):
    """Resolve an exact checkpoint file or a directory containing best checkpoints."""
    checkpoint_path = os.path.abspath(os.path.expanduser(checkpoint_path))
    if os.path.isfile(checkpoint_path):
        return checkpoint_path
    if not os.path.isdir(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint path is neither a file nor a directory: {checkpoint_path}"
        )

    candidates = []
    for filename in sorted(os.listdir(checkpoint_path)):
        file_path = os.path.join(checkpoint_path, filename)
        if not os.path.isfile(file_path):
            continue
        checkpoint_name = filename
        for extension in ('.pt', '.pth', '.ckpt'):
            if checkpoint_name.endswith(extension):
                checkpoint_name = checkpoint_name[:-len(extension)]
                break
        if checkpoint_name.endswith(('_best', '-0.0_best')):
            candidates.append(file_path)

    if requested_seed is not None:
        seed_prefixes = (f'{requested_seed}_', f'{requested_seed}-')
        matching = [
            path for path in candidates
            if os.path.basename(path).startswith(seed_prefixes)
        ]
        if matching:
            candidates = matching
        elif len(candidates) > 1:
            matching = []
            for path in candidates:
                checkpoint_data = torch.load(path, map_location='cpu')
                metadata = checkpoint_data.get('model_config_dict', {})
                if isinstance(metadata, dict) and metadata.get('seed') == requested_seed:
                    matching.append(path)
            candidates = matching

    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        seed_description = (
            f' for seed {requested_seed}' if requested_seed is not None else ''
        )
        raise FileNotFoundError(
            f"No best checkpoint found{seed_description} in directory: {checkpoint_path}"
        )
    raise ValueError(
        f"Multiple best checkpoints found in {checkpoint_path}; pass --seeds to "
        f"select one: {', '.join(os.path.basename(path) for path in candidates)}"
    )


def _evaluate_cifar10c_backbone(
    model, id_alpha, cfg, seed, lamb1, lamb2, save_dir, variant,
):
    device = next(model.parameters()).device
    rows = []
    metric_list = [
        'max_prob', 'max_modified_prob', 'max_alpha', 'alpha0', 'vacuity',
        'standard_um', 'differential_entropy', 'mutual_information',
    ]
    for corruption in CIFAR10C_CORRUPTIONS:
        for severity in range(1, 6):
            dataset_name = f'CIFAR10C_{corruption}_S{severity}'
            _, _, loader, _, _ = get_dataset(
                dataset_name,
                batch_size=cfg['batch_size'],
                split=cfg['split'],
                seed=seed,
                id_dataset='CIFAR10',
                use_legacy_aug=False,
            )
            _, ood_alpha, _ = compute_alpha_and_evidence(model, loader, device=next(model.parameters()).device)
            row = {
                'seed': seed,
                'corruption': corruption,
                'severity': severity,
                'n_samples': len(loader.dataset),
            }
            for name in metric_list:
                metric_key = name2abbrv[name]
                aupr, auroc, _, _ = our_anomaly_detection(
                    alpha=id_alpha,
                    ood_alpha=ood_alpha,
                    uncertainty_type=name,
                    return_scores=True,
                    lamb1=lamb1,
                    lamb2=lamb2,
                )
                row[f'ood_{metric_key}_apr'] = float(aupr * 100)
                row[f'ood_{metric_key}_auroc'] = float(auroc * 100)
            rows.append(row)
            print(f"  [CIFAR-10-C] {corruption} severity={severity} evaluated.")

    results_path = os.path.join(
        save_dir, f'{variant}_lamb{lamb2}_CIFAR10-C.csv'
    )
    _save_seed_evaluation_rows(results_path, rows, seed)
    print(f"Saved backbone CIFAR-10-C results to {results_path}")


def _evaluate_cifar10_noise_backbone(
    model, id_alpha, test_loader, cfg, seed, lamb1, lamb2, save_dir, variant,
):
    rows = []
    metric_list = [
        'max_prob', 'max_modified_prob', 'max_alpha', 'alpha0', 'vacuity',
        'standard_um', 'differential_entropy', 'mutual_information',
    ]
    device = next(model.parameters()).device
    noise_labels = np.concatenate((
        np.zeros(id_alpha.shape[0]),
        np.ones(len(test_loader.dataset)),
    ))
    for noise_std in (round(step * 0.025, 3) for step in range(1, 9)):
        noise_epsilon = torch.tensor(
            [noise_std / channel_std for channel_std in (0.247, 0.243, 0.261)]
        ).view(1, 3, 1, 1)
        noisy_labels, noisy_alpha, _ = compute_alpha_and_evidence(
            model, test_loader, device, noise_epsilon=noise_epsilon,
        )
        row = {
            'seed': seed,
            'noise_std': noise_std,
            'n_samples': len(noisy_labels),
            'accuracy': float(
                accuracy(Y=noisy_labels, alpha=noisy_alpha) * 100
            ),
        }
        for name in metric_list:
            metric_key = name2abbrv[name]
            _, _, detection_scores, _ = our_anomaly_detection(
                alpha=id_alpha,
                ood_alpha=noisy_alpha,
                uncertainty_type=name,
                return_scores=True,
                lamb1=lamb1,
                lamb2=lamb2,
            )
            uncertainty_scores = -detection_scores
            row[f'noise_{metric_key}_apr'] = float(
                sk_metrics.average_precision_score(
                    noise_labels, uncertainty_scores,
                ) * 100
            )
            row[f'noise_{metric_key}_auroc'] = float(
                sk_metrics.roc_auc_score(
                    noise_labels, uncertainty_scores,
                ) * 100
            )
        rows.append(row)
        print(
            f"  [CIFAR-10 noise] std={noise_std:.3f} "
            f"accuracy={row['accuracy']:.2f}% evaluated."
        )

    results_path = os.path.join(
        save_dir, f'{variant}_lamb{lamb2}_CIFAR-10-noise.csv'
    )
    _save_seed_evaluation_rows(results_path, rows, seed)
    print(f"Saved backbone CIFAR-10 noise results to {results_path}")


def train_one_seed(
    cfg,
    seed,
    lamb2,
    device,
    variant,
    loss_name=None,
    check_evidence_stats=False,
    eval_cifar10c=False,
    eval_cifar10_noise=False,
    eval_only=False,
    checkpoint_path=None,
):
    """Train one model variant for a given seed and lamb2, then evaluate."""
    is_baseline = cfg.get('model_type') == 'menet'
    save_root = 'saved_models_medl'
    base_save_dir = cfg['base_save_dir'].replace('saved_models', save_root)
    loss_name = loss_name or cfg.get('loss', 'Re-EDL')
    report_loss_tag = str(loss_name).replace('+', '_plus_').replace('/', '_').replace(' ', '_')
    setting_dir = loss_setting_directory(loss_name, cfg)
    loss_save_dir = os.path.join(base_save_dir, setting_dir)
    save_dir = os.path.join(loss_save_dir, f'lamb{lamb2}')
    if checkpoint_path is not None:
        checkpoint_path = os.path.abspath(os.path.expanduser(checkpoint_path))
        save_dir = os.path.dirname(checkpoint_path)
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    model_path = os.path.join(save_dir, f'{seed}-0.0') if is_baseline else os.path.join(save_dir, f'{seed}_best')
    best_model_path = (
        checkpoint_path
        if checkpoint_path is not None
        else model_path + '_best' if is_baseline else model_path
    )
    last_path  = model_path + '_last'
    if eval_only and not os.path.isfile(best_model_path):
        raise FileNotFoundError(
            f"Cannot evaluate without a saved best checkpoint: {best_model_path}"
        )

    set_seed(seed)

    # ── Data ─────────────────────────────────────────────────────────────────
    train_loader, val_loader, _, N, output_dim = get_dataset(
        cfg['dataset_name'],
        batch_size=cfg['batch_size'],
        split=cfg['split'],
        seed=seed,
        use_legacy_aug=False,
        imbalance_factor=cfg.get('imbalance_factor', 0.0),
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    if is_baseline:
        model = ModifiedEvidentialNet(
            architecture=cfg['architecture'],
            input_dims=cfg['input_dims'],
            output_dim=cfg['output_dim'],
            hidden_dims=cfg['hidden_dims'],
            kernel_dim=cfg['kernel_dim'],
            k_lipschitz=cfg['k_lipschitz'],
            batch_size=cfg['batch_size'],
            lr=cfg['lr'],
            loss=loss_name,
            clf_type='softplus',
            fisher_c=cfg['fisher_c'],
            kl_c=cfg['kl_c'],
            lamb1=cfg['lamb1'],
            lamb2=lamb2,
            seed=seed,
        )
        if cfg.get('scheduler_step_size') is not None:
            model.scheduler = torch.optim.lr_scheduler.StepLR(
                model.optimizer,
                step_size=cfg['scheduler_step_size'],
                gamma=cfg.get('scheduler_gamma', 0.1),
            )
    else:
        model = NewBackboneNet(
            architecture=cfg['architecture'],
            input_dims=cfg['input_dims'],
            output_dim=cfg['output_dim'],
            hidden_dims=cfg['hidden_dims'],
            kernel_dim=cfg['kernel_dim'] or 5,
            k_lipschitz=cfg['k_lipschitz'] if cfg['k_lipschitz'] is not None else 1.0,
            p_drop=cfg['p_drop'],
            lr=cfg['lr'],
            loss=loss_name,
            kl_c=cfg['kl_c'],
            fisher_c=cfg['fisher_c'],
            lamb1=cfg['lamb1'],
            lamb2=lamb2,
            seed=seed,
        )
    model.to(device)
    model.train()

    # ── Scheduler ─────────────────────────────────────────────────────────────
    if cfg.get('scheduler_milestones'):
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            model.optimizer,
            milestones=cfg['scheduler_milestones'],
            gamma=cfg.get('scheduler_gamma', 0.1),
        )
    else:
        scheduler = None

    max_epochs   = cfg['max_epochs']
    best_val_acc = 0.0
    best_epoch   = 0
    skip_train   = False
    start_epoch  = 0

    if is_baseline:
        model_config = {
            'model_type': 'menet',
            'seed': seed,
            'dataset_name': cfg['dataset_name'],
            'split': cfg['split'],
            'architecture': cfg['architecture'],
            'input_dims': cfg['input_dims'],
            'output_dim': cfg['output_dim'],
            'hidden_dims': cfg['hidden_dims'],
            'kernel_dim': cfg['kernel_dim'],
            'k_lipschitz': cfg['k_lipschitz'],
            'max_epochs': max_epochs,
            'patience': cfg['patience'],
            'frequency': cfg['frequency'],
            'batch_size': cfg['batch_size'],
            'clf_type': 'softplus',
            'lr': cfg['lr'],
            'loss': loss_name,
            'fisher_c': cfg['fisher_c'],
            'kl_c': cfg['kl_c'],
            'lamb1': cfg['lamb1'],
            'lamb2': lamb2,
        }
        if cfg.get('scheduler_step_size') is not None:
            model_config['scheduler_step_size'] = cfg['scheduler_step_size']
            model_config['scheduler_gamma'] = cfg.get('scheduler_gamma', 0.1)
        if not eval_only and os.path.exists(last_path):
            checkpoint = torch.load(last_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            if checkpoint.get('optimizer_state_dict') is not None:
                model.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            start_epoch = checkpoint.get('epoch', 0) + 1
            best_val_acc = checkpoint.get('best_val_acc', 0.0)

        if not eval_only and start_epoch < max_epochs:
            train_baseline_model(
                model,
                train_loader,
                val_loader,
                max_epochs=max_epochs,
                frequency=cfg['frequency'],
                patience=cfg['patience'],
                model_path=model_path,
                full_config_dict=model_config,
                device=device,
                output_dim=cfg['output_dim'],
                start_epoch=start_epoch,
                best_val_acc=best_val_acc,
            )

        if os.path.isfile(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            best_val_acc = checkpoint.get('best_val_acc', best_val_acc)
            best_epoch = checkpoint.get('epoch', best_epoch)
        else:
            print(f"  [warn] No best checkpoint found at {best_model_path}.")
    else:
        # ── Resume / Skip logic ───────────────────────────────────────────────
        if eval_only:
            print(f"  [eval-only] Loading saved checkpoint {best_model_path}.")
            skip_train = True
        elif os.path.exists(last_path):
            print(f"  [resume] Found {last_path}. Resuming training...")
            ckpt = torch.load(last_path, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
            if ckpt.get('optimizer_state_dict') is not None:
                try:
                    model.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                except Exception:
                    pass
            if scheduler and ckpt.get('scheduler_state_dict') is not None:
                try:
                    scheduler.load_state_dict(ckpt['scheduler_state_dict'])
                except Exception:
                    pass
            start_epoch  = ckpt.get('epoch', 0) + 1
            best_val_acc = ckpt.get('best_val_acc', 0.0)
            best_epoch   = ckpt.get('best_epoch', 0)
            if start_epoch >= max_epochs:
                print(f"  [skip] Training already complete ({start_epoch}/{max_epochs} epochs). Going to eval.")
                skip_train = True
            else:
                print(f"  [resume] Continuing from epoch {start_epoch}/{max_epochs} "
                      f"(best so far: {best_val_acc*100:.2f}%)")
        elif os.path.exists(best_model_path):
            print(f"  [skip] {best_model_path} already exists. Skipping to eval.")
            skip_train = True

        # ── Training loop ─────────────────────────────────────────────────────
        if not skip_train:
            for epoch in range(start_epoch, max_epochs):
                model.train()
                for X, Y in train_loader:
                    X, Y = X.to(device), Y.to(device)
                    model(X, Y, compute_loss=True, epoch=float(epoch),
                          max_epochs=float(max_epochs))
                    model.step()

                if scheduler:
                    scheduler.step()

                if epoch % 2 == 0:
                    val_acc, val_loss = compute_val_metrics(model, val_loader, device, epoch)
                    print(f"  Epoch {epoch:3d}/{max_epochs} | "
                          f"val_acc={val_acc*100:.2f}% | val_loss={val_loss:.4f} | "
                          f"best={best_val_acc*100:.2f}%", flush=True)

                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        best_epoch   = epoch
                        torch.save({
                            'epoch':             epoch,
                            'best_val_acc':      val_acc,
                            'model_config_dict': {**cfg, 'loss': loss_name, 'lamb2': lamb2, 'seed': seed},
                            'model_state_dict':  model.state_dict(),
                            'loss':              val_loss,
                        }, best_model_path)
                        print(f"  → Best saved (epoch {epoch}, acc={val_acc*100:.2f}%)",
                              flush=True)

                torch.save({
                    'epoch':                epoch,
                    'best_val_acc':         best_val_acc,
                    'best_epoch':           best_epoch,
                    'model_state_dict':     model.state_dict(),
                    'optimizer_state_dict': model.optimizer.state_dict(),
                    'scheduler_state_dict': scheduler.state_dict() if scheduler else None,
                }, last_path)

            if os.path.exists(last_path):
                os.remove(last_path)
                print(f"  [done] Removed {last_path} (training complete).")

        if os.path.exists(best_model_path):
            ckpt = torch.load(best_model_path, map_location=device)
            model.load_state_dict(ckpt['model_state_dict'])
            best_epoch = ckpt.get('epoch', best_epoch)
            if 'best_val_acc' in ckpt:
                best_val_acc = ckpt['best_val_acc']
            else:
                best_val_acc, _ = compute_val_metrics(
                    model, val_loader, device, best_epoch,
                )
        else:
            print(f"  [warn] No best checkpoint found at {best_model_path}. Using current weights.")

    evidence_distributions = {}
    evidence_analysis = {}
    if check_evidence_stats:
        evidence_distributions['ID train'], evidence_analysis['ID train'] = get_evidence_stats(
            dataset_name=cfg['dataset_name'],
            model=model,
            model_name=f'{seed}_best',
            sample_type='training',
            loader=train_loader,
        )

    print(f"  Done seed={seed} lamb2={lamb2} | "
          f"best_acc={best_val_acc*100:.2f}% @ epoch {best_epoch}")



    # ── Evaluation ───────────────────────────────────────────────────────────
    print(f"\n  [EVAL] Starting evaluation for {variant} seed={seed} lamb2={lamb2}")
    model.eval()

    _, _, test_loader, _, _ = get_dataset(
        cfg['dataset_name'],
        batch_size=cfg['batch_size'],
        split=cfg['split'],
        seed=seed,
        use_legacy_aug=False,
        imbalance_factor=cfg.get('imbalance_factor', 0.0),
    )

    metric_list = [
        'max_prob', 'max_modified_prob', 'max_alpha', 'alpha0', 'vacuity',
        'standard_um', 'differential_entropy', 'mutual_information',
    ]
    csv_file = os.path.join(save_dir, f"{variant}_lamb{lamb2}.csv")
    id_results = {}
    ood_results = {}

    with torch.no_grad():
        id_Y_all, id_alpha_pred_all, id_evidence_all = compute_alpha_and_evidence(
            model, test_loader, device)
        if check_evidence_stats:
            id_components = getattr(test_loader.dataset, 'datasets', None)
            if cfg['dataset_name'] == 'DMNIST' and id_components and len(id_components) == 2:
                for component_name, component in zip(('MNIST', 'AMNIST'), id_components):
                    component_loader = torch.utils.data.DataLoader(
                        component, batch_size=cfg['batch_size'], shuffle=False, num_workers=0
                    )
                    _, _, component_evidence = compute_alpha_and_evidence(
                        model, component_loader, device
                    )
                    key = f'ID test {component_name}'
                    evidence_distributions[key], evidence_analysis[key] = get_evidence_stats(
                        dataset_name=component_name,
                        model=model,
                        model_name=f'{seed}_best',
                        sample_type='ID test',
                        evidence_values=component_evidence,
                    )
            else:
                evidence_distributions['ID test'], evidence_analysis['ID test'] = get_evidence_stats(
                    dataset_name=cfg['dataset_name'],
                    model=model,
                    model_name=f'{seed}_best',
                    sample_type='ID test',
                    evidence_values=id_evidence_all,
                )

        base_metrics = {}
        base_metrics['id_accuracy'] = accuracy(Y=id_Y_all, alpha=id_alpha_pred_all).tolist()

        for name in metric_list:
            abb_name = name2abbrv[name]
            aupr, auroc, score = our_confidence(Y=id_Y_all, alpha=id_alpha_pred_all, uncertainty_type=name,
                                                save_path=None, return_scores=True,
                                                lamb1=cfg['lamb1'], lamb2=lamb2)
            base_metrics[f'id_{abb_name}_apr'], base_metrics[f'id_{abb_name}_auroc'] = aupr * 100, auroc * 100

        id_u1_mag = 1.0 / id_evidence_all.sum(dim=-1).clamp_min(1e-12)
        id_corrects = (id_Y_all.squeeze() == id_alpha_pred_all.argmax(dim=-1)).cpu().numpy()
        id_u1_scores = -id_u1_mag.cpu().numpy()
        base_metrics['id_u1_mag_apr'] = sk_metrics.average_precision_score(id_corrects, id_u1_scores) * 100
        fpr, tpr, _ = sk_metrics.roc_curve(id_corrects, id_u1_scores)
        base_metrics['id_u1_mag_auroc'] = sk_metrics.auc(fpr, tpr) * 100
        id_results = base_metrics.copy()

        for ood_dataset_name in cfg['ood_dataset_names']:
            saved_rows = pd.DataFrame()
            skip_saved_metrics = False
            if os.path.exists(csv_file):
                saved_df = pd.read_csv(csv_file)
                saved_rows = saved_df[
                    (saved_df['seed'] == seed)
                    & (saved_df['ood_dataset_name'] == ood_dataset_name)
                ]
            if not saved_rows.empty:
                saved_row = saved_rows.iloc[-1]
                has_complete_metrics = all(
                    f'{prefix}_{name2abbrv[name]}_{suffix}' in saved_rows.columns
                    and pd.notna(
                        saved_row.get(f'{prefix}_{name2abbrv[name]}_{suffix}')
                    )
                    for prefix in ('id', 'ood')
                    for name in metric_list
                    for suffix in ('apr', 'auroc')
                ) and all(
                    key in saved_rows.columns and pd.notna(saved_row.get(key))
                    for key in ('id_u1_mag_apr', 'ood_u1_mag_apr')
                )
                if has_complete_metrics:
                    saved_metrics = {
                        key: saved_row[key]
                        for key in saved_row.index
                        if (
                            key == 'id_accuracy'
                            or key.startswith('id_')
                            or (key.startswith('ood_') and key != 'ood_dataset_name')
                        )
                        and pd.notna(saved_row[key])
                    }
                    print(f"  [EVAL] {ood_dataset_name} metrics (saved result):")
                    pprint(saved_metrics)
                    ood_results[ood_dataset_name] = {
                        key: value for key, value in saved_metrics.items()
                        if key.startswith('ood_')
                    }
                    if not check_evidence_stats:
                        continue
                    skip_saved_metrics = True
                else:
                    print(
                        f"  [RE-EVAL] Existing {seed}/{ood_dataset_name} row lacks required metrics; "
                        "recomputing and updating it."
                    )
            elif is_ood_result_done(csv_file, seed, ood_dataset_name):
                print(f"  [SKIP] OOD eval for seed={seed}, ood={ood_dataset_name} already in {csv_file}")
                if not check_evidence_stats:
                    continue
                skip_saved_metrics = True

            _, _, ood_test_loader, _, _ = get_dataset(
                ood_dataset_name,
                batch_size=cfg['batch_size'],
                split=cfg['split'],
                seed=seed,
                id_dataset=cfg['dataset_name'],
                use_legacy_aug=False,
            )

            ood_Y_all, ood_alpha_pred_all, ood_evidence_all = compute_alpha_and_evidence(
                model, ood_test_loader, device)
            if check_evidence_stats:
                evidence_distributions[f'OOD {ood_dataset_name}'], evidence_analysis[f'OOD {ood_dataset_name}'] = get_evidence_stats(
                    dataset_name=ood_dataset_name,
                    model=model,
                    model_name=f'{seed}_best',
                    sample_type='OOD test',
                    evidence_values=ood_evidence_all,
                )
            if skip_saved_metrics:
                continue

            metrics = base_metrics.copy()
            for name in metric_list:
                abb_name = name2abbrv[name]
                aupr, auroc, scores, ood_score = our_anomaly_detection(
                    alpha=id_alpha_pred_all, ood_alpha=ood_alpha_pred_all,
                    uncertainty_type=name, save_path=None, return_scores=True,
                    lamb1=cfg['lamb1'], lamb2=lamb2)
                metrics[f'ood_{abb_name}_apr'], metrics[f'ood_{abb_name}_auroc'] = aupr * 100, auroc * 100

            ood_u1_mag = 1.0 / ood_evidence_all.sum(dim=-1).clamp_min(1e-12)
            ood_u1_scores = -ood_u1_mag.cpu().numpy()
            combined_u1_scores = np.concatenate([id_u1_scores, ood_u1_scores])
            id_positive = np.concatenate([
                np.ones(len(id_u1_scores)),
                np.zeros(len(ood_u1_scores)),
            ])
            metrics['ood_u1_mag_apr'] = sk_metrics.average_precision_score(
                id_positive, combined_u1_scores,
            ) * 100
            fpr, tpr, _ = sk_metrics.roc_curve(id_positive, combined_u1_scores)
            metrics['ood_u1_mag_auroc'] = sk_metrics.auc(fpr, tpr) * 100
            ood_results[ood_dataset_name] = {
                key: value for key, value in metrics.items()
                if key.startswith('ood_')
            }

            print(f"  [EVAL] {ood_dataset_name} metrics:")
            pprint(metrics)

            row_dict = OrderedDict()
            for k, v in cfg.items():
                row_dict[k] = str(v) if isinstance(v, list) else v
            row_dict['seed'] = seed
            row_dict['loss'] = loss_name
            row_dict['lamb2'] = lamb2
            row_dict['ood_dataset_name'] = ood_dataset_name
            row_dict.update(metrics)

            if not saved_rows.empty:
                updated_df = pd.read_csv(csv_file)
                row_mask = (
                    (updated_df['seed'] == seed)
                    & (updated_df['ood_dataset_name'] == ood_dataset_name)
                )
                row_index = updated_df.index[row_mask][-1]
                for key, value in row_dict.items():
                    if key not in updated_df.columns:
                        updated_df[key] = pd.NA
                    updated_df.at[row_index, key] = value
                updated_df.to_csv(csv_file, index=False)
            else:
                data_writer = DataWriter(dump_period=1)
                data_writer.add(row_dict, csv_file)

        if eval_cifar10c:
            _evaluate_cifar10c_backbone(
                model, id_alpha_pred_all, cfg, seed, cfg['lamb1'], lamb2, save_dir, variant,
            )
        if eval_cifar10_noise:
            _evaluate_cifar10_noise_backbone(
                model,
                id_alpha_pred_all,
                test_loader,
                cfg,
                seed,
                cfg['lamb1'],
                lamb2,
                save_dir,
                variant,
            )

        if check_evidence_stats:
            histogram_path = os.path.join(
                save_dir,
                f'evidence_hist_{variant}_seed{seed}_lamb{lamb2}.png',
            )
            save_evidence_histogram(evidence_distributions, histogram_path)
        else:
            histogram_path = None

        report = {
            'experiment': {
                'variant': variant,
                'dataset': cfg['dataset_name'],
                'loss': loss_name,
                'lambda2': lamb2,
                'seed': seed,
                'data_pipeline': 'change_e',
                'config': cfg,
            },
            'training': {
                'best_validation_accuracy': best_val_acc,
                'best_epoch': best_epoch,
                'checkpoint': best_model_path,
            },
            'results': {
                'id': id_results,
                'ood': ood_results,
            },
            'evidence_analysis': evidence_analysis,
            'artifacts': {
                'metrics_csv': csv_file,
                'evidence_histogram': histogram_path,
            },
        }
        report_path = os.path.join(
            save_dir,
            f'experiment_{variant}_loss-{report_loss_tag}_lamb{lamb2}_seed{seed}.json',
        )
        with open(report_path, 'w', encoding='utf-8') as report_file:
            json.dump(_json_safe(report), report_file, indent=2, allow_nan=False)
        print(f"Saved experiment report to {report_path}")

    print(f"  Done seed={seed} lamb2={lamb2} | "
          f"best_acc={best_val_acc*100:.2f}% @ epoch {best_epoch}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Train baseline and improved M-EDL variants with lambda sweeps.'
    )
    parser.add_argument(
        '--variant', type=str, required=True,
        choices=list(VARIANT_CONFIGS),
        help='Baseline or backbone variant to train.'
    )
    parser.add_argument(
        '--seeds', type=int, nargs='+', default=None,
        help=f'Seeds to train (default: {DEFAULT_SEEDS}).'
    )
    parser.add_argument(
        '--sweep', action='store_true',
        help='Run full lambda sweep instead of single lambda.'
    )
    parser.add_argument(
        '--lamb2', type=float, default=None,
        help='Single lambda2 override (ignored if --sweep is set).'
    )
    parser.add_argument(
        '--medl',
        action='store_true',
        default=True,
        help='Use the MEDL pipeline (default; no other pipeline is supported).'
    )
    parser.add_argument(
        '--loss', type=str, default=None,
        choices=LOSS_CHOICES,
        help='Backbone loss. Defaults to the variant configuration.',
    )
    parser.add_argument('--lr', type=float, default=None, help='Override learning rate.')
    parser.add_argument('--fisher-c', type=float, default=None, help='Override Fisher loss coefficient.')
    parser.add_argument('--kl-c', type=float, default=None, help='Override KL loss coefficient.')
    parser.add_argument(
        '--eval-cifar10c',
        action='store_true',
        help='Evaluate the CIFAR-10-C corruptions for each selected CIFAR-10 seed.',
    )
    parser.add_argument(
        '--eval-cifar10-noise',
        action='store_true',
        help='Evaluate Gaussian-noise robustness for each selected CIFAR-10 seed.',
    )
    parser.add_argument(
        '--eval-only',
        action='store_true',
        help='Load saved best checkpoints and evaluate without training.',
    )
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help=(
            'Checkpoint file or directory containing best checkpoints. Requires --eval-only and a '
            'CIFAR-10 corruption/noise evaluation option. Seed and lambda2 '
            'are read from checkpoint metadata when available. A directory '
            'defaults to seeds 1000-1004; use --seeds to select a subset. '
            'For metadata-free files, provide one --seeds value and --lamb2. '
            'Outputs are saved beside the checkpoints.'
        ),
    )
    parser.add_argument(
        '--check-evidence-stats',
        nargs='?',
        const=True,
        default=True,
        type=lambda x: str(x).strip().lower() not in {'false', '0', 'no', 'off'},
        help=(
            "Print train, ID-test, and OOD-test evidence statistics and save a histogram by default. "
            "Pass '--check-evidence-stats False' to disable it."
        ),
    )
    args = parser.parse_args()

    cfg = VARIANT_CONFIGS[args.variant].copy()
    is_baseline = cfg.get('model_type') == 'menet'
    save_root = 'saved_models_medl'
    if (args.eval_cifar10c or args.eval_cifar10_noise) and cfg['dataset_name'] != 'CIFAR10':
        parser.error('--eval-cifar10c and --eval-cifar10-noise require a CIFAR-10 variant.')

    if args.lr is not None:
        cfg['lr'] = args.lr
    if args.fisher_c is not None:
        cfg['fisher_c'] = args.fisher_c
    if args.kl_c is not None:
        cfg['kl_c'] = args.kl_c
    selected_loss = args.loss if args.loss is not None else cfg.get('loss', 'Re-EDL')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    checkpoint_metadata = {}
    resolved_checkpoint_path = None
    checkpoint_paths = {}
    if args.checkpoint is not None:
        if not args.eval_only:
            parser.error('--checkpoint requires --eval-only.')
        if not (args.eval_cifar10c or args.eval_cifar10_noise):
            parser.error('--checkpoint requires --eval-cifar10c and/or --eval-cifar10-noise.')
        checkpoint_input = os.path.abspath(os.path.expanduser(args.checkpoint))
        checkpoint_directory = os.path.isdir(checkpoint_input)
        try:
            if checkpoint_directory:
                selected_seeds = args.seeds if args.seeds is not None else DEFAULT_SEEDS
                checkpoint_paths = {
                    seed: resolve_checkpoint_path(checkpoint_input, requested_seed=seed)
                    for seed in selected_seeds
                }
                checkpoint_path = checkpoint_paths[selected_seeds[0]]
            else:
                checkpoint_path = resolve_checkpoint_path(
                    checkpoint_input,
                    requested_seed=args.seeds[0] if args.seeds and len(args.seeds) == 1 else None,
                )
                checkpoint_paths = {
                    args.seeds[0] if args.seeds and len(args.seeds) == 1 else None:
                    checkpoint_path
                }
        except (FileNotFoundError, ValueError) as error:
            parser.error(str(error))
        resolved_checkpoint_path = checkpoint_path
        checkpoint_data = torch.load(checkpoint_path, map_location='cpu')
        if not isinstance(checkpoint_data, dict):
            parser.error(f'Checkpoint must contain a mapping: {checkpoint_path}')
        checkpoint_metadata = checkpoint_data.get('model_config_dict', {})
        if not isinstance(checkpoint_metadata, dict):
            parser.error(
                f'Checkpoint model_config_dict must be a mapping: {checkpoint_path}'
            )
        if checkpoint_metadata.get('model_type', cfg.get('model_type')) != cfg.get('model_type'):
            parser.error(
                f"Checkpoint model_type {checkpoint_metadata.get('model_type')!r} "
                f"does not match variant {args.variant!r}."
            )
        for option_name, option_value, metadata_key in (
            ('--lr', args.lr, 'lr'),
            ('--fisher-c', args.fisher_c, 'fisher_c'),
            ('--kl-c', args.kl_c, 'kl_c'),
        ):
            if (
                option_value is not None
                and metadata_key in checkpoint_metadata
                and not math.isclose(
                    option_value,
                    float(checkpoint_metadata[metadata_key]),
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
            ):
                parser.error(
                    f"{option_name} conflicts with checkpoint value "
                    f"{checkpoint_metadata[metadata_key]}."
                )
        checkpoint_settings = (
            'dataset_name', 'split', 'architecture', 'input_dims', 'output_dim',
            'hidden_dims', 'kernel_dim', 'k_lipschitz', 'p_drop', 'lr',
            'loss', 'fisher_c', 'kl_c', 'lamb1', 'lamb2', 'batch_size',
            'scheduler_step_size', 'scheduler_gamma', 'scheduler_milestones',
        )
        cfg.update({
            key: checkpoint_metadata[key]
            for key in checkpoint_settings
            if key in checkpoint_metadata
        })
        if cfg.get('dataset_name') != 'CIFAR10':
            parser.error('The selected checkpoint metadata is not for CIFAR-10.')
        selected_loss = checkpoint_metadata.get('loss', selected_loss)
        if args.loss is not None and args.loss != selected_loss:
            parser.error(
                f"--loss {args.loss!r} conflicts with checkpoint loss "
                f"{selected_loss!r}."
            )
        checkpoint_seed = checkpoint_metadata.get('seed')
        checkpoint_lamb2 = checkpoint_metadata.get('lamb2')
        if checkpoint_directory:
            if checkpoint_seed is not None and int(checkpoint_seed) != selected_seeds[0]:
                parser.error(
                    f"Checkpoint seed {int(checkpoint_seed)} does not match "
                    f"requested seed {selected_seeds[0]}."
                )
        else:
            if checkpoint_seed is None:
                if args.seeds is None or len(args.seeds) != 1:
                    parser.error(
                        'Checkpoint has no seed metadata; provide exactly one seed '
                        'with --seeds.'
                    )
                checkpoint_seed = args.seeds[0]
            elif args.seeds is not None and args.seeds != [int(checkpoint_seed)]:
                parser.error(
                    f"--seeds must select checkpoint seed {int(checkpoint_seed)}."
                )
        if checkpoint_lamb2 is None:
            if args.lamb2 is None:
                parser.error(
                    'Checkpoint has no lambda2 metadata; provide --lamb2.'
                )
            checkpoint_lamb2 = args.lamb2
        elif args.lamb2 is not None and not math.isclose(
            args.lamb2, float(checkpoint_lamb2), rel_tol=1e-9, abs_tol=1e-12
        ):
            parser.error(
                f"--lamb2 conflicts with checkpoint lambda2 {checkpoint_lamb2}."
            )
        if args.sweep:
            parser.error('--sweep cannot be used with --checkpoint.')
        lamb2_list = [float(checkpoint_lamb2)]
        if checkpoint_directory:
            for seed in selected_seeds:
                seed_checkpoint = torch.load(checkpoint_paths[seed], map_location='cpu')
                if not isinstance(seed_checkpoint, dict):
                    parser.error(f'Checkpoint must contain a mapping: {checkpoint_paths[seed]}')
                seed_metadata = seed_checkpoint.get('model_config_dict', {})
                if not isinstance(seed_metadata, dict):
                    parser.error(
                        'Checkpoint model_config_dict must be a mapping: '
                        f'{checkpoint_paths[seed]}'
                    )
                metadata_seed = seed_metadata.get('seed')
                if metadata_seed is not None and int(metadata_seed) != seed:
                    parser.error(
                        f"Checkpoint {checkpoint_paths[seed]} records seed "
                        f"{int(metadata_seed)}, not requested seed {seed}."
                    )
                metadata_lamb2 = seed_metadata.get('lamb2', args.lamb2)
                if metadata_lamb2 is None or not math.isclose(
                    float(metadata_lamb2), lamb2_list[0],
                    rel_tol=1e-9, abs_tol=1e-12,
                ):
                    parser.error(
                        f"Checkpoint for seed {seed} has lambda2 "
                        f"{metadata_lamb2!r}, expected {lamb2_list[0]}."
                    )
                if seed_metadata.get('model_type', cfg.get('model_type')) != cfg.get('model_type'):
                    parser.error(
                        f"Checkpoint for seed {seed} has an incompatible model_type."
                    )
                if seed_metadata.get('dataset_name', cfg.get('dataset_name')) != 'CIFAR10':
                    parser.error(
                        f"Checkpoint for seed {seed} is not for CIFAR-10."
                    )
        else:
            selected_seeds = [int(checkpoint_seed)]
    else:
        selected_seeds = args.seeds if args.seeds is not None else DEFAULT_SEEDS

    # Determine lambda list
    if args.checkpoint is None and args.sweep:
        lamb2_list = LAMBDA_SWEEPS[args.variant]
        print(f"Lambda sweep mode: {len(lamb2_list)} values × {len(selected_seeds)} seeds "
              f"= {len(lamb2_list) * len(selected_seeds)} runs")
    elif args.checkpoint is None:
        lamb2_list = [args.lamb2 if args.lamb2 is not None else cfg['default_lamb2']]

    base_save_dir = cfg['base_save_dir'].replace('saved_models', save_root)
    setting_dir = loss_setting_directory(selected_loss, cfg)
    experiment_save_dir = os.path.join(base_save_dir, setting_dir)
    lambda_dir_pattern = os.path.join(experiment_save_dir, 'lamb{lamb2}')
    checkpoint_pattern = '{seed}-0.0_best' if is_baseline else '{seed}_best'
    report_loss_tag = str(selected_loss).replace('+', '_plus_').replace('/', '_').replace(' ', '_')
    report_pattern = (
        f'experiment_{args.variant}_loss-{report_loss_tag}_'
        'lamb{lamb2}_seed{seed}.json'
    )

    print(f"\n{'='*65}")
    print(f"Variant  : {args.variant}")
    print(f"Dataset  : {cfg['dataset_name']}")
    print(f"Arch     : {cfg['architecture']}")
    print(f"Lambdas  : {lamb2_list}")
    print(f"Loss     : {selected_loss}")
    print(f"Seeds    : {selected_seeds}")
    print(f"LR       : {cfg['lr']}  |  Epochs: {cfg['max_epochs']}")
    if cfg.get('scheduler_milestones'):
        print(
            f"LR schedule: MultiStepLR milestones={cfg['scheduler_milestones']}, "
            f"gamma={cfg.get('scheduler_gamma', 0.1)}"
        )
    elif cfg.get('scheduler_step_size'):
        print(
            f"LR schedule: StepLR step_size={cfg['scheduler_step_size']}, "
            f"gamma={cfg.get('scheduler_gamma', 0.1)}"
        )
    else:
        print("LR schedule: none (constant learning rate)")
    if args.checkpoint is not None:
        print(f"Checkpoint: {args.checkpoint}")
        if checkpoint_directory:
            print("Resolved checkpoints:")
            for seed in selected_seeds:
                print(f"  seed {seed}: {checkpoint_paths[seed]}")
            print("Results   : saved beside each checkpoint")
        else:
            print(f"Resolved  : {resolved_checkpoint_path}")
            print(f"Results   : {os.path.dirname(resolved_checkpoint_path)}")
    else:
        print(f"Save to  : {os.path.join(lambda_dir_pattern, checkpoint_pattern)}")
        print(f"Reports  : {os.path.join(lambda_dir_pattern, report_pattern)}")
    print(f"Device   : {device}")
    print(f"{'='*65}\n")

    total = len(lamb2_list) * len(selected_seeds)
    done = 0
    for lamb2 in lamb2_list:
        print(f"\n{'─'*50}")
        print(f"lamb2 = {lamb2}  ({done}/{total} runs done)")
        print(f"{'─'*50}")
        for seed in selected_seeds:
            print(f"\n── seed {seed} | lamb2={lamb2} ──────────────────────────")
            train_one_seed(cfg, seed, lamb2, device, args.variant,
                           loss_name=selected_loss,
                           check_evidence_stats=(
                               args.check_evidence_stats and not args.eval_only
                           ),
                           eval_cifar10c=args.eval_cifar10c,
                           eval_cifar10_noise=args.eval_cifar10_noise,
                           eval_only=args.eval_only,
                           checkpoint_path=checkpoint_paths.get(
                               seed, resolved_checkpoint_path
                           ))
            done += 1

    print(f"\n\nAll done. {done} runs completed.")
    print(f"Checkpoints in: {os.path.join(lambda_dir_pattern, checkpoint_pattern)}")
    print(f"Reports in: {os.path.join(lambda_dir_pattern, report_pattern)}")

    print("\nGenerating Experiment Summary Table...")


if __name__ == '__main__':
    main()
