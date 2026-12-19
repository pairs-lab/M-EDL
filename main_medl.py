import os
import logging
import math
import torch
import wandb
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict
import pandas as pd
from pathlib import Path
import itertools
import random
from pprint import pprint
from sklearn.metrics import average_precision_score, roc_auc_score

from train import train, compute_prediction_consistency, compute_hard_accuracy
from dataset import CIFAR10C_CORRUPTIONS, get_dataset

from models.model_loader import load_model
from models.ModifiedEvidentialN import ModifiedEvidentialNet
from models.MEDLNet import MEDLNet

from utils.io_utils import DataWriter
from utils import plot_utils
from utils.metrics import accuracy, confidence, anomaly_detection, our_confidence, our_anomaly_detection
from utils.metrics import compute_X_Y_alpha, name2abbrv, router_u_channels
from utils.ece import _ECELoss

create_model = {'menet': ModifiedEvidentialNet, 'medlnet': MEDLNet}
logging.getLogger().setLevel(logging.INFO)

# [CKPT] Which saved checkpoint to evaluate -> file suffix next to model_path.
CKPT_SUFFIXES = {
    'best': '_best',                    # best validation accuracy
    'best_nll': '_best_nll',            # lowest validation NLL
    'best_ood_aupr': '_best_ood_aupr',  # highest mean validation OOD AUPR
    'last': '_last',                    # last trained epoch
}


def _summarize_evidence(dataset_name, sample_type, values, num_classes, lamb2):
    """Print and return distribution statistics for per-sample total evidence."""
    evidence = np.asarray(values, dtype=np.float64).reshape(-1)
    finite_evidence = evidence[np.isfinite(evidence)]
    if finite_evidence.size == 0:
        raise RuntimeError(
            f"No finite evidence values for {dataset_name}/{sample_type}."
        )

    counts, bin_edges = np.histogram(finite_evidence, bins=100)
    mode_index = int(np.argmax(counts))
    mode_evidence = float((bin_edges[mode_index] + bin_edges[mode_index + 1]) / 2)
    mean_evidence = float(finite_evidence.mean())
    low_bin_edges = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]

    print(f"\n{'=' * 60}")
    print(f"  {dataset_name} {sample_type} Evidence Statistics")
    print(f"{'=' * 60}")
    print(f"  lamb2 (center candidate): {float(lamb2):.6g}")
    print(f"  K (num classes):          {num_classes}")
    print(f"  N samples:                {finite_evidence.size}")
    print("  ---")
    print(f"  Mean E:                   {mean_evidence:.6g}")
    print(f"  Median E:                 {np.median(finite_evidence):.6g}")
    print(f"  Mode E (approx):          {mode_evidence:.6g}")
    print(f"  Std E:                    {finite_evidence.std():.6g}")
    print(f"  Min E:                    {finite_evidence.min():.6g}")
    print(f"  Max E:                    {finite_evidence.max():.6g}")
    print(f"  P0.1 E:                   {np.percentile(finite_evidence, 0.1):.6g}")
    print(f"  P1 E:                     {np.percentile(finite_evidence, 1):.6g}")
    print(f"  P10 E:                    {np.percentile(finite_evidence, 10):.6g}")
    print(f"  P90 E:                    {np.percentile(finite_evidence, 90):.6g}")
    print("  ---")
    print(f"  E/K (mean):               {mean_evidence / num_classes:.6g}")
    print(f"  E/K (mode):               {mode_evidence / num_classes:.6g}")
    for lower, upper in zip(low_bin_edges, low_bin_edges[1:]):
        fraction = np.mean(
            (finite_evidence >= lower) & (finite_evidence < upper)
        )
        print(f"  Fraction {lower:.0e} <= E < {upper:.0e}: {fraction:.4%}")
    fraction_below_first = np.mean(finite_evidence < low_bin_edges[1])
    print(f"  Fraction E < {low_bin_edges[1]:.0e}: {fraction_below_first:.4%}")

    center_prior_fraction = (
        num_classes * float(lamb2)
        / (mean_evidence + num_classes * float(lamb2))
    )
    low_lamb2 = 0.1 * mode_evidence / num_classes
    high_lamb2 = 0.9 * mode_evidence / num_classes
    low_prior_fraction = (
        num_classes * low_lamb2
        / (mean_evidence + num_classes * low_lamb2)
        if mean_evidence + num_classes * low_lamb2 > 0 else 0.0
    )
    high_prior_fraction = (
        num_classes * high_lamb2
        / (mean_evidence + num_classes * high_lamb2)
        if mean_evidence + num_classes * high_lamb2 > 0 else 0.0
    )
    print("  ---")
    print(f"  Center-candidate prior fraction: {center_prior_fraction:.4%}")
    print(f"  Prior fraction at 0.1*mode(E)/K: {low_prior_fraction:.4%}")
    print(f"  Prior fraction at 0.9*mode(E)/K: {high_prior_fraction:.4%}")
    print(f"{'=' * 60}")

    summary = {
        'dataset': dataset_name,
        'split': sample_type,
        'n_samples': int(finite_evidence.size),
        'n_nonfinite': int(evidence.size - finite_evidence.size),
        'lamb2_center': float(lamb2),
        'mean_E': mean_evidence,
        'median_E': float(np.median(finite_evidence)),
        'mode_E': mode_evidence,
        'std_E': float(finite_evidence.std()),
        'min_E': float(finite_evidence.min()),
        'max_E': float(finite_evidence.max()),
        'p0_1_E': float(np.percentile(finite_evidence, 0.1)),
        'p1_E': float(np.percentile(finite_evidence, 1)),
        'p10_E': float(np.percentile(finite_evidence, 10)),
        'p90_E': float(np.percentile(finite_evidence, 90)),
        'mean_E_per_class': mean_evidence / num_classes,
        'mode_E_per_class': mode_evidence / num_classes,
        'center_prior_fraction': float(center_prior_fraction),
        'low_mode_prior_fraction': float(low_prior_fraction),
        'high_mode_prior_fraction': float(high_prior_fraction),
    }
    for lower, upper in zip(low_bin_edges, low_bin_edges[1:]):
        key = f'fraction_E_{lower:g}_to_{upper:g}'
        summary[key] = float(np.mean(
            (finite_evidence >= lower) & (finite_evidence < upper)
        ))
    summary[f'fraction_E_below_{low_bin_edges[1]:g}'] = float(fraction_below_first)
    return finite_evidence, summary


def _save_evidence_report(distributions, results_dir, seed, config_id):
    """Persist per-split evidence summaries and an all-seed distribution plot."""
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset_name, sample_type, values, num_classes, lamb2 in distributions:
        _, summary = _summarize_evidence(
            dataset_name, sample_type, values, num_classes, lamb2
        )
        rows.append({
            'seed': seed,
            'config_id': config_id,
            **summary,
        })

    summary_path = os.path.join(results_dir, 'evidence_statistics.csv')
    if os.path.exists(summary_path):
        existing = pd.read_csv(summary_path)
        existing = existing[existing['seed'] != seed]
        report = pd.concat([existing, pd.DataFrame(rows)], ignore_index=True)
    else:
        report = pd.DataFrame(rows)
    report.to_csv(summary_path, index=False)
    print(f"Saved evidence statistics to {summary_path}")

    evidence_cache_dir = Path(results_dir) / '.evidence_stats_cache'
    evidence_cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = evidence_cache_dir / f'seed_{int(seed)}.npz'
    cache_payload = {'seed': np.asarray(int(seed), dtype=np.int64)}
    for index, (dataset_name, sample_type, values, _, _) in enumerate(distributions):
        cache_payload[f'dataset_{index}'] = np.asarray(dataset_name)
        cache_payload[f'sample_type_{index}'] = np.asarray(sample_type)
        cache_payload[f'values_{index}'] = np.asarray(values, dtype=np.float64)
    cache_payload['count'] = np.asarray(len(distributions), dtype=np.int64)
    np.savez_compressed(cache_path, **cache_payload)

    seed_records = []
    for path in sorted(evidence_cache_dir.glob('seed_*.npz')):
        with np.load(path, allow_pickle=False) as cached:
            record_seed = int(np.asarray(cached['seed']).item())
            count = int(np.asarray(cached['count']).item())
            record_distributions = [
                (
                    str(np.asarray(cached[f'dataset_{index}']).item()),
                    str(np.asarray(cached[f'sample_type_{index}']).item()),
                    np.asarray(cached[f'values_{index}'], dtype=np.float64),
                )
                for index in range(count)
            ]
        seed_records.append((record_seed, record_distributions))
    seed_records.sort(key=lambda item: item[0])

    all_values = np.concatenate([
        values
        for _, record_distributions in seed_records
        for _, _, values in record_distributions
    ])
    finite_values = all_values[np.isfinite(all_values)]
    if finite_values.size == 0:
        raise RuntimeError("Cannot plot evidence distributions: no finite values.")
    bins = np.histogram_bin_edges(finite_values, bins=100)

    n = len(seed_records)
    ncols = min(3, n)
    nrows = math.ceil(n / ncols)
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(5.4 * ncols, 4.3 * nrows),
        squeeze=False,
        sharex=True,
    )
    axes = axes.ravel()
    for ax, (record_seed, record_distributions) in zip(axes, seed_records):
        for dataset_name, sample_type, values in record_distributions:
            plot_values = values[np.isfinite(values)]
            if plot_values.size:
                ax.hist(
                    plot_values,
                    bins=bins,
                    density=True,
                    histtype='step',
                    linewidth=1.6,
                    label=f'{dataset_name} {sample_type}',
                )
        ax.set_title(f'Seed {record_seed}', fontsize=12)
        ax.set_xlabel('Total evidence E')
        ax.set_ylabel('Density')
        ax.grid(True, linestyle='--', alpha=0.35)
        ax.legend(fontsize=8)
    for ax in axes[n:]:
        ax.axis('off')

    fig.suptitle(f'Evidence distributions - {config_id} — all seeds', fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    plot_path = os.path.join(results_dir, f'{config_id}_evidence_distribution_all_seeds.png')
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"Saved all-seed evidence distribution plot to {plot_path}")


def _collect_total_evidence(model, loader, device):
    """Collect per-sample total backbone evidence without retaining images."""
    evidence_values = []
    model.eval()
    with torch.no_grad():
        for inputs, _ in loader:
            evidence = model(
                inputs.to(device),
                return_output='evidence',
                compute_loss=False,
            )
            evidence_values.append(evidence.sum(dim=-1).detach().cpu().numpy())
    if not evidence_values:
        raise RuntimeError("The evidence loader produced no samples.")
    return np.concatenate(evidence_values)


def _evaluate_cifar10c(
    model,
    id_alpha,
    id_router,
    id_pi_reference,
    metric_list,
    batch_size,
    split,
    seed,
    lamb1,
    lamb2,
    max_epochs,
    noise_epsilon,
    device,
    results_dir,
    config_id,
):
    expected_splits = {
        (corruption, severity)
        for corruption in CIFAR10C_CORRUPTIONS
        for severity in range(1, 6)
    }
    results_path = os.path.join(results_dir, f'{config_id}_CIFAR10-C.csv')
    summary_path = os.path.join(
        results_dir, f'{config_id}_CIFAR10-C_summary.json'
    )
    existing = pd.read_csv(results_path) if os.path.exists(results_path) else pd.DataFrame()
    current_seed = existing[existing['seed'] == seed] if not existing.empty else pd.DataFrame()
    existing_splits = (
        set(zip(current_seed['corruption'], current_seed['severity']))
        if not current_seed.empty
        else set()
    )
    summary_has_seed = False
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as summary_file:
            summary_has_seed = str(seed) in json.load(summary_file)
    required_metric_columns = {
        f'ood_{name2abbrv.get(name, name)}_{suffix}'
        for name in metric_list
        for suffix in ('apr', 'auroc')
    }
    has_required_metrics = required_metric_columns.issubset(current_seed.columns)
    if (
        expected_splits.issubset(existing_splits)
        and summary_has_seed
        and has_required_metrics
    ):
        print(f"[SKIP] CIFAR-10-C results already exist for seed={seed}.")
        return

    rows = []
    for corruption in CIFAR10C_CORRUPTIONS:
        for severity in range(1, 6):
            dataset_name = f'CIFAR10C_{corruption}_S{severity}'
            _, _, loader, _, _ = get_dataset(
                dataset_name,
                batch_size=batch_size,
                split=split,
                seed=seed,
                id_dataset='CIFAR10',
                use_legacy_aug=False,
            )
            _, _, ood_alpha, ood_router = compute_X_Y_alpha(
                model,
                loader,
                device,
                return_softmax=False,
                noise_epsilon=noise_epsilon,
                epoch=max_epochs,
                max_epochs=max_epochs,
                return_router=True,
            )
            row = {
                'seed': seed,
                'corruption': corruption,
                'severity': severity,
                'n_samples': len(loader.dataset),
            }
            for name in metric_list:
                abb_name = name2abbrv.get(name, name)
                aupr, auroc, _, _ = our_anomaly_detection(
                    alpha=id_alpha,
                    ood_alpha=ood_alpha,
                    uncertainty_type=name,
                    save_path=None,
                    return_scores=True,
                    lamb1=lamb1,
                    lamb2=lamb2,
                    router=id_router,
                    ood_router=ood_router,
                    id_pi_reference=id_pi_reference,
                )
                row[f'ood_{abb_name}_apr'] = float(aupr * 100)
                row[f'ood_{abb_name}_auroc'] = float(auroc * 100)
            rows.append(row)
            print(f"[CIFAR-10-C] {corruption} severity={severity} evaluated.")

    preserved = existing[existing['seed'] != seed] if not existing.empty else existing
    updated = pd.concat([preserved, pd.DataFrame(rows)], ignore_index=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    temp_results_path = f'{results_path}.tmp'
    updated.to_csv(temp_results_path, index=False)
    os.replace(temp_results_path, results_path)

    metric_columns = [
        column for column in updated.columns
        if column.startswith('ood_') and column.endswith(('_apr', '_auroc'))
    ]
    summary_by_seed = {}
    for result_seed, seed_frame in updated.groupby('seed'):
        by_corruption = seed_frame.groupby('corruption')[metric_columns].mean()
        summary_by_seed[str(int(result_seed))] = {
            'mean_all_corruption_severities': {
                column: float(seed_frame[column].mean())
                for column in metric_columns
            },
            'mean_by_corruption': {
                corruption: {
                    column: float(value)
                    for column, value in row.items()
                }
                for corruption, row in by_corruption.iterrows()
            },
        }
    temp_summary_path = f'{summary_path}.tmp'
    with open(temp_summary_path, 'w', encoding='utf-8') as summary_file:
        json.dump(summary_by_seed, summary_file, indent=2, allow_nan=False)
    os.replace(temp_summary_path, summary_path)
    print(f"Saved CIFAR-10-C metrics to {results_path}")
    print(f"Saved CIFAR-10-C summary to {summary_path}")


def _evaluate_cifar10_noise(
    model,
    id_alpha,
    id_router,
    id_pi_reference,
    metric_list,
    test_loader,
    seed,
    lamb1,
    lamb2,
    max_epochs,
    device,
    results_dir,
    config_id,
):
    noise_levels = tuple(round(step * 0.025, 3) for step in range(1, 9))
    results_path = os.path.join(
        results_dir, f'{config_id}_CIFAR-10-noise.csv'
    )
    summary_path = os.path.join(
        results_dir, f'{config_id}_CIFAR-10-noise_summary.json'
    )
    existing = (
        pd.read_csv(results_path)
        if os.path.exists(results_path)
        else pd.DataFrame()
    )
    current_seed = (
        existing[existing['seed'] == seed]
        if not existing.empty
        else pd.DataFrame()
    )
    completed_levels = (
        {round(float(value), 3) for value in current_seed['noise_std']}
        if not current_seed.empty and 'noise_std' in current_seed
        else set()
    )
    summary_has_seed = False
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as summary_file:
            summary_has_seed = str(seed) in json.load(summary_file)
    required_metric_columns = {
        f'noise_{name2abbrv.get(name, name)}_{suffix}'
        for name in metric_list
        for suffix in ('apr', 'auroc')
    }
    has_required_metrics = required_metric_columns.issubset(current_seed.columns)
    if (
        set(noise_levels).issubset(completed_levels)
        and summary_has_seed
        and has_required_metrics
    ):
        print(f"[SKIP] CIFAR-10 noise results already exist for seed={seed}.")
        return

    rows = []
    for noise_std in noise_levels:
        # Convert raw CIFAR pixel noise to normalized model-input units.
        normalized_noise_std = torch.tensor(
            [noise_std / channel_std for channel_std in (0.247, 0.243, 0.261)]
        ).view(1, 3, 1, 1)
        noisy_labels, _, noisy_alpha, noisy_router = compute_X_Y_alpha(
            model,
            test_loader,
            device,
            noise_epsilon=normalized_noise_std,
            return_softmax=False,
            epoch=max_epochs,
            max_epochs=max_epochs,
            return_router=True,
        )
        row = {
            'seed': seed,
            'noise_std': noise_std,
            'n_samples': len(noisy_labels),
            'accuracy': float(
                accuracy(Y=noisy_labels, alpha=noisy_alpha) * 100
            ),
        }
        noise_labels = np.concatenate((
            np.zeros(id_alpha.shape[0]),
            np.ones(len(noisy_labels)),
        ))
        for name in metric_list:
            metric_key = name2abbrv.get(name, name)
            _, _, detection_scores, _ = our_anomaly_detection(
                alpha=id_alpha,
                ood_alpha=noisy_alpha,
                uncertainty_type=name,
                save_path=None,
                return_scores=True,
                lamb1=lamb1,
                lamb2=lamb2,
                router=id_router,
                ood_router=noisy_router,
                id_pi_reference=id_pi_reference,
            )
            noisy_uncertainty_scores = -detection_scores
            row[f'noise_{metric_key}_apr'] = float(
                average_precision_score(
                    noise_labels, noisy_uncertainty_scores
                ) * 100
            )
            row[f'noise_{metric_key}_auroc'] = float(
                roc_auc_score(noise_labels, noisy_uncertainty_scores) * 100
            )
        rows.append(row)
        print(
            f"[CIFAR-10 noise] std={noise_std:.3f} "
            f"accuracy={row['accuracy']:.2f}% evaluated."
        )

    preserved = existing[existing['seed'] != seed] if not existing.empty else existing
    updated = pd.concat([preserved, pd.DataFrame(rows)], ignore_index=True)
    Path(results_dir).mkdir(parents=True, exist_ok=True)
    temp_results_path = f'{results_path}.tmp'
    updated.to_csv(temp_results_path, index=False)
    os.replace(temp_results_path, results_path)

    metric_columns = [
        column for column in updated.columns
        if column.startswith('noise_')
        and column.endswith(('_apr', '_auroc'))
    ]
    summary_by_seed = {}
    for result_seed, seed_frame in updated.groupby('seed'):
        summary_by_seed[str(int(result_seed))] = {
            f'{float(noise_std):.3f}': {
                column: float(value)
                for column, value in seed_frame[
                    seed_frame['noise_std'].round(3) == noise_std
                ][['accuracy', *metric_columns]].mean().items()
            }
            for noise_std in noise_levels
        }
    temp_summary_path = f'{summary_path}.tmp'
    with open(temp_summary_path, 'w', encoding='utf-8') as summary_file:
        json.dump(summary_by_seed, summary_file, indent=2, allow_nan=False)
    os.replace(temp_summary_path, summary_path)
    print(f"Saved CIFAR-10 noise metrics to {results_path}")
    print(f"Saved CIFAR-10 noise summary to {summary_path}")


@torch.no_grad()
def _debug_medl_prediction_consistency(
    model,
    loader,
    device,
    num_classes,
):
    """Compare backbone evidence, fused alpha, and MEDL hard predictions.

    Uses one deterministic validation batch. The model's original train/eval
    state is restored afterwards. This is diagnostic only; it does not update
    parameters or buffers.
    """
    was_training = model.training
    model.eval()

    try:
        batch = next(iter(loader), None)
        if batch is None:
            raise RuntimeError(
                "Cannot run prediction-consistency check: validation loader is empty."
            )

        inputs, labels = batch
        inputs = inputs.to(device)
        labels = labels.to(device).long().view(-1)

        # Backbone evidence from the frozen sequential network.
        evidence = model(
            inputs,
            return_output='evidence',
            compute_loss=False,
        )

        # M-EDL fused Dirichlet parameters. MEDL outputs may append routing
        # diagnostics after the first K class-wise alpha values.
        alpha_output = model(
            inputs,
            return_output='alpha',
            compute_loss=False,
            epoch=0,
            max_epochs=1.0,
        )
        if not torch.is_tensor(evidence) or not torch.is_tensor(alpha_output):
            raise TypeError(
                "Expected tensor outputs for return_output='evidence' and 'alpha'."
            )
        if evidence.ndim != 2 or evidence.shape[1] != num_classes:
            raise RuntimeError(
                f"Unexpected evidence shape {tuple(evidence.shape)}; "
                f"expected [batch, {num_classes}]."
            )
        if alpha_output.ndim != 2 or alpha_output.shape[1] < num_classes:
            raise RuntimeError(
                f"Unexpected alpha output shape {tuple(alpha_output.shape)}; "
                f"expected [batch, >= {num_classes}]."
            )
        alpha = alpha_output[:, :num_classes]

        # This is the same hard-prediction interface used by
        # compute_loss_accuracy() during validation.
        hard_output = model(
            inputs,
            labels,
            return_output='hard',
            compute_loss=True,
            epoch=0,
            max_epochs=1.0,
        )
        if not torch.is_tensor(hard_output):
            raise TypeError(
                "Expected a tensor from MEDLNet(return_output='hard')."
            )
        hard_prediction = hard_output.reshape(-1).long()

        if evidence.shape[0] != labels.numel() or alpha.shape[0] != labels.numel():
            raise RuntimeError("Batch dimension mismatch among evidence, alpha, and labels.")
        if hard_prediction.numel() != labels.numel():
            raise RuntimeError(
                f"Hard prediction has {hard_prediction.numel()} values for "
                f"{labels.numel()} labels."
            )

        evidence_prediction = evidence.argmax(dim=1)
        alpha_prediction = alpha.argmax(dim=1)

        # For a uniform prior, alpha_k - evidence_k must be the same scalar
        # for every class within each sample.
        class_offsets = alpha - evidence
        offset_spread = (
            class_offsets - class_offsets.mean(dim=1, keepdim=True)
        ).abs().max().item()

        total = labels.numel()
        evidence_acc = (evidence_prediction == labels).sum().item() / total
        alpha_acc = (alpha_prediction == labels).sum().item() / total
        hard_acc = (hard_prediction == labels).sum().item() / total
        alpha_mismatch = (alpha_prediction != evidence_prediction).sum().item()
        hard_mismatch = (hard_prediction != evidence_prediction).sum().item()

        print("\n========== PREDICTION CONSISTENCY CHECK ==========")
        print(f"Samples checked: {total}")
        print(f"Evidence accuracy: {100.0 * evidence_acc:.4f}%")
        print(f"Alpha accuracy:    {100.0 * alpha_acc:.4f}%")
        print(f"Hard accuracy:     {100.0 * hard_acc:.4f}%")
        print(f"Evidence vs Alpha mismatch: {alpha_mismatch}/{total}")
        print(f"Evidence vs Hard mismatch:  {hard_mismatch}/{total}")
        print(f"Max class-wise offset spread: {offset_spread:.12g}")
        print("==================================================\n")

    finally:
        # Restore the prior mode. MEDLNet.train() should keep the frozen
        # backbone's sequential module in eval mode when complete_frozen=True.
        model.train(was_training)


@torch.no_grad()
def _eval_backbone(model, loader, device, lam, num_classes):
    """Backbone-only accuracy/NLL with a fixed lambda: P = (e + lam) / (sum(e) + K*lam)."""
    model.eval()
    correct = total = 0
    nll = 0.0
    for X, Y in loader:
        Y = Y.to(device)
        e = model(X.to(device), return_output='evidence', compute_loss=False)
        correct += (e.argmax(-1) == Y).sum().item()
        p = (e + lam) / (e.sum(-1, keepdim=True) + num_classes * lam)
        nll += -torch.log(p[torch.arange(len(Y)), Y].clamp_min(1e-12)).sum().item()
        total += len(Y)
    return correct / total, nll / total


@torch.no_grad()
def _backbone_alpha(model, loader, device, lam=1.0):
    """Backbone-only Dirichlet parameters alpha = softplus(logits) + lam, shape (N, K), on CPU."""
    model.eval()
    chunks = []
    for X, _ in loader:
        e = model(X.to(device), return_output='evidence', compute_loss=False)
        chunks.append((e + lam).detach().cpu())
    return torch.cat(chunks, dim=0)


def flatten(d, parent_key='', sep='_'):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def is_ood_result_done(csv_file, seed, ood_dataset_name, required_metrics=None):
    """Return True if a complete result row exists for the requested metrics."""
    if not os.path.exists(csv_file):
        return False
    try:
        df = pd.read_csv(csv_file)
        if 'seed' in df.columns and 'ood_dataset_name' in df.columns:
            match = df[(df['seed'] == seed) & (df['ood_dataset_name'] == ood_dataset_name)]
            if match.empty:
                return False
            if required_metrics is None:
                return True
            row = match.iloc[-1]
            return all(
                f'{prefix}_{name2abbrv.get(metric, metric)}_{suffix}' in match.columns
                and pd.notna(row.get(
                    f'{prefix}_{name2abbrv.get(metric, metric)}_{suffix}'
                ))
                for prefix in ('id', 'ood')
                for metric in required_metrics
                for suffix in ('apr', 'auroc')
            )
    except Exception:
        pass
    return False


def migrate_state_dict(state_dict):
    """Rename legacy 'mixing_net.*' keys to 'router.*' for checkpoints saved before the
    _build_mixing_net refactor that unified both architectures under self.router."""
    if not any(k.startswith('mixing_net.') for k in state_dict):
        return state_dict
    print("[migrate] Renaming 'mixing_net.*' → 'router.*' in checkpoint.")
    return {k.replace('mixing_net.', 'router.', 1): v for k, v in state_dict.items()}


def _checkpoint_incompatibilities(model, checkpoint, config_dict):
    incompatibilities = []
    saved_config = checkpoint.get('model_config_dict')
    config_keys = (
        'architecture', 'input_dims', 'output_dim', 'hidden_dims', 'kernel_dim',
        'active_features', 'num_heads', 'prior_lambdas', 'lambda_min',
        'lambda_max', 'use_range_e', 'freeze_backbone', 'norm_type', 'use_sp',
        'router_hidden_dims', 'fusion_mode', 'complete_frozen',
    )
    if isinstance(saved_config, dict):
        for key in config_keys:
            if (
                key in saved_config
                and key in config_dict
                and saved_config[key] != config_dict[key]
            ):
                incompatibilities.append(
                    f"{key} differs (checkpoint={saved_config[key]!r}, "
                    f"current={config_dict[key]!r})"
                )

    checkpoint_state = migrate_state_dict(checkpoint['model_state_dict'])
    model_state = model.state_dict()
    missing_keys = sorted(model_state.keys() - checkpoint_state.keys())
    unexpected_keys = sorted(checkpoint_state.keys() - model_state.keys())
    incompatibilities.extend(
        f"missing model parameter {key}" for key in missing_keys[:5]
    )
    incompatibilities.extend(
        f"unexpected checkpoint parameter {key}" for key in unexpected_keys[:5]
    )
    for key in model_state.keys() & checkpoint_state.keys():
        if model_state[key].shape != checkpoint_state[key].shape:
            incompatibilities.append(
                f"{key} shape differs (checkpoint={tuple(checkpoint_state[key].shape)}, "
                f"current={tuple(model_state[key].shape)})"
            )
    return incompatibilities


def _resolve_pretrained_backbone_path(directory, checkpoint_name, seed, dataset_name):
    checkpoint_name = checkpoint_name.replace("{seed}", str(seed))
    checkpoint_path = os.path.join(directory, checkpoint_name)
    if os.path.isfile(checkpoint_path):
        return checkpoint_path
    checkpoint_root, extension = os.path.splitext(checkpoint_path)
    if extension not in {'.pt', '.zip'}:
        checkpoint_root = checkpoint_path
    for candidate in (
        f'{checkpoint_root}.pt',
        f'{checkpoint_root}.zip',
        checkpoint_root,
    ):
        if os.path.isfile(candidate):
            return candidate
    if dataset_name != 'CIFAR10':
        return checkpoint_path

    if checkpoint_name == f'{seed}_best':
        alternate_name = f'{seed}-0.0_best'
    elif checkpoint_name == f'{seed}-0.0_best':
        alternate_name = f'{seed}_best'
    else:
        return checkpoint_path

    alternate_path = os.path.join(directory, alternate_name)
    if os.path.isfile(alternate_path):
        print(
            "Configured CIFAR-10 backbone checkpoint "
            f"{checkpoint_name} not found; using {alternate_name}."
        )
        return alternate_path
    alternate_root, alternate_extension = os.path.splitext(alternate_path)
    if alternate_extension not in {'.pt', '.zip'}:
        alternate_root = alternate_path
    for candidate in (
        f'{alternate_root}.pt',
        f'{alternate_root}.zip',
        alternate_root,
    ):
        if os.path.isfile(candidate):
            print(
                "Configured CIFAR-10 backbone checkpoint "
                f"{checkpoint_name} not found; using "
                f"{os.path.basename(candidate)}."
            )
            return candidate
    return checkpoint_path


def main(config_dict, fuse_uncertainty=None):
    config_id = config_dict['config_id']
    suffix = config_dict['suffix']

    seeds = config_dict['seeds']

    dataset_name = config_dict['dataset_name']
    ood_dataset_names = config_dict['ood_dataset_names']
    split = config_dict['split']

    # [CKPT] Which checkpoint to evaluate, and which OOD sets drive best_ood_aupr.
    # NOTE: read here, BEFORE `config_dict` is rebound to an OrderedDict in the loop.
    ckpt_tag = config_dict.get('ckpt_tag', 'best')
    if ckpt_tag not in CKPT_SUFFIXES:
        raise ValueError(
            f"ckpt_tag must be one of {sorted(CKPT_SUFFIXES)}, got {ckpt_tag!r}."
        )
    ckpt_suffix = CKPT_SUFFIXES[ckpt_tag]

    val_ood_dataset_names = config_dict.get('val_ood_dataset_names') or None
    val_ood_is_fallback = False
    if val_ood_dataset_names is None:
        # Fallback: reuse the reported OOD sets. This leaks test-time OOD data
        # into checkpoint selection, so a warning is printed per run below.
        val_ood_dataset_names = list(ood_dataset_names)
        val_ood_is_fallback = True

    # Model parameters
    model_type = config_dict['model_type']
    name_model_list = config_dict['name_model']
    fusion_mode = config_dict.get('fusion_mode', 'geometric_lambda')
    if fusion_mode not in {'geometric_lambda', 'arithmetic_opinion'}:
        raise ValueError(
            "fusion_mode must be 'geometric_lambda' or 'arithmetic_opinion', "
            f"got {fusion_mode!r}."
        )
    if model_type != 'medlnet' and fusion_mode != 'geometric_lambda':
        raise ValueError("Non-default fusion modes are supported only for MEDLNet.")

    # Architecture parameters
    directory_model = config_dict['directory_model']
    architecture = config_dict['architecture']
    input_dims = config_dict['input_dims']
    output_dim = config_dict['output_dim']
    hidden_dims = config_dict['hidden_dims']
    kernel_dim = config_dict['kernel_dim']
    k_lipschitz = config_dict['k_lipschitz']

    # Training parameters
    max_epochs = config_dict['max_epochs']
    patience = config_dict['patience']
    frequency = config_dict['frequency']
    batch_size = config_dict['batch_size']
    lr_list = config_dict['lr']
    loss = config_dict['loss']
    lamb1_list = config_dict['lamb1_list']
    lamb2_list = config_dict['lamb2_list']
    kl_c_list = config_dict['kl_c']

    clf_type = config_dict['clf_type']
    fisher_c_list = config_dict['fisher_c']
    noise_epsilon = config_dict['noise_epsilon']
    active_features = config_dict.get('active_features', ['u', 'H', 'delta_b', 'intra_var_P', 'inter_var_P', 'C_intra', 'P', 'E', 'b', 'H_b', 'D_b', 'top2_gap'])
    num_heads = config_dict.get('num_heads', 5)
    prior_lambdas = config_dict.get('prior_lambdas', None)
    lambda_min = config_dict.get('lambda_min', 0.01)
    lambda_max = config_dict.get('lambda_max', 10.0)
    use_range_e = config_dict.get('use_range_e', False)

    entropy_c = config_dict.get('entropy_c', 0.0)
    if isinstance(entropy_c, list):
        entropy_c = entropy_c[0]
    rb_c = config_dict.get('rb_c', 0.0)
    if isinstance(rb_c, list):
        rb_c = rb_c[0]

    # Only the complete-frozen mode is used: `complete_frozen` is the single switch.
    # `freeze_backbone` is derived from it (kept as a variable because MEDLNet and
    # existing checkpoints' saved configs still carry that key).
    complete_frozen = config_dict.get('complete_frozen', True)
    freeze_backbone = complete_frozen
    pretrained_backbone_name = config_dict.get('pretrained_backbone_name', None)
    use_new_mixing_net = config_dict.get('use_new_mixing_net', False)
    norm_type = config_dict.get('norm_type', 'bn')
    use_sp = config_dict.get('use_sp', config_dict.get('use_spectral_norm', False))
    router_hidden_dims = config_dict.get('router_hidden_dims', None)

    warmup_epochs = config_dict.get('warmup_epochs', 0)

    model_dir = config_dict['model_dir']
    results_dir = config_dict['results_dir']
    stat_dir = config_dict['stat_dir']
    stat_dir_base = stat_dir
    store_results = config_dict['store_results']
    store_stat = config_dict['store_stat']
    evidence_stats = config_dict.get('evidence_stats', False)
    evaluate_cifar10c = config_dict.get('evaluate_cifar10c', False)
    eval_cifar10c_only = config_dict.get('_eval_cifar10c_only', False)
    evaluate_cifar10_noise = config_dict.get('evaluate_cifar10_noise', False)
    eval_cifar10_noise_only = config_dict.get(
        '_eval_cifar10_noise_only', False
    )
    if eval_cifar10c_only or eval_cifar10_noise_only:
        evidence_stats = False
    if (evaluate_cifar10c or evaluate_cifar10_noise) and (
        dataset_name != 'CIFAR10' or model_type != 'medlnet'
    ):
        raise ValueError(
            "CIFAR-10-C and CIFAR-10 noise evaluation are supported only "
            "for CIFAR10 MEDL runs."
        )
    if eval_cifar10c_only and not evaluate_cifar10c:
        raise ValueError("CIFAR-10-C eval-only mode requires CIFAR-10-C evaluation.")
    if eval_cifar10_noise_only and not evaluate_cifar10_noise:
        raise ValueError(
            "CIFAR-10 noise eval-only mode requires CIFAR-10 noise evaluation."
        )
    if (
        (eval_cifar10c_only or eval_cifar10_noise_only)
        and name_model_list != [None]
    ):
        raise ValueError(
            "CIFAR-10 eval-only mode requires a saved MEDL feature-combination "
            "checkpoint, not a named baseline model."
        )
    if evidence_stats and model_type != 'medlnet':
        raise ValueError("--evidence-stats is supported only for MEDLNet runs.")

    use_wandb = config_dict['use_wandb']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for setting in itertools.product(seeds, lr_list, fisher_c_list, name_model_list, lamb1_list, lamb2_list, kl_c_list):
        (seed, lr, fisher_c, name_model, lamb1, lamb2, kl_c) = setting

        random.seed(seed)
        os.environ['PYTHONHASHSEED'] = str(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        ## Load dataset (Change E standard augmentation)
        train_loader, val_loader, test_loader, N, output_dim = get_dataset(
            dataset_name,
            batch_size=batch_size,
            split=split,
            seed=seed,
            use_legacy_aug=False,
            imbalance_factor=config_dict.get('imbalance_factor', 0.0),
        )

        logging.info(f'Received configuration [main_medl]: seed {seed}')
        logging.info(f'DATASET | '
                     f'dataset_name {dataset_name} - '
                     f'ood_dataset_names {ood_dataset_names} - '
                     f'split {split}')

        ## Train or Load a pre-trained model
        if name_model is not None:
            logging.info(f'MODEL: {name_model}')
            config_dict = OrderedDict(name_model=name_model, model_type=model_type, seed=seed,
                                      dataset_name=dataset_name, split=split, loss=loss, epsilon=noise_epsilon)

            if use_wandb:
                run = wandb.init(project='M-EDL', reinit=True,
                                 group=f'{dataset_name}_{ood_dataset_names}',
                                 name=f'{model_type}_{loss}_ep{noise_epsilon}_{seed}')

            model = load_model(directory_model=directory_model, name_model=name_model, model_type=model_type)
            stat_dir = stat_dir + f'{name_model}'

        else:
            logging.info(f'ARCHITECTURE | '
                         f' model_type {model_type} - '
                         f' architecture {architecture} - '
                         f' input_dims {input_dims} - '
                         f' output_dim {output_dim} - '
                         f' hidden_dims {hidden_dims} - '
                         f' kernel_dim {kernel_dim} - '
                         f' k_lipschitz {k_lipschitz} - '
                         f' norm_type {norm_type} - '
                         f' use_sp {use_sp}')
            logging.info(f'TRAINING | '
                         f' max_epochs {max_epochs} - '
                         f' patience {patience} - '
                         f' frequency {frequency} - '
                         f' batch_size {batch_size} - '
                         f' lr {lr} - '
                         f' loss {loss}')
            logging.info(f'MODEL PARAMETERS | '
                         f' clf_type {clf_type} - '
                         f' fisher_c {fisher_c} - '
                         f' kl_c {kl_c} - '
                         f' lamb1 {lamb1} -'
                         f' lamb2 {lamb2}')

            config_dict = OrderedDict(model_type=model_type, seed=seed, dataset_name=dataset_name, split=split,
                                      architecture=architecture, input_dims=input_dims, output_dim=output_dim,
                                      hidden_dims=hidden_dims, kernel_dim=kernel_dim, k_lipschitz=k_lipschitz,
                                      max_epochs=max_epochs, patience=patience, frequency=frequency,
                                      batch_size=batch_size, clf_type=clf_type, lr=lr, loss=loss, fisher_c=fisher_c,
                                      kl_c=kl_c, lamb1=lamb1, lamb2=lamb2, active_features=active_features,
                                      num_heads=num_heads, prior_lambdas=prior_lambdas, lambda_min=lambda_min, lambda_max=lambda_max,
                                      entropy_c=entropy_c, freeze_backbone=freeze_backbone, pretrained_backbone_name=pretrained_backbone_name,
                                      complete_frozen=complete_frozen,
                                      warmup_epochs=warmup_epochs, use_new_mixing_net=use_new_mixing_net,
                                      norm_type=norm_type, use_sp=use_sp, rb_c=rb_c,
                                      router_hidden_dims=router_hidden_dims)

            if use_wandb:
                run = wandb.init(project='M-EDL', reinit=True,
                                 group=f'{__file__}_{dataset_name}_{architecture}_{suffix}',
                                 name=f'{model_type}_{seed}_{loss}_lr{lr}_f{fisher_c}_{clf_type}')
                wandb.config.update(config_dict)

            filtered_config_dict = {'seed': seed,
                                    'architecture': architecture,
                                    'input_dims': input_dims,
                                    'output_dim': output_dim,
                                    'hidden_dims': hidden_dims,
                                    'kernel_dim': kernel_dim,
                                    'k_lipschitz': k_lipschitz,
                                    'batch_size': batch_size,
                                    'lr': lr,
                                    'loss': loss,
                                    'clf_type': clf_type,
                                    'fisher_c': fisher_c,
                                    'kl_c': kl_c,
                                    'lamb1': lamb1,
                                    'lamb2': lamb2,
                                    }
            if model_type == 'medlnet':
                filtered_config_dict['active_features'] = active_features
                filtered_config_dict['num_heads'] = num_heads
                filtered_config_dict['prior_lambdas'] = prior_lambdas
                filtered_config_dict['lambda_min'] = lambda_min
                filtered_config_dict['lambda_max'] = lambda_max
                filtered_config_dict['use_range_e'] = use_range_e

                filtered_config_dict['entropy_c'] = entropy_c
                filtered_config_dict['rb_c'] = rb_c
                filtered_config_dict['warmup_epochs'] = warmup_epochs
                filtered_config_dict['freeze_backbone'] = freeze_backbone
                filtered_config_dict['complete_frozen'] = complete_frozen
                filtered_config_dict['use_new_mixing_net'] = use_new_mixing_net
                filtered_config_dict['norm_type'] = norm_type
                filtered_config_dict['use_sp'] = use_sp
                filtered_config_dict['router_hidden_dims'] = router_hidden_dims
                filtered_config_dict['fusion_mode'] = fusion_mode

                if pretrained_backbone_name is not None:
                    filtered_config_dict['pretrained_backbone_path'] = (
                        _resolve_pretrained_backbone_path(
                            directory_model,
                            pretrained_backbone_name,
                            seed,
                            dataset_name,
                        )
                    )
                else:
                    filtered_config_dict['pretrained_backbone_path'] = None

            model = create_model[model_type](**filtered_config_dict)

            if torch.cuda.is_available():
                device_count = torch.cuda.device_count()
                if device_count > 1:
                    print(f"Multiple GPUs detected (n_gpus={device_count}), use all of them!")
                    model = torch.nn.DataParallel(model)
                    model = model.module

            # Construct clean filename
            if model_type == 'medlnet':
                feat_str = "".join(config_dict.get('active_features', []))
                lam_center = config_dict.get('lamb2', 'none')
                num_h = config_dict.get('num_heads', 'none')
                seed_val = config_dict.get('seed', 'none')
                mode = "frozen" if config_dict.get('freeze_backbone', False) else "scratch"
                norm_tag = f"_{norm_type}" if norm_type != 'bn' else ""
                sp_tag = "_sp" if use_sp else ""
                layer_tag = '' if not router_hidden_dims else '_layer' + '-'.join(str(x) for x in router_hidden_dims)
                full_config_name = f"{dataset_name}-{mode}-{feat_str}-{lam_center}-{num_h}heads{layer_tag}{norm_tag}{sp_tag}-rbc{rb_c}-{seed_val}"
                if fusion_mode != 'geometric_lambda':
                    full_config_name += f'-{fusion_mode}'
            else:
                full_config_name = f"{dataset_name}-baseline-{config_dict.get('lamb2', 'none')}-{seed}"

            model_path = model_dir + f'{seed}-{kl_c}'
            stat_dir = stat_dir_base + f'model-{full_config_name}'

            model.to(device)
            print("\n========== FREEZE CHECK: AFTER INITIALIZATION ==========")
            print("complete_frozen:", model.complete_frozen)
            print("sequential.training:", model.sequential.training)
            print("Backbone parameters trainable:", any(p.requires_grad for p in model.sequential.parameters()))
            print("Router parameters trainable:", any(p.requires_grad for p in model.router.parameters()))
            print("========================================================\n")

            # [CKPT] Checkpoint that is loaded for evaluation (selected via --ckpt).
            eval_ckpt_path = model_path + ckpt_suffix
            print(f"[CKPT] Evaluating checkpoint '{ckpt_tag}': {eval_ckpt_path}")

            if eval_cifar10c_only or eval_cifar10_noise_only:
                if not os.path.isfile(eval_ckpt_path):
                    raise FileNotFoundError(
                        f"Selected trained combo checkpoint not found: {eval_ckpt_path}. "
                        "Evaluation-only mode never starts training."
                    )
                checkpoint = torch.load(eval_ckpt_path, map_location=device)
                incompatibilities = _checkpoint_incompatibilities(
                    model, checkpoint, config_dict
                )
                if incompatibilities:
                    raise RuntimeError(
                        f"Selected trained combo checkpoint is incompatible: "
                        f"{'; '.join(incompatibilities[:5])}."
                    )
                model.load_state_dict(
                    migrate_state_dict(checkpoint['model_state_dict'])
                )
            else:
                Path(model_dir).mkdir(parents=True, exist_ok=True)
                start_epoch = 0
                best_val_acc = 0.0
                # [CKPT] Trackers for the two extra selection metrics.
                best_nll = float('inf')
                best_mean_ood_aupr = -float('inf')
                last_path = model_path + '_last'

                if os.path.exists(last_path):
                    print(f"Found checkpoint at {last_path}. Resuming...")
                    checkpoint = torch.load(last_path, map_location=device)
                    incompatibilities = _checkpoint_incompatibilities(
                        model, checkpoint, config_dict
                    )
                    if incompatibilities:
                        print(
                            f"[WARNING] Checkpoint at {last_path} is incompatible "
                            f"with this run ({'; '.join(incompatibilities[:5])}). "
                            "Starting training from scratch."
                        )
                    else:
                        model.load_state_dict(
                            migrate_state_dict(checkpoint['model_state_dict'])
                        )
                        if (
                            hasattr(model, 'optimizer')
                            and checkpoint.get('optimizer_state_dict') is not None
                        ):
                            model.optimizer.load_state_dict(
                                checkpoint['optimizer_state_dict']
                            )

                        loaded_epoch = checkpoint.get('epoch', 0)
                        best_val_acc = checkpoint.get('best_val_acc', 0.0)
                        # [CKPT] Older checkpoints do not have these keys.
                        best_nll = checkpoint.get('best_nll', float('inf'))
                        best_mean_ood_aupr = checkpoint.get(
                            'best_mean_ood_aupr', -float('inf')
                        )

                        if loaded_epoch >= max_epochs - 1:
                            print(
                                f"Training already completed up to epoch "
                                f"{loaded_epoch}. Skipping train()."
                            )
                            start_epoch = max_epochs
                        else:
                            start_epoch = loaded_epoch + 1
                            print(f"Resuming training from epoch {start_epoch}")

                if start_epoch < max_epochs:
                    if model_type == 'medlnet' and config_dict.get('norm_type') == 'fixed':
                        model.precompute_fixed_standardization(train_loader, device)

                    # [CKPT] Validation OOD loaders used for best_ood_aupr selection.
                    val_ood_loaders = {}
                    if loss not in ('MSE-softmax', 'CE-softmax'):
                        if val_ood_is_fallback:
                            print(
                                "[WARNING] 'val_ood_dataset_names' is not set; "
                                "best_ood_aupr selection falls back to the reported "
                                f"OOD sets {val_ood_dataset_names}. This leaks test "
                                "OOD data into checkpoint selection. Set "
                                "'val_ood_dataset_names' to held-out OOD data."
                            )
                        for val_ood_name in val_ood_dataset_names:
                            _, _, val_ood_loader, _, _ = get_dataset(
                                val_ood_name,
                                batch_size=batch_size,
                                split=split,
                                seed=seed,
                                id_dataset=dataset_name,
                                use_legacy_aug=False,
                            )
                            val_ood_loaders[val_ood_name] = val_ood_loader

                    # Backbone-only baseline before the router has trained at all.
                    if start_epoch == 0:
                        for split_name, loader in (('train', train_loader), ('val', val_loader),
                                                   ('val (repeat)', val_loader), ('test', test_loader)):
                            b_acc, b_nll = _eval_backbone(model, loader, device, lamb2, output_dim)
                            print(f"[BACKBONE BASELINE] {split_name}: acc={b_acc * 100:.2f}% "
                                  f"NLL={b_nll:.4f} (lambda={lamb2})")
                        if val_ood_loaders:
                            # UM = uncertainty mass, scored with the repo's own metric code so the
                            # positive class / conventions match the training logs and result tables.
                            id_alpha_bb = _backbone_alpha(model, val_loader, device, 1.0)
                            um_aupr = []
                            for ood_name, ood_loader in val_ood_loaders.items():
                                ood_alpha_bb = _backbone_alpha(model, ood_loader, device, 1.0)
                                bb_aupr, bb_auroc, _, _ = our_anomaly_detection(
                                alpha=id_alpha_bb,
                                ood_alpha=ood_alpha_bb,
                                uncertainty_type='vacuity',
                                save_path=None,
                                return_scores=True,
                                lamb2=1.0,
                                )
                                um_aupr.append(bb_aupr * 100)
                                print(f"[BACKBONE BASELINE] val ID vs {ood_name} (UM): "
                                      f"AUPR={bb_aupr * 100:.2f}% AUROC={bb_auroc * 100:.2f}%")
                            print(f"[BACKBONE BASELINE] val mean OOD AUPR (UM): {np.mean(um_aupr):.3f}%")

                    train(model, train_loader, val_loader, max_epochs=max_epochs, frequency=frequency, patience=patience,
                          model_path=model_path, full_config_dict=config_dict, use_wandb=use_wandb, device=device,
                          output_dim=output_dim, start_epoch=start_epoch, best_val_acc=best_val_acc,
                          best_nll=best_nll, best_mean_ood_aupr=best_mean_ood_aupr,
                          val_ood_loaders=val_ood_loaders, noise_epsilon=noise_epsilon)

                if os.path.isfile(eval_ckpt_path):
                    best_checkpoint = torch.load(eval_ckpt_path, map_location=device)
                    incompatibilities = _checkpoint_incompatibilities(
                        model, best_checkpoint, config_dict
                    )
                    if incompatibilities:
                        print(
                            f"[WARNING] Checkpoint at {eval_ckpt_path} is "
                            f"incompatible ({'; '.join(incompatibilities[:5])}); "
                            "using the current model weights instead."
                        )
                    else:
                        model.load_state_dict(migrate_state_dict(
                            best_checkpoint['model_state_dict']
                        ))
                else:
                    raise FileNotFoundError(
                        f"Checkpoint '{ckpt_tag}' not found after training: {eval_ckpt_path}. "
                        "(best_ood_aupr is only written when validation OOD loaders "
                        "exist and the loss is not a softmax loss.)"
                    )

        # Compare predictions over the ENTIRE validation set after the selected
        # checkpoint has been loaded. Geometric fusion preserves the evidence
        # argmax mathematically, though low-magnitude evidence can be rounded away
        # in the returned float32 alpha values.
        if model_type == 'medlnet':
            consistency = compute_prediction_consistency(
                model=model,
                loader=val_loader,
                num_classes=output_dim,
                epoch=max_epochs,
                device=device,
            )
            if (
                model.fusion_mode != 'geometric_lambda'
                and consistency['evidence_alpha_mismatch'] != 0
            ):
                print(
                    "[WARNING] Evidence and alpha predictions differ. "
                    "Check whether the prior is truly class-uniform and whether "
                    "the alpha output's first K columns are the class parameters."
                )
            if consistency['evidence_hard_mismatch'] != 0:
                print(
                    "[WARNING] MEDL hard predictions differ from backbone evidence "
                    "predictions. Inspect the hard-output branch."
                )

        ## Test model
        model.to(device)
        model.eval()

        mc_dropout = False
        mc_iter = 100

        with torch.no_grad():
            evidence_distributions = []
            if evidence_stats:
                train_evidence = _collect_total_evidence(
                    model, train_loader, device
                )
                evidence_distributions.append(
                    (dataset_name, 'train', train_evidence, output_dim, lamb2)
                )

            if loss == 'MSE-softmax' or loss == 'CE-softmax':
                return_softmax = True
                metric_list = ['max_alpha']
            else:
                return_softmax = False
                metric_list = ['max_prob', 'max_alpha', 'alpha0', 'vacuity',
                               'standard_um', 'differential_entropy',
                               'mutual_information']
                if model_type in {'menet', 'ablation', 'medlnet'}:
                    metric_list.append('max_modified_prob')
                if model_type == 'medlnet':
                    metric_list.extend([
                        'u1_mag', 'u2_log', 'u3', 'u_weight',
                        'Routing_dispersion', 'disagreement', 'final_lambda', 'u_fused',
                    ])
                    if fuse_uncertainty and fuse_uncertainty != 'u_fused':
                        metric_list.append(fuse_uncertainty)

            id_Y_all, id_X_all, id_alpha_pred_all = \
                compute_X_Y_alpha(model, test_loader, device, return_softmax=return_softmax,
                                  mc_dropout=mc_dropout, mc_iter=mc_iter, epoch=max_epochs, max_epochs=max_epochs)
            id_router = None
            id_pi_reference = None
            if model_type == 'medlnet':
                _, _, _, id_router = compute_X_Y_alpha(
                    model, test_loader, device, return_softmax=False, epoch=max_epochs,
                    max_epochs=max_epochs, return_router=True)
                _, _, _, val_router = compute_X_Y_alpha(
                    model, val_loader, device, return_softmax=False, epoch=max_epochs,
                    max_epochs=max_epochs, return_router=True)
                id_pi_reference = val_router['pi'].mean(dim=0)
                if evidence_stats:
                    id_components = getattr(test_loader.dataset, 'datasets', None)
                    if dataset_name == 'DMNIST':
                        if not id_components or len(id_components) != 2:
                            raise RuntimeError(
                                "DMNIST evidence histograms require DirtyMNIST to "
                                "expose MNIST and AMNIST as two component datasets."
                            )
                        for component_name, component in zip(
                            ('MNIST', 'AMNIST'), id_components
                        ):
                            component_loader = torch.utils.data.DataLoader(
                                component,
                                batch_size=batch_size,
                                shuffle=False,
                                num_workers=0,
                            )
                            component_evidence = _collect_total_evidence(
                                model, component_loader, device
                            )
                            evidence_distributions.append((
                                component_name,
                                'ID_test',
                                component_evidence,
                                output_dim,
                                lamb2,
                            ))
                    else:
                        evidence_distributions.append((
                            dataset_name, 'ID_test', id_router['E'].numpy(),
                            output_dim, lamb2,
                        ))

            if eval_cifar10c_only:
                _evaluate_cifar10c(
                    model=model,
                    id_alpha=id_alpha_pred_all,
                    id_router=id_router,
                    id_pi_reference=id_pi_reference,
                    metric_list=metric_list,
                    batch_size=batch_size,
                    split=split,
                    seed=seed,
                    lamb1=lamb1,
                    lamb2=lamb2,
                    max_epochs=max_epochs,
                    noise_epsilon=noise_epsilon,
                    device=device,
                    results_dir=results_dir,
                    config_id=config_id,
                )
                if use_wandb:
                    run.finish()
                continue
            if eval_cifar10_noise_only:
                _evaluate_cifar10_noise(
                    model=model,
                    id_alpha=id_alpha_pred_all,
                    id_router=id_router,
                    id_pi_reference=id_pi_reference,
                    metric_list=metric_list,
                    test_loader=test_loader,
                    seed=seed,
                    lamb1=lamb1,
                    lamb2=lamb2,
                    max_epochs=max_epochs,
                    device=device,
                    results_dir=results_dir,
                    config_id=config_id,
                )
                if use_wandb:
                    run.finish()
                continue

            # Save metrics
            metrics = {}
            scores = {}
            ood_scores = {}
            if model_type == 'medlnet':
                metrics['id_accuracy'] = compute_hard_accuracy(
                    model,
                    test_loader,
                    device,
                    epoch=max_epochs,
                    max_epochs=max_epochs,
                )
            else:
                metrics['id_accuracy'] = accuracy(
                    Y=id_Y_all,
                    alpha=id_alpha_pred_all,
                ).tolist()

            for name in metric_list:
                abb_name = name2abbrv.get(name, name)
                save_path = None
                if store_stat:
                    save_path = f'{stat_dir}/{config_id}_id_{abb_name}.csv'
                    Path(stat_dir).mkdir(parents=True, exist_ok=True)

                if model_type == 'evnet' or model_type == 'duq':
                    aupr, auroc, score = confidence(Y=id_Y_all, alpha=id_alpha_pred_all, uncertainty_type=name,
                                                    save_path=save_path, return_scores=True)
                elif model_type == 'menet' or model_type == 'ablation' or model_type == 'medlnet':
                    aupr, auroc, score = our_confidence(Y=id_Y_all, alpha=id_alpha_pred_all, uncertainty_type=name,
                                                        save_path=save_path, return_scores=True, router=id_router,
                                                        id_pi_reference=id_pi_reference,
                                                        lamb1=lamb1, lamb2=lamb2)
                else:
                    raise NotImplementedError
                metrics[f'id_{abb_name}_apr'], metrics[f'id_{abb_name}_auroc'] = aupr * 100, auroc * 100
                scores[f'{abb_name}'] = score

            ood_dataset_loaders = {}
            csv_file = f'{results_dir}/{config_id}.csv'
            for ood_dataset_name in ood_dataset_names:
                config_dict['ood_dataset_name'] = ood_dataset_name

                ood_result_exists = is_ood_result_done(
                    csv_file, seed, ood_dataset_name, metric_list
                )
                if ood_result_exists:
                    print(f"[SKIP] OOD eval for seed={seed}, ood={ood_dataset_name} already in {csv_file}")

                _, _, ood_test_loader, _, _ = get_dataset(
                    ood_dataset_name,
                    batch_size=batch_size,
                    split=split,
                    seed=seed,
                    id_dataset=dataset_name,
                    use_legacy_aug=False,
                )
                ood_dataset_loaders[ood_dataset_name] = ood_test_loader

                ood_Y_all, ood_X_all, ood_alpha_pred_all = compute_X_Y_alpha(
                    model, ood_test_loader, device, noise_epsilon=noise_epsilon, return_softmax=return_softmax,
                    mc_dropout=mc_dropout, mc_iter=mc_iter, epoch=max_epochs, max_epochs=max_epochs)
                ood_router = None
                if model_type == 'medlnet':
                    _, _, _, ood_router = compute_X_Y_alpha(
                        model, ood_test_loader, device, noise_epsilon=noise_epsilon,
                        return_softmax=False, epoch=max_epochs, max_epochs=max_epochs,
                        return_router=True)
                    if evidence_stats:
                        evidence_distributions.append((
                            ood_dataset_name, 'OOD_test', ood_router['E'].numpy(),
                            output_dim, lamb2,
                        ))

                    # Cache and plot router uncertainty channels.  This is deliberately
                    # called here (once per ID/OOD pair and seed) so custom OR fusion
                    # metrics are plotted alongside the standard router diagnostics.
                    try:
                        fuse_channels = (
                            fuse_uncertainty[3:].split('_')
                            if fuse_uncertainty and fuse_uncertainty.startswith('OR_')
                            else None
                        )
                        id_signals = router_u_channels(
                            id_router, id_pi_reference=id_pi_reference,
                            fuse_channels=fuse_channels,
                        )
                        ood_signals = router_u_channels(
                            ood_router, id_pi_reference=id_pi_reference,
                            fuse_channels=fuse_channels,
                        )
                        id_signals['expert_weights'] = (
                            id_router['pi'].detach().cpu().numpy()
                        )
                        ood_signals['expert_weights'] = (
                            ood_router['pi'].detach().cpu().numpy()
                        )
                        plot_utils.plot_router_signal_suite(
                            id_signals, ood_signals, dataset_name, ood_dataset_name,
                            config_id, results_dir, seed,
                        )
                    except Exception as exc:
                        logging.warning(f"Router-signal plotting skipped: {exc}")

                if model_type != 'medlnet':
                    if id_alpha_pred_all.shape[-1] in [22, 112]:
                        id_pi = id_alpha_pred_all[:, -11:].mean(dim=0).cpu().numpy()
                        ood_pi = ood_alpha_pred_all[:, -11:].mean(dim=0).cpu().numpy()
                        plot_utils.plot_expert_weights(
                            id_pi, ood_pi, dataset_name, ood_dataset_name,
                            full_config_name, results_dir,
                        )

                        id_lam = id_alpha_pred_all[:, -12].cpu().numpy()
                        ood_lam = ood_alpha_pred_all[:, -12].cpu().numpy()
                        plot_utils.plot_lambda_distribution(
                            id_lam, ood_lam, dataset_name, ood_dataset_name,
                            full_config_name, results_dir,
                        )
                    elif id_alpha_pred_all.shape[-1] in [11, 101]:
                        id_lam = id_alpha_pred_all[:, -1].cpu().numpy()
                        ood_lam = ood_alpha_pred_all[:, -1].cpu().numpy()
                        plot_utils.plot_lambda_distribution(
                            id_lam, ood_lam, dataset_name, ood_dataset_name,
                            full_config_name, results_dir,
                        )

                if ood_dataset_name == dataset_name and noise_epsilon != 0:
                    metrics['ood_accuracy'] = accuracy(Y=ood_Y_all, alpha=ood_alpha_pred_all).tolist()

                for name in metric_list:
                    abb_name = name2abbrv.get(name, name)
                    save_path = None
                    if store_stat:
                        save_path = f'{stat_dir}/{config_id}_ood_{abb_name}.csv'
                    if model_type == 'evnet' or model_type == 'duq':
                        aupr, auroc, _, ood_score = anomaly_detection(alpha=id_alpha_pred_all, ood_alpha=ood_alpha_pred_all,
                                                                      uncertainty_type=name, save_path=save_path, return_scores=True)
                    elif model_type == 'menet' or model_type == 'ablation' or model_type == 'medlnet':
                        aupr, auroc, scores, ood_score = our_anomaly_detection(alpha=id_alpha_pred_all, ood_alpha=ood_alpha_pred_all,
                                                                          uncertainty_type=name, save_path=save_path, return_scores=True,
                                                                          router=id_router, ood_router=ood_router,
                                                                          id_pi_reference=id_pi_reference,
                                                                          lamb1=lamb1, lamb2=lamb2)

                        if name == 'vacuity':
                            id_u = -scores
                            ood_u = -ood_score
                            if model_type == 'medlnet':
                                plot_utils.plot_seeded_router_distribution(
                                    id_u,
                                    ood_u,
                                    dataset_name,
                                    ood_dataset_name,
                                    config_id,
                                    results_dir,
                                    seed,
                                    key='metric_vacuity',
                                    xlabel=r'Vacuity Score',
                                    title='Vacuity Distribution',
                                    filename_stem='metric_vacuity',
                                    prefer_log=True,
                                )
                            else:
                                plot_utils.plot_vacuity_distribution(
                                    id_u,
                                    ood_u,
                                    dataset_name,
                                    ood_dataset_name,
                                    full_config_name,
                                    results_dir,
                                )
                    else:
                        raise NotImplementedError
                    metrics[f'ood_{abb_name}_apr'], metrics[f'ood_{abb_name}_auroc'] = aupr * 100, auroc * 100
                    ood_scores[f'{abb_name}'] = ood_score

                print("Metrics: ")
                pprint(metrics)

                if use_wandb:
                    data_df = pd.DataFrame(data=[metrics])
                    wandb_table = wandb.Table(dataframe=data_df)
                    wandb.log({'{}'.format(ood_dataset_name): wandb_table})

                if store_results and not ood_result_exists:
                    row_dict = config_dict.copy()
                    for k, v in config_dict.items():
                        if isinstance(v, list):
                            row_dict[k] = str(v)

                    # [CKPT] Record which checkpoint produced these numbers.
                    row_dict['ckpt_tag'] = ckpt_tag

                    row_dict.update(metrics)
                    Path(results_dir).mkdir(parents=True, exist_ok=True)
                    if os.path.isfile(csv_file):
                        updated_df = pd.read_csv(csv_file)
                        row_mask = (
                            (updated_df['seed'] == seed)
                            & (updated_df['ood_dataset_name'] == ood_dataset_name)
                        )
                        if row_mask.any():
                            row_index = updated_df.index[row_mask][-1]
                            for key, value in row_dict.items():
                                if key not in updated_df.columns:
                                    updated_df[key] = pd.NA
                                updated_df.at[row_index, key] = value
                            updated_df.to_csv(csv_file, index=False)
                        else:
                            data_writer = DataWriter(dump_period=1)
                            data_writer.add(row_dict, csv_file)
                    else:
                        data_writer = DataWriter(dump_period=1)
                        data_writer.add(row_dict, csv_file)

            if evaluate_cifar10c:
                _evaluate_cifar10c(
                    model=model,
                    id_alpha=id_alpha_pred_all,
                    id_router=id_router,
                    id_pi_reference=id_pi_reference,
                    metric_list=metric_list,
                    batch_size=batch_size,
                    split=split,
                    seed=seed,
                    lamb1=lamb1,  # [CKPT] bug fix: lamb1 is a required argument
                    lamb2=lamb2,
                    max_epochs=max_epochs,
                    noise_epsilon=noise_epsilon,
                    device=device,
                    results_dir=results_dir,
                    config_id=config_id,
                )

            if evidence_stats:
                _save_evidence_report(
                    evidence_distributions, results_dir, seed, config_id
                )

        if use_wandb:
            run.finish()

    return


if __name__ == '__main__':
    import argparse
    my_parser = argparse.ArgumentParser()
    my_parser.add_argument('--configid', action='store', type=str, required=True)
    my_parser.add_argument(
        '--eval',
        choices=['cifar10-c', 'cifar10-noise'],
        default=None,
        help='Run an evaluation-only pass on CIFAR-10-C or Gaussian-noise CIFAR-10.',
    )
    my_parser.add_argument(
        '--ckpt',
        choices=sorted(CKPT_SUFFIXES),
        default='best',
        help="Checkpoint to evaluate: best (val acc), best_nll, best_ood_aupr, or last.",
    )
    my_parser.add_argument(
        '--seeds',
        type=int,
        nargs='+',
        default=None,
        help='Optional seed subset to evaluate from the saved training config.',
    )
    my_parser.add_argument('--suffix', type=str, default='debug', required=False)
    my_parser.add_argument('--norm_type', type=str, default=None, choices=['bn', 'ln', 'none', 'fixed'])
    my_parser.add_argument('--use_sp', action='store_true', help="Use spectral norm in router linears")
    my_parser.add_argument('--cap', type=float, default=None, help="Maximum weight cap for mixing network")
    my_parser.add_argument('--lr', type=float, default=None, help="Learning rate override")
    my_parser.add_argument('--max_epochs', type=int, default=None, help="Maximum epochs override")
    my_parser.add_argument('--d', type=float, default=None, help="Lambda distribution exponent (lamb_d_exp) override")
    my_parser.add_argument('--n', type=int, default=None, help="Number of heads override")
    my_parser.add_argument('--layer', type=str, default=None,
                           help="Override router hidden widths saved in the config, e.g. 24-64-64")
    my_parser.add_argument('--fuse_uncertainty', type=str, default=None,
                           help="Comma-separated router channels to fuse with Noisy-OR, e.g. u1,u2,u3")
    my_parser.add_argument(
        '--fusion-mode',
        choices=['geometric_lambda', 'arithmetic_opinion'],
        default=None,
        help='MEDL head fusion for training and evaluation (default: geometric_lambda).',
    )
    my_parser.add_argument(
        '--evidence-stats',
        action='store_true',
        help='Print and save train, ID-test, and OOD-test backbone evidence statistics.',
    )
    my_parser.add_argument('--entropy_c', type=float, default=None, help="Entropy loss coefficient override")
    my_parser.add_argument(
        '--loss', type=str, default=None,
        choices=['Re-EDL', 'Re-EDL+KL', 'I-Re-EDL', 'FIM-Re-EDL', 'IEDL', 'EDL', 'CE',
                 'MSE-softmax', 'CE-softmax'],
        help='Weighting-net loss override; I-Re-EDL/FIM-Re-EDL is FIM-MSE without variance/KL.',
    )

    args = my_parser.parse_args()
    args_configid = args.configid
    args_suffix = args.suffix

    if '/' in args_configid:
        args_configid_split = args_configid.split('/')
        my_config_id = args_configid_split[-1]
        config_tree = '/'.join(args_configid_split[:-1])
    else:
        my_config_id = args_configid
        config_tree = ''

    PROJPATH = os.getcwd()
    cfg_dir = f'{PROJPATH}/configs'
    os.makedirs(cfg_dir, exist_ok=True)
    cfg_path = f'{PROJPATH}/configs/{config_tree}/{my_config_id}.json'
    logging.info(f'Reading Configuration from {cfg_path}')

    with open(cfg_path) as f:
        proced_config_dict = json.load(f)

    proced_config_dict['config_id'] = my_config_id
    proced_config_dict['suffix'] = args_suffix
    proced_config_dict['ckpt_tag'] = args.ckpt  # [CKPT]
    if args.seeds is not None:
        configured_seeds = proced_config_dict.get('seeds', [])
        missing_seeds = set(args.seeds) - set(configured_seeds)
        if missing_seeds:
            raise ValueError(
                f"Requested eval seeds {sorted(missing_seeds)} are absent "
                "from the saved config."
            )
        proced_config_dict['seeds'] = args.seeds
    if args.fusion_mode is not None:
        proced_config_dict['fusion_mode'] = args.fusion_mode

    # Optional CLI Overrides
    if args.norm_type is not None:
        proced_config_dict['norm_type'] = args.norm_type
    if args.use_sp:
        proced_config_dict['use_sp'] = True
    if args.cap is not None:
        proced_config_dict['max_weight_cap'] = args.cap
    if args.lr is not None:
        proced_config_dict['lr'] = [args.lr]
    if args.max_epochs is not None:
        proced_config_dict['max_epochs'] = args.max_epochs
    if args.d is not None:
        proced_config_dict['lamb_d_exp'] = args.d
    if args.n is not None:
        proced_config_dict['num_heads'] = args.n
    if args.layer is not None:
        widths = [int(x) for x in args.layer.split('-') if x.strip()]
        if not widths or any(x <= 0 for x in widths):
            raise ValueError(f"Invalid --layer '{args.layer}'. Use positive widths such as 24-64-64.")
        proced_config_dict['router_hidden_dims'] = widths
    fuse_uncertainty = None
    if args.fuse_uncertainty is not None:
        requested = [x.strip() for x in args.fuse_uncertainty.split(',') if x.strip()]
        allowed = {'u1', 'u2', 'u3', 'disagreement'}
        if not requested or any(x not in allowed for x in requested) or len(set(requested)) != len(requested):
            raise ValueError(
                f"Invalid --fuse_uncertainty '{args.fuse_uncertainty}'. "
                f"Use subsets of u1,u2,u3,disagreement."
            )
        # Runtime-only. Do not write this into proced_config_dict / JSON.
        fuse_uncertainty = 'OR_' + '_'.join(requested)
    if args.entropy_c is not None:
        proced_config_dict['entropy_c'] = args.entropy_c
    if args.loss is not None:
        proced_config_dict['loss'] = args.loss
    if args.evidence_stats:
        proced_config_dict['evidence_stats'] = True

    model_type = proced_config_dict.get('model_type', '')
    if model_type == 'menet':
        mode_folder = 'baseline'
    elif proced_config_dict.get('complete_frozen', True):
        router_hidden_dims = proced_config_dict.get('router_hidden_dims', None)
        mode_folder = (
            'frozen_approach_' + '-'.join(str(x) for x in router_hidden_dims)
            if router_hidden_dims else 'frozen_approach'
        )
    elif proced_config_dict.get('warmup_epochs', 0) > 0:
        mode_folder = 'warmup_training'
    else:
        mode_folder = 'scratch_training'

    # Save to saved_models_medl/ directory for M-EDL runs!
    # Use full path so each dataset tag gets its own subdirectory.
    full_config_path = f'{config_tree}/{my_config_id}' if config_tree else my_config_id
    fusion_mode = proced_config_dict.get('fusion_mode', 'geometric_lambda')
    if fusion_mode != 'geometric_lambda' and not my_config_id.endswith(f'_{fusion_mode}'):
        full_config_path += f'_{fusion_mode}'

    # [CKPT] model_dir is shared by all checkpoints; results go to a tagged
    # directory so evaluations of different checkpoints never overwrite each other.
    ckpt_dir_tag = '' if args.ckpt == 'best' else f'_{args.ckpt}'
    proced_config_dict['model_dir'] = f'{PROJPATH}/saved_models_medl/{mode_folder}/{full_config_path}/'
    proced_config_dict['results_dir'] = f'{PROJPATH}/saved_models_medl/{mode_folder}/{full_config_path}{ckpt_dir_tag}/'
    if args.eval == 'cifar10-c':
        proced_config_dict['evaluate_cifar10c'] = True
        proced_config_dict['_eval_cifar10c_only'] = True
        proced_config_dict['results_dir'] = (
            f'{PROJPATH}/saved_models_medl/{mode_folder}/cifar10-c/'
            f'{config_tree}/{my_config_id}{ckpt_dir_tag}/'
        )
    elif args.eval == 'cifar10-noise':
        proced_config_dict['evaluate_cifar10_noise'] = True
        proced_config_dict['_eval_cifar10_noise_only'] = True
        proced_config_dict['results_dir'] = (
            f'{PROJPATH}/saved_models_medl/{mode_folder}/cifar10-noise/'
            f'{config_tree}/{my_config_id}{ckpt_dir_tag}/'
        )
    stat_tag = f'{fusion_mode}_' if fusion_mode != 'geometric_lambda' else ''
    proced_config_dict['stat_dir'] = f'{PROJPATH}/results_medl/{config_tree}_{stat_tag}stat{ckpt_dir_tag}/'

    main(proced_config_dict, fuse_uncertainty=fuse_uncertainty)