import os
import json
import argparse
import subprocess
import sys
import pandas as pd
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent

# [CKPT] Which saved checkpoint to evaluate -> file suffix next to `{seed}-{kl}`.
# Must stay in sync with CKPT_SUFFIXES in main_medl.py.
CKPT_SUFFIXES = {
    'best': '_best',                    # best validation accuracy
    'best_nll': '_best_nll',            # lowest validation NLL
    'best_ood_aupr': '_best_ood_aupr',  # highest mean validation OOD AUPR
    'last': '_last',                    # last trained epoch
}


def _sample_metadata_from_csv(csv_path, sample_id):
    sample_stats = pd.read_csv(csv_path)
    if 'sample_id' not in sample_stats.columns:
        raise ValueError(f"CSV has no 'sample_id' column: {csv_path}")
    if 'gt_id' not in sample_stats.columns:
        raise ValueError(f"CSV has no 'gt_id' column: {csv_path}")
    sample_ids = pd.to_numeric(sample_stats['sample_id'], errors='raise')
    if sample_ids.duplicated().any():
        raise ValueError(f"CSV contains duplicate sample IDs: {csv_path}")
    matches = sample_stats.loc[sample_ids == sample_id]
    if matches.empty:
        valid_ids = sample_ids.dropna()
        if valid_ids.empty:
            raise ValueError(f"CSV contains no sample IDs: {csv_path}")
        raise ValueError(
            f'Sample ID {sample_id} is not in {csv_path}; available IDs range '
            f'from {int(valid_ids.min())} to {int(valid_ids.max())}.'
        )
    return matches.iloc[0]


def _cifar10_data_dir_candidates(data_dir=None):
    if data_dir is not None:
        return [Path(data_dir).expanduser().resolve()]

    return list(dict.fromkeys(
        path.resolve()
        for path in (
            CODE_DIR / 'data',
            CODE_DIR.parent.parent / 'Re-EDL-fresh' / 'code_classical' / 'data',
            CODE_DIR.parent.parent / 'Re-EDL-fresh' / 'data',
        )
    ))


def _load_cifar10_test_dataset(data_dir, transform):
    import torchvision.datasets as tvd

    candidates = _cifar10_data_dir_candidates(data_dir)
    expected_files = (
        'cifar-10-batches-py/data_batch_1',
        'cifar-10-batches-py/data_batch_2',
        'cifar-10-batches-py/data_batch_3',
        'cifar-10-batches-py/data_batch_4',
        'cifar-10-batches-py/data_batch_5',
        'cifar-10-batches-py/test_batch',
    )
    checked_roots = []
    for root in candidates:
        checked_roots.append(str(root))
        if not all((root / relative_path).is_file() for relative_path in expected_files):
            continue
        try:
            return tvd.CIFAR10(
                root=str(root),
                train=False,
                download=False,
                transform=transform,
            )
        except RuntimeError as error:
            raise RuntimeError(
                f'CIFAR-10 files were found in {root}, but torchvision '
                f'reported them as invalid: {error}'
            ) from error

    raise FileNotFoundError(
        'Could not find an extracted CIFAR-10 Python dataset. Checked: '
        + '; '.join(checked_roots)
        + '. Expected cifar-10-batches-py/data_batch_1 through data_batch_5 '
        'and cifar-10-batches-py/test_batch. Set --data-dir to the directory '
        'that contains cifar-10-batches-py. No download was attempted.'
    )


def _build_medlnet_for_sample(config, device):
    from models.MEDLNet import MEDLNet

    return MEDLNet(
        input_dims=config['input_dims'],
        output_dim=config['output_dim'],
        hidden_dims=config.get('hidden_dims', [64, 64, 64]),
        kernel_dim=config.get('kernel_dim'),
        architecture=config['architecture'],
        k_lipschitz=config.get('k_lipschitz'),
        batch_size=config.get('batch_size', 64),
        lr=config.get('lr', 1e-3),
        loss=config.get('loss', 'Re-EDL'),
        clf_type=config.get('clf_type', 'softplus'),
        fisher_c=config.get('fisher_c', 0.0),
        kl_c=config.get('kl_c', 0.0),
        lamb1=config.get('lamb1', 1.0),
        lamb2=config.get('lamb2', 0.7),
        seed=config.get('seed', 1000),
        num_heads=config.get('num_heads', 11),
        prior_lambdas=config.get('prior_lambdas'),
        lambda_min=config.get('lambda_min', 0.01),
        lambda_max=config.get('lambda_max', 10.0),
        active_features=config.get('active_features'),
        freeze_backbone=config.get('freeze_backbone', True),
        entropy_c=config.get('entropy_c', 0.0),
        warmup_epochs=config.get('warmup_epochs', 0),
        use_new_mixing_net=config.get('use_new_mixing_net'),
        norm_type=config.get('norm_type', 'bn'),
        use_sp=config.get('use_sp', False),
        use_range_e=config.get('use_range_e', False),
        p_drop=config.get('p_drop'),
        rb_c=config.get('rb_c', 0.0),
        router_hidden_dims=config.get('router_hidden_dims'),
        fusion_mode=config.get('fusion_mode', 'geometric_lambda'),
    ).to(device)


def _compute_sample_dissonance(evidence):
    evidence = [float(value) for value in evidence]
    belief = [value / max(sum(evidence), 1e-12) for value in evidence]
    dissonance = 0.0
    for class_index, belief_i in enumerate(belief):
        if belief_i < 1e-8:
            continue
        balance_sum = 0.0
        for other_index, belief_j in enumerate(belief):
            if other_index == class_index or belief_j < 1e-8:
                continue
            balance = 1.0 - abs(belief_i - belief_j) / (
                belief_i + belief_j + 1e-12
            )
            balance_sum += belief_j * balance
        dissonance += belief_i * balance_sum
    return dissonance


def evaluate_medl_sample(
    sample_id,
    seeds,
    kl_values,
    checkpoint_dir,
    sample_stats_csv=None,
    data_dir=None,
    ckpt_suffix='_best',  # [CKPT]
):
    import torch
    import torchvision.transforms as tvt

    sample_metadata = None
    if sample_stats_csv is not None:
        sample_stats_csv = Path(sample_stats_csv).expanduser().resolve()
        if not sample_stats_csv.is_file():
            raise FileNotFoundError(
                f'Sample statistics CSV not found: {sample_stats_csv}'
            )
        sample_metadata = _sample_metadata_from_csv(sample_stats_csv, sample_id)
    dataset = _load_cifar10_test_dataset(
        data_dir,
        tvt.Compose([
            tvt.ToTensor(),
            tvt.Normalize(
                (0.4914, 0.4822, 0.4465),
                (0.247, 0.243, 0.261),
            ),
        ]),
    )
    if sample_id >= len(dataset):
        raise ValueError(
            f'Sample ID {sample_id} exceeds the CIFAR-10 test-set size '
            f'({len(dataset)}).'
        )
    image, target = dataset[sample_id]
    if sample_metadata is not None:
        csv_target = int(sample_metadata['gt_id'])
        if int(target) != csv_target:
            raise ValueError(
                f'Sample ID {sample_id} target mismatch: CSV says {csv_target}, '
                f'CIFAR-10 test set says {int(target)}.'
            )

    class_names = dataset.classes
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_tensor = image.unsqueeze(0).to(device)
    checkpoint_dir = Path(checkpoint_dir)

    print(
        f'Evaluating CIFAR-10 test sample_id={sample_id} '
        f"(ground truth: {class_names[int(target)]})"
    )
    for seed in seeds:
        for kl_value in kl_values:
            checkpoint_path = checkpoint_dir / f'{seed}-{kl_value}{ckpt_suffix}'
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f'Trained M-EDL checkpoint not found: {checkpoint_path}'
                )
            checkpoint = torch.load(
                checkpoint_path, map_location='cpu', weights_only=True
            )
            model_config = checkpoint.get('model_config_dict')
            if not isinstance(model_config, dict):
                raise KeyError(
                    f'Checkpoint has no model_config_dict: {checkpoint_path}'
                )
            if model_config.get('dataset_name') != 'CIFAR10':
                raise ValueError(
                    f"Checkpoint is for {model_config.get('dataset_name')!r}, "
                    'not CIFAR10.'
                )

            model = _build_medlnet_for_sample(model_config, device)
            state_dict = checkpoint.get('model_state_dict')
            if state_dict is None:
                raise KeyError(
                    f'Checkpoint has no model_state_dict: {checkpoint_path}'
                )
            if any(key.startswith('mixing_net.') for key in state_dict):
                state_dict = {
                    key.replace('mixing_net.', 'router.', 1): value
                    for key, value in state_dict.items()
                }
            model.load_state_dict(state_dict)
            model.eval()

            with torch.inference_mode():
                alpha_output = model(input_tensor, return_output='alpha')[0]
            num_classes = int(model_config['output_dim'])
            alpha = alpha_output[:num_classes]
            lambda_fused = float(alpha_output[num_classes].item())
            evidence = (alpha - lambda_fused).clamp_min(0.0)
            evidence_np = evidence.detach().cpu().numpy()
            evidence_mass = float(evidence.sum().item())
            vacuity = (
                num_classes * lambda_fused
                / (evidence_mass + num_classes * lambda_fused)
            )
            dissonance = _compute_sample_dissonance(evidence_np)
            probabilities = alpha / alpha.sum()
            prediction = int(probabilities.argmax().item())

            print(f'\nSeed {seed} (kl_c={kl_value}, checkpoint{ckpt_suffix}):')
            print(
                '  e (class evidence): ['
                + ', '.join(
                    f'{name}={float(value):.6f}'
                    for name, value in zip(
                        class_names, evidence.detach().cpu().tolist()
                    )
                )
                + ']'
            )
            print(f'  E (total evidence): {evidence_mass:.6f}')
            print(f'  1. Dissonance : {dissonance:.6f}')
            print(f'  2. Vacuity    : {vacuity:.6f}')
            print(f'  3. lambda_f   : {lambda_fused:.6f}')
            print(
                '  4. P          : ['
                + ', '.join(
                    f'{name}={float(probability):.6f}'
                    for name, probability in zip(
                        class_names, probabilities.detach().cpu().tolist()
                    )
                )
                + ']'
            )
            print(
                f'     Prediction : {class_names[prediction]} '
                f'(ground truth: {class_names[int(target)]})'
            )


def _resolve_backbone_checkpoint_path(
    directory, checkpoint_template, seed, dataset_name
):
    checkpoint_name = checkpoint_template.replace('{seed}', str(seed))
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
            return candidate
    return checkpoint_path


def get_base_config(dataset_name, save_root='saved_models_medl'):
    if dataset_name in ('MNIST', 'DMNIST'):
        return {
            "seeds": [1000, 1001, 1002, 1003, 1004],
            "dataset_name": dataset_name,
            "ood_dataset_names": ["KMNIST", "FMNIST"],
            "split": [0.95, 0.05],
            "directory_model": (
                f"./{save_root}/baseline/dmnist_baseline_0.5/"
                if dataset_name == "DMNIST"
                else f"./{save_root}/baseline/mnist/"
                "Re-EDL_lr0.001_fisher0.05_kl-1/lamb0.01/"
            ),
            "name_model": [None],
            "freeze_backbone": True,
            "pretrained_backbone_name": "{seed}-0.0_best",
            "model_type": "medlnet",
            "loss": "Re-EDL",
            "clf_type": "softplus",
            "lr": [0.001],
            "fisher_c": [0.0],
            "kl_c": [0.0],
            "lamb1_list": [1.0],
            "lamb2_list": [0.5],
            "lamb_d_exp": 0.155,
            "num_heads": 11,
            "noise_epsilon": 0.0,
            "architecture": "conv",
            "input_dims": [28, 28, 1],
            "output_dim": 10,
            "hidden_dims": [64, 64, 64],
            "kernel_dim": 5,
            "k_lipschitz": None,
            "max_epochs": 60,
            "patience": 10,
            "frequency": 2,
            "batch_size": 64,
            "use_wandb": False,
            "store_results": True,
            "store_stat": False
        }
    elif dataset_name == 'CIFAR100':
        return {
            "seeds": [1000, 1001, 1002, 1003, 1004],
            "dataset_name": "CIFAR100",
            "ood_dataset_names": ["SVHN", "TinyImageNet"],
            "split": [0.95, 0.05],
            "directory_model": f"./{save_root}/baseline/CIFAR100",
            "name_model": [None],
            "freeze_backbone": True,
            "pretrained_backbone_name": "{seed}_best.pt",
            "model_type": "medlnet",
            "loss": "Re-EDL",
            "clf_type": "softplus",
            "lr": [0.0003],
            "fisher_c": [0.0],
            "kl_c": [0.0],
            "lamb1_list": [1.0],
            "lamb2_list": [0.09],
            "lamb_d_exp": 0.155,
            "num_heads": 11,
            "noise_epsilon": 0.0,
            "architecture": "resnet18_fedl",
            "input_dims": [32, 32, 3],
            "output_dim": 100,
            "hidden_dims": [64, 64, 64],
            "kernel_dim": 5,
            "k_lipschitz": None,
            "max_epochs": 100,
            "patience": 50,
            "frequency": 2,
            "batch_size": 64,
            "use_wandb": False,
            "store_results": True,
            "store_stat": False
        }
    else:  # CIFAR10
        return {
            "seeds": [1000, 1001, 1002, 1003, 1004],
            "dataset_name": "CIFAR10",
            "ood_dataset_names": ["SVHN", "CIFAR100", "GTSRB", "Food101"],
            "split": [0.95, 0.05],
            "directory_model": (
                "/home/ndkh/EDL/Re-EDL-fresh/CIFAR10-MEDL/Backbone"
            ),
            "name_model": [None],
            "freeze_backbone": True,
            "pretrained_backbone_name": "{seed}-0.0_best",
            "model_type": "medlnet",
            "loss": "Re-EDL",
            "clf_type": "softplus",
            "lr": [0.00023],
            "fisher_c": [0.0],
            "kl_c": [0.0],
            "lamb1_list": [1.0],
            "lamb2_list": [0.7],
            "lamb_d_exp": 0.155,
            "num_heads": 11,
            "noise_epsilon": 0.0,
            "architecture": "vgg",
            "input_dims": [32, 32, 3],
            "output_dim": 10,
            "hidden_dims": [64, 64, 64],
            "router_hidden_dims": [24, 48, 96, 48],
            "kernel_dim": 5,
            "k_lipschitz": None,
            "max_epochs": 70,
            "patience": 40,
            "frequency": 2,
            "batch_size": 64,
            "use_wandb": False,
            "store_results": True,
            "store_stat": False
        }


def get_mix_tag(norm_type='bn', use_sp=False):
    tag = ""
    norm = str(norm_type).lower() if norm_type else 'bn'
    if norm != 'bn':
        tag += f"_{norm}"
    if use_sp:
        tag += "_sp"
    return tag


def _default_feature_combinations(dataset_name):
    if dataset_name == 'CIFAR100':
        return [('u', 'E')]
    return [('inter_var_P',)]



def main():
    """Run the experiment CLI."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='CIFAR10',
                        choices=['CIFAR10', 'CIFAR100', 'MNIST', 'DMNIST',
                                 'CIFAR10_LT_0.1', 'CIFAR10_LT_0.01'],
                        help='Dataset to run experiments for (default: CIFAR10).')
    parser.add_argument(
        '--eval',
        type=str,
        default=None,
        help=(
            'Run CIFAR-10-C/noise evaluation, or evaluate one CIFAR-10 test '
            'sample by its zero-based sample_id.'
        ),
    )
    # [CKPT] which checkpoint to evaluate / which held-out OOD sets drive best_ood_aupr
    parser.add_argument(
        '--ckpt',
        choices=sorted(CKPT_SUFFIXES),
        default='best_nll',
        help='Checkpoint to evaluate: best (val acc), best_nll, best_ood_aupr, or last.',
    )
    parser.add_argument(
        '--val-ood-datasets',
        type=str,
        nargs='+',
        default=None,
        help=(
            'Held-out OOD datasets used to select the best_ood_aupr checkpoint. '
            'Should NOT be the reported OOD test sets; if omitted, main_medl.py '
            'falls back to the reported sets (and warns about the leak).'
        ),
    )
    parser.add_argument(
        '--sample-stats-csv',
        type=Path,
        default=None,
        help=(
            'Optional CSV containing sample_id and gt_id columns to verify '
            'the selected CIFAR-10 test sample.'
        ),
    )
    parser.add_argument(
        '--data-dir',
        type=Path,
        default=None,
        help='CIFAR-10 data directory for numeric --eval; defaults to the sibling Re-EDL-fresh data folder.',
    )
    parser.add_argument(
        '--imbalance-factor',
        type=float,
        choices=[0.1, 0.01],
        default=None,
        help='Use a CIFAR-10 long-tailed training split at the selected imbalance factor.',
    )
    parser.add_argument('--loss', type=str, default='Re-EDL',
                        choices=['Re-EDL', 'Re-EDL+KL', 'IEDL', 'EDL'],
                        help='Loss function to use.')
    parser.add_argument('--features', '--feature', dest='features', type=str, default=None,
                        help=(
                            'Comma-separated feature combination. Defaults to '
                            "'u,E' for CIFAR100 and 'inter_var_P' otherwise."
                        ))
    parser.add_argument('--norm_type', type=str, default='bn',
                        choices=['bn', 'ln', 'none', 'fixed'],
                        help='Type of normalization in mixing net: bn (default), ln (LayerNorm), none (no norm), or fixed (FixedStandardization).')
    parser.add_argument('--sp', action='store_true',
                        help='Apply spectral normalization to linear layers in mixing net (default: False).')
    parser.add_argument('--mix_type', type=str, default=None,
                        help='Legacy argument for mixing net type. Overrides --norm_type and --sp if provided.')
    parser.add_argument('--use-range-e', '--range_e', dest='use_range_e', action='store_true',
                        help='Enable dynamic per-sample lambda range computed from backbone evidence E. '
                             'Lambda grid is log-spaced in [0.01*E/k, 99*E/k] per sample at runtime.')
    parser.add_argument(
        '--medl',
        action='store_true',
        default=True,
        help='Use the MEDL pipeline (default unless --reedl is selected).',
    )
    parser.add_argument(
        '--reedl',
        action='store_true',
        help=(
            'Run the Re-EDL-compatible CIFAR-10 experiment through main.py and '
            'save its results under saved_models/.'
        ),
    )
    parser.add_argument(
        '--fusion-mode',
        choices=['geometric_lambda', 'arithmetic_opinion'],
        default='geometric_lambda',
        help='MEDL head fusion used for training and evaluation.',
    )
    parser.add_argument(
        '--evidence-stats',
        action='store_true',
        help='Report train, ID-test, and OOD-test backbone evidence distributions (MEDL only).',
    )
    parser.add_argument('--cap', type=float, default=0.0,
                        help='Maximum weight cap for mixing network output (default: 0.0, disabled).')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (overrides config default if provided).')
    parser.add_argument('--max_epochs', type=int, default=None,
                        help='Maximum training epochs (overrides config default if provided).')
    parser.add_argument('--d', type=float, default=None,
                        help='Lambda distribution exponent (overrides config default if provided).')
    parser.add_argument('--n', type=int, default=None,
                        help='Number of heads (overrides config default if provided).')
    parser.add_argument('--lamb2', '--lambda-cen', dest='lambda_cen', type=float, default=None,
                        help='Lambda center (lamb2) for the static prior-lambda grid. Overrides the dataset default.')
    parser.add_argument('--layer', type=str, default=None,
                        help='Override router hidden widths (dataset-specific defaults), e.g. 24-64-64.')
    parser.add_argument('--fuse_uncertainty', type=str, default=None,
                        help='Evaluation-only router channels for Noisy-OR, e.g. u1,u3,disagreement.')
    parser.add_argument('--entropy_c', type=float, default=None,
                        help='Entropy loss coefficient for encouraging weight distribution (default: None, uses config default).')
    parser.add_argument('--rb_c', type=float, default=0.0,
                        help='Router-Brier loss coefficient; zero disables the loss.')
    parser.add_argument('--seeds', type=int, nargs='+', default=None,
                        help='Optional explicit list of seeds to run. Overrides the dataset defaults.')
    parser.add_argument(
        '--backbone-dir',
        type=str,
        default=None,
        help='Override the pretrained-backbone directory from the dataset default.',
    )
    parser.add_argument(
        '--backbone-checkpoint-template',
        type=str,
        default=None,
        help="Override the backbone filename template, e.g. '{seed}_best'.",
    )
    args = parser.parse_args()

    # [CKPT] suffix used for head checkpoints, and the tag main_medl.py appends
    # to results directories for every checkpoint other than 'best'.
    ckpt_suffix = CKPT_SUFFIXES[args.ckpt]
    ckpt_dir_tag = '' if args.ckpt == 'best' else f'_{args.ckpt}'

    eval_sample_id = None
    if args.eval is not None:
        try:
            eval_sample_id = int(args.eval)
        except ValueError:
            if args.eval not in ('cifar10-c', 'cifar10-noise'):
                parser.error(
                    "--eval must be 'cifar10-c', 'cifar10-noise', or a "
                    'non-negative CIFAR-10 test sample_id.'
                )
        else:
            if eval_sample_id < 0:
                parser.error('--eval sample_id must be non-negative.')
            args.eval = None
    is_eval_only = args.eval is not None or eval_sample_id is not None

    if args.reedl:
        if args.dataset != 'CIFAR10' or args.imbalance_factor is not None:
            parser.error('--reedl currently supports standard CIFAR10 only.')
        if is_eval_only:
            parser.error(
                '--eval is not supported with --reedl; sample evaluation '
                'requires the M-EDL runner.'
            )
        if args.fuse_uncertainty is not None:
            parser.error('--fuse_uncertainty is supported only by the MEDL runner.')
        if args.evidence_stats:
            parser.error('--evidence-stats is supported only by the MEDL runner.')
        if args.fusion_mode != 'geometric_lambda':
            parser.error('--fusion-mode is supported only by the MEDL runner.')
        if args.use_range_e:
            parser.error('--use-range-e is supported only by the MEDL runner.')
        if args.layer is not None:
            parser.error('--layer is supported only by the MEDL runner.')
        if args.ckpt != 'best' or args.val_ood_datasets is not None:
            parser.error('--ckpt and --val-ood-datasets are supported only by the MEDL runner.')

    if is_eval_only and (
        args.dataset != 'CIFAR10'
        or args.imbalance_factor is not None
    ):
        parser.error(
            '--eval requires --dataset CIFAR10 without an imbalance factor.'
        )
    if is_eval_only and args.fuse_uncertainty is not None:
        parser.error('--fuse_uncertainty cannot be combined with --eval.')
    if is_eval_only and (
        args.backbone_dir is not None
        or args.backbone_checkpoint_template is not None
    ):
        parser.error(
            'Backbone overrides cannot be combined with --eval; '
            'the saved training config selects the backbone.'
        )
    if eval_sample_id is not None and args.reedl:
        parser.error('Single-sample --eval requires the M-EDL runner.')
    if args.backbone_dir is not None and not os.path.isdir(args.backbone_dir):
        parser.error(f'--backbone-dir does not exist or is not a directory: {args.backbone_dir}')
    if args.backbone_checkpoint_template is not None and (
        '{seed}' not in args.backbone_checkpoint_template
        or os.path.basename(args.backbone_checkpoint_template)
        != args.backbone_checkpoint_template
    ):
        parser.error(
            "--backbone-checkpoint-template must be a filename containing '{seed}'."
        )

    runner_script = 'main.py' if args.reedl else 'main_medl.py'
    save_root = 'saved_models' if args.reedl else 'saved_models_medl'

    norm_type = args.norm_type
    use_sp = args.sp

    # Handle legacy --mix_type override
    if args.mix_type is not None:
        mix_val = args.mix_type.lower()
        if mix_val == 'bn+sp':
            norm_type, use_sp = 'bn', True
        elif mix_val == 'ln+sp':
            norm_type, use_sp = 'ln', True
        elif mix_val == 'ln':
            norm_type, use_sp = 'ln', False
        elif mix_val == 'fixed':
            norm_type, use_sp = 'fixed', False
        elif mix_val == 'bn':
            norm_type, use_sp = 'bn', False

    mix_tag = get_mix_tag(norm_type, use_sp)

    dataset_for_defaults = (
        'CIFAR10'
        if args.dataset in ('CIFAR10_LT_0.1', 'CIFAR10_LT_0.01')
        else args.dataset
    )
    router_hidden_dims = get_base_config(
        dataset_for_defaults, save_root=save_root
    ).get('router_hidden_dims')
    layer_tag = ''
    if args.layer is not None:
        router_hidden_dims = [int(x) for x in args.layer.split('-') if x.strip()]
        if not router_hidden_dims or any(x <= 0 for x in router_hidden_dims):
            raise ValueError(f"Invalid --layer '{args.layer}'. Use positive widths such as 24-64-64.")
    if router_hidden_dims is not None:
        layer_tag = '_' + '-'.join(str(x) for x in router_hidden_dims)

    fuse_metric = None
    if args.fuse_uncertainty is not None:
        requested = [x.strip() for x in args.fuse_uncertainty.split(',') if x.strip()]
        if not requested or any(x not in {'u1', 'u2', 'u3', 'disagreement'} for x in requested) or len(set(requested)) != len(requested):
            raise ValueError(
                f"Invalid --fuse_uncertainty '{args.fuse_uncertainty}'. Use subsets of u1,u2,u3,disagreement."
            )
        fuse_metric = 'OR_' + '_'.join(requested)

    loss = args.loss
    loss_tag = f'_{loss.lower().replace("-", "").replace("+", "_")}' if loss != 'Re-EDL' else ''
    fusion_tag = '' if args.fusion_mode == 'geometric_lambda' else f'_{args.fusion_mode}'

    # Build suffix for hyperparameters
    hyperparams_suffix = f'_cap{args.cap}'
    if args.lr is not None:
        hyperparams_suffix += f'_lr{args.lr}'
    if args.max_epochs is not None:
        hyperparams_suffix += f'_me{args.max_epochs}'
    if args.d is not None:
        hyperparams_suffix += f'_d{args.d}'
    if args.n is not None:
        hyperparams_suffix += f'_n{args.n}'
    if args.entropy_c is not None and args.entropy_c > 0:
        hyperparams_suffix += f'_entc{args.entropy_c}'
    if args.rb_c != 0.0:
        hyperparams_suffix += f'_rbc{args.rb_c}'
    if layer_tag:
        hyperparams_suffix += f'_layer{layer_tag[1:]}'

    FEATURE_ALIASES = {
        '': [],
        'none': [],
        'u': 'u',
        'H': 'H',
        'delta_b': 'delta_b',
        'q': 'q',
        'intra_var_P': 'intra_var_P',
        'inter_var_P': 'inter_var_P',
        'C_intra': 'C_intra',
        'P': 'P',
        'E': 'E',
        'b': 'b',
        'H(b)': 'H_b',
        'H_b': 'H_b',
        'h_b': 'H_b',
        'Dissonance(b)': 'D_b',
        'D_b': 'D_b',
        'dissonance_b': 'D_b',
        'dissonance': 'D_b',
        'top2_gap': 'top2_gap',
        'top_gap': 'top2_gap',
        'top1-top2': 'top2_gap',
        'top1_minus_top2': 'top2_gap',
        'top1_top2_gap': 'top2_gap',
        'delta_top': 'top2_gap',
    }

    # This is the canonical order used in active_features and experiment names.
    # Keep less common supported channels after the original MEDL feature sequence.
    features = [
        'u', 'H', 'delta_b', 'intra_var_P', 'inter_var_P',
        'C_intra', 'E', 'H_b', 'D_b', 'q', 'top2_gap',
    ]


    def normalize_features(raw_features):
        if raw_features is None:
            return []
        normalized = []
        seen = set()
        for value in raw_features.split(','):
            token = value.strip().replace(' ', '')
            if not token:
                continue
            canonical = FEATURE_ALIASES.get(token)
            if canonical is None:
                canonical = FEATURE_ALIASES.get(token.lower())
            if canonical is None:
                print(f"Warning: feature '{value}' is not recognized; skipping.")
                continue
            if canonical not in seen:
                seen.add(canonical)
                normalized.append(canonical)
        selected = set(normalized)
        return [feature for feature in features if feature in selected]


    if args.features:
        specified_features = normalize_features(args.features)
        if not specified_features:
            if is_eval_only:
                parser.error('--eval requires a recognized --features combo.')
            combinations = [tuple()]
        else:
            combinations = [tuple(specified_features)]
    else:
        combinations = _default_feature_combinations(args.dataset)

    if not is_eval_only:
        os.makedirs('configs', exist_ok=True)

    for dataset in [args.dataset]:

        print(f"Running experiments for {dataset} using {runner_script}")
        if args.imbalance_factor is not None and dataset != 'CIFAR10':
            raise ValueError('--imbalance-factor can only be used with --dataset CIFAR10.')

        base_dataset = (
            'CIFAR10' if dataset in ('CIFAR10_LT_0.1', 'CIFAR10_LT_0.01')
            else dataset
        )
        base_config = get_base_config(base_dataset, save_root=save_root)

        if dataset in ('CIFAR10_LT_0.1', 'CIFAR10_LT_0.01'):
            inferred_factor = 0.1 if dataset.endswith('0.1') else 0.01
            if args.imbalance_factor is not None and args.imbalance_factor != inferred_factor:
                raise ValueError(
                    f"--dataset {dataset} fixes the imbalance factor at {inferred_factor}."
                )
            imbalance_factor = inferred_factor
            dataset = 'CIFAR10'
        else:
            imbalance_factor = args.imbalance_factor

        if imbalance_factor is not None:
            base_config['imbalance_factor'] = imbalance_factor
            base_config['pretrained_backbone_name'] = '{seed}-0.0_best'
            if args.backbone_dir is None:
                variant_tag = f"cifar10_lt_p{imbalance_factor:g}"
                backbone_lr = 0.0001
                base_config['architecture'] = 'vgg'
                base_config['k_lipschitz'] = None
                base_config.pop('p_drop', None)
                base_config['directory_model'] = (
                    f"./{save_root}/baseline/{variant_tag}/Re-EDL_"
                    f"lr{backbone_lr:g}_fisher0.05_kl-1/lamb0.7/"
                )

        if args.backbone_dir is not None:
            base_config['directory_model'] = os.path.join(
                os.path.abspath(args.backbone_dir), ''
            )
        if args.backbone_checkpoint_template is not None:
            base_config['pretrained_backbone_name'] = (
                args.backbone_checkpoint_template
            )

        if args.seeds:
            base_config['seeds'] = args.seeds

        # [CKPT] Warn if the held-out OOD sets overlap the reported test OOD sets.
        if args.val_ood_datasets:
            overlap = set(args.val_ood_datasets) & set(base_config['ood_dataset_names'])
            if overlap:
                print(
                    f"[WARNING] --val-ood-datasets overlaps the reported OOD sets "
                    f"{sorted(overlap)}; best_ood_aupr selection would leak test OOD data."
                )

        # Optional lambda-center override. In static mode this is the center
        # lamb2 value used to construct the prior-lambda grid.
        if args.lambda_cen is not None:
            base_config['lamb2_list'] = [args.lambda_cen]
            print(f'Using lambda center (lamb2): {args.lambda_cen}')

        # Build per-dataset dir tag
        if args.use_range_e:
            # Dynamic lambda mode: group by dataset + mode only (no hyperparams in tag)
            dataset_tag = f"{dataset.lower()}_rangeE{loss_tag}{mix_tag}{hyperparams_suffix}"
        else:
            lamb_star_tag = base_config['lamb2_list'][0]
            d_tag = args.d if args.d is not None else base_config.get('lamb_d_exp', 0.155)
            n_tag = args.n if args.n is not None else base_config.get('num_heads', 11)
            dataset_tag = f"{dataset.lower()}_l{lamb_star_tag}_d{d_tag}_n{n_tag}{loss_tag}{mix_tag}{hyperparams_suffix}"
        if args.reedl:
            dataset_tag += '_reedl'
        if imbalance_factor is not None:
            dataset_tag += f'_lt{imbalance_factor:g}'
            dataset_tag += '_backbone-cifar10_baseline'

        config_subdir = f"configs/{dataset_tag}"
        if not is_eval_only:
            os.makedirs(config_subdir, exist_ok=True)

        expected_rows = len(base_config['seeds']) * len(base_config['ood_dataset_names'])

        for i, comb in enumerate(combinations):
            active_features = list(comb)
            config = base_config.copy()
            config['active_features'] = active_features
            config['norm_type'] = norm_type
            if router_hidden_dims is not None:
                config['router_hidden_dims'] = router_hidden_dims
            config['use_sp'] = use_sp
            config['use_new_mixing_net'] = f"{norm_type}{'+sp' if use_sp else ''}"
            config['loss'] = loss
            config['evidence_stats'] = args.evidence_stats
            config['fusion_mode'] = args.fusion_mode
            # Apply CLI overrides to config
            config['max_weight_cap'] = args.cap
            if args.lr is not None:
                config['lr'] = [args.lr]
            if args.max_epochs is not None:
                config['max_epochs'] = args.max_epochs
            if args.d is not None:
                config['lamb_d_exp'] = args.d
            if args.n is not None:
                config['num_heads'] = args.n
            if args.entropy_c is not None:
                config['entropy_c'] = args.entropy_c
            config['rb_c'] = args.rb_c
            # [CKPT] Held-out OOD datasets for best_ood_aupr checkpoint selection.
            if args.val_ood_datasets:
                config['val_ood_dataset_names'] = args.val_ood_datasets

            n_heads = 11 if args.use_range_e else config.get('num_heads', 11)
            config['num_heads'] = n_heads

            if args.use_range_e:
                # Dynamic mode: lambdas computed per-sample from E at runtime in MEDLNet.forward
                config['use_range_e'] = True
                config.pop('prior_lambdas', None)  # ensure no static lambdas override dynamic mode
            else:
                # Static mode: pre-compute log-spaced multiplier grid
                lamb_star = config['lamb2_list'][0]
                multiplier = 10 ** config.get('lamb_d_exp', 0.155)
                # Keep full floating-point precision here. Rounding to 4 decimal
                # places can collapse small but valid lambda values (e.g. 1e-7)
                # to exactly zero, causing log(lambda) -> -inf downstream.
                config['prior_lambdas'] = [
                    float(lamb_star * (multiplier ** (i - n_heads // 2)))
                    for i in range(n_heads)
                ]

            # kl_c=-1 → annealed KL schedule; kl_c=0 → no KL (Re-EDL)
            config['kl_c'] = [-1.0 if loss == 'Re-EDL+KL' else 0.0]

            runner_tag = 'reedl' if args.reedl else 'medl'
            config_name = f"{runner_tag}_{dataset.lower()}_feat_{'_'.join(active_features) if active_features else 'none'}{loss_tag}{mix_tag}{fusion_tag}"
            config_path = f"{config_subdir}/{config_name}.json"

            # Evaluation result CSV written by main_medl/main.py.
            # Keep this path consistent with the model_dir/results_dir constructed
            # in main_medl.py for frozen MEDL runs.
            mode_folder = (
                'frozen_approach'
                if args.reedl
                else (
                    f'frozen_approach_{"-".join(str(x) for x in router_hidden_dims)}'
                    if router_hidden_dims is not None else 'frozen_approach'
                )
            )
            # [CKPT] Results of non-default checkpoints live in a tagged folder
            # (e.g. <config_name>_best_nll/), exactly as main_medl.py writes them.
            results_csv = os.path.join(
                save_root,
                mode_folder,
                dataset_tag,
                config_name + ckpt_dir_tag,
                f'{config_name}.csv'
            )
            if is_eval_only:
                if not os.path.isfile(config_path):
                    raise FileNotFoundError(
                        f"Trained combo config not found: {config_path}. "
                        "Train this feature combo first."
                    )
                with open(config_path, encoding='utf-8') as config_file:
                    trained_config = json.load(config_file)
                required_match_keys = (
                    'dataset_name', 'active_features', 'loss', 'norm_type',
                    'use_sp', 'fusion_mode', 'lamb2_list', 'num_heads',
                    'lamb_d_exp', 'lr', 'max_epochs',
                )
                mismatched_keys = [
                    key for key in required_match_keys
                    if trained_config.get(key) != config.get(key)
                ]
                if mismatched_keys:
                    raise ValueError(
                        f"Saved config {config_path} does not match requested "
                        f"combo settings for: {', '.join(mismatched_keys)}. "
                        "Use the same training options used for that combo."
                    )
                saved_seeds = trained_config.get('seeds', base_config['seeds'])
                eval_seeds = args.seeds if args.seeds is not None else saved_seeds
                missing_seeds = set(eval_seeds) - set(saved_seeds)
                if missing_seeds:
                    raise ValueError(
                        f"Requested eval seeds {sorted(missing_seeds)} are absent "
                        f"from the trained config {config_path}."
                    )
                checkpoint_template = trained_config.get(
                    'pretrained_backbone_name', '{seed}_best'
                )
                backbone_dir = trained_config['directory_model']
                missing_checkpoints = []
                for seed in eval_seeds:
                    checkpoint_path = _resolve_backbone_checkpoint_path(
                        backbone_dir, checkpoint_template, seed, dataset
                    )
                    if not os.path.isfile(checkpoint_path):
                        missing_checkpoints.append(f'{seed}: {checkpoint_path}')
                if missing_checkpoints:
                    raise FileNotFoundError(
                        "Missing trained backbone checkpoint(s): "
                        + '; '.join(missing_checkpoints)
                    )
                head_checkpoint_dir = os.path.join(
                    save_root, mode_folder, dataset_tag, config_name
                )
                trained_kl_values = trained_config.get('kl_c', [0.0])
                if not isinstance(trained_kl_values, list):
                    trained_kl_values = [trained_kl_values]
                # [CKPT] check for the selected checkpoint, not always '_best'
                missing_head_checkpoints = [
                    os.path.join(
                        head_checkpoint_dir,
                        f'{seed}-{kl_value}{ckpt_suffix}',
                    )
                    for seed in eval_seeds
                    for kl_value in trained_kl_values
                    if not os.path.isfile(os.path.join(
                        head_checkpoint_dir, f'{seed}-{kl_value}{ckpt_suffix}'
                    ))
                ]
                if missing_head_checkpoints:
                    raise FileNotFoundError(
                        "Missing trained feature-combination checkpoint(s): "
                        + '; '.join(missing_head_checkpoints)
                    )

                if eval_sample_id is not None:
                    evaluate_medl_sample(
                        eval_sample_id,
                        eval_seeds,
                        trained_kl_values,
                        head_checkpoint_dir,
                        args.sample_stats_csv,
                        args.data_dir,
                        ckpt_suffix=ckpt_suffix,
                    )
                    continue

                print(
                    f"Evaluating saved combo {config_name} on {args.eval} "
                    f"(seeds={eval_seeds}, ckpt={args.ckpt}); training config and "
                    "checkpoints will not be modified."
                )
                cmd = [
                    sys.executable, runner_script, '--configid',
                    f'{dataset_tag}/{config_name}', '--eval', args.eval,
                    '--ckpt', args.ckpt,
                    '--seeds', *[str(seed) for seed in eval_seeds],
                ]
                subprocess.run(cmd, check=True)
                continue

            # Schema required for a result CSV to be considered current. A CSV with
            # complete rows but missing these columns is stale and must be re-evaluated.
            fused_metric_key = fuse_metric or 'u_fused'
            required_metrics = (
                (
                    'max_modified_prob',
                    'max_alpha',
                    'alpha0',
                    'diff_ent',
                    'mi',
                    'standard_um',
                    'vacuity',
                    'disagreement',
                )
                if args.reedl
                else (
                    'max_modified_prob',
                    'max_alpha',
                    'alpha0',
                    'diff_ent',
                    'mi',
                    'standard_um',
                    'vacuity',
                    'disagreement',
                    'u1_mag',
                    'u2_log',
                    'u3',
                    fused_metric_key,
                )
            )
            required_metric_columns = [
                f'{prefix}_{metric}_{stat}'
                for prefix in ('id', 'ood')
                for metric in required_metrics
                for stat in ('apr', 'auroc')
            ]

            if os.path.exists(results_csv):
                try:
                    df = pd.read_csv(results_csv)
                    has_new_metrics = all(
                        column in df.columns
                        for column in required_metric_columns
                    )

                    evidence_report_complete = True
                    if args.evidence_stats:
                        evidence_csv = os.path.join(
                            os.path.dirname(results_csv), 'evidence_statistics.csv'
                        )
                        id_evidence_splits = (
                            [('MNIST', 'ID_test'), ('AMNIST', 'ID_test')]
                            if dataset == 'DMNIST'
                            else [(dataset, 'ID_test')]
                        )
                        expected_evidence_rows = (
                            len(base_config['seeds'])
                            * (
                                1
                                + len(id_evidence_splits)
                                + len(base_config['ood_dataset_names'])
                            )
                        )
                        evidence_report_complete = False
                        if os.path.exists(evidence_csv):
                            evidence_df = pd.read_csv(evidence_csv)
                            available_splits = {
                                (int(row.seed), row.dataset, row.split)
                                for row in evidence_df.itertuples()
                            }
                            required_splits = {
                                (seed, dataset, sample_type)
                                for seed in base_config['seeds']
                                for dataset, sample_type in [
                                    (dataset, 'train'),
                                    *id_evidence_splits,
                                    *[
                                        (ood_dataset, 'OOD_test')
                                        for ood_dataset in base_config['ood_dataset_names']
                                    ],
                                ]
                            }
                            evidence_report_complete = (
                                len(evidence_df) >= expected_evidence_rows
                                and required_splits.issubset(available_splits)
                            )
                        evidence_plot = os.path.join(
                            os.path.dirname(results_csv),
                            f'{config_name}_evidence_distribution_all_seeds.png',
                        )
                        evidence_report_complete = (
                            evidence_report_complete and os.path.exists(evidence_plot)
                        )

                    grouped_plots_complete = True
                    if not args.reedl:
                        grouped_plot_stems = [
                            'u1_mag',
                            'u2_log',
                            'u3',
                            'u_fused',
                            'head_disagreement',
                            'vacuity',
                            'lambda',
                            'evidence',
                            'Klambda_over_E',
                            'log_lambda_vs_E',
                            'weights',
                            'metric_vacuity',
                        ]
                        if fuse_metric is not None:
                            grouped_plot_stems.append(fuse_metric)
                        results_dir = os.path.dirname(results_csv)
                        grouped_plot_paths = [
                            os.path.join(
                                results_dir,
                                f'{config_name}_{stem}_{ood_name}_all_seeds.png',
                            )
                            for stem in grouped_plot_stems
                            for ood_name in base_config['ood_dataset_names']
                        ]
                        if args.evidence_stats:
                            grouped_plot_paths.append(evidence_plot)
                        grouped_plots_complete = all(
                            os.path.exists(path) for path in grouped_plot_paths
                        )

                    cifar10c_complete = True

                    if (
                        len(df) >= expected_rows
                        and has_new_metrics
                        and evidence_report_complete
                        and grouped_plots_complete
                        and cifar10c_complete
                    ):
                        print(
                            f"[SKIP] {config_name} (ckpt={args.ckpt}) already complete "
                            f"({len(df)}/{expected_rows} rows). Skipping."
                        )
                        continue

                    if not has_new_metrics:
                        print(
                            f"[RE-EVAL] {config_name} has stale metric schema. "
                            f"Removing {results_csv} and re-evaluating all rows."
                        )
                        os.remove(results_csv)
                    elif len(df) >= expected_rows and args.evidence_stats:
                        print(
                            f"[RE-EVAL] {config_name} evaluation rows are complete, "
                            "but its evidence-statistics report is missing or incomplete. "
                            "Re-running to generate the report."
                        )
                    elif len(df) >= expected_rows and not grouped_plots_complete:
                        print(
                            f"[RE-PLOT] {config_name} evaluation rows are complete, "
                            "but one or more grouped diagnostic plots are missing. "
                            "Re-running evaluation to regenerate the plots."
                        )
                    else:
                        print(
                            f"[RESUME] {config_name} partially done "
                            f"({len(df)}/{expected_rows} rows). Re-running missing rows."
                        )
                except Exception as e:
                    print(
                        f"[WARNING] Could not read {results_csv} ({e}). "
                        "Re-running evaluation."
                    )
                    try:
                        os.remove(results_csv)
                    except OSError:
                        pass

            with open(config_path, 'w') as f:
                json.dump(config, f, indent=4)

            print(
                f"Running {config_name} with features {active_features} via {runner_script} ..."
            )

            # Call runner script (main_medl.py or main.py). Fail loudly instead of
            # continuing to summary generation after a failed child process.
            try:
                cmd = [
                    sys.executable,
                    runner_script,
                    '--configid',
                    f'{dataset_tag}/{config_name}',
                ]
                if not args.reedl:
                    # [CKPT] main.py has no --ckpt flag; only the MEDL runner does.
                    cmd.extend(['--ckpt', args.ckpt])
                if fuse_metric is not None:
                    # Evaluation-only option: reuse the exact same model/config and
                    # compute the requested fusion from per-sample router scores.
                    cmd.extend(['--fuse_uncertainty', args.fuse_uncertainty])

                subprocess.run(cmd, check=True)
            except subprocess.CalledProcessError as e:
                raise RuntimeError(
                    f"{runner_script} failed for config '{config_name}' "
                    f"with exit code {e.returncode}."
                ) from e

    print("Done running experiments.")

    # [CKPT] Single-sample evaluation prints to the console and is finished here;
    # do not fall through to the summary-table step.
    if eval_sample_id is not None:
        sys.exit(0)

    if args.eval is not None:
        print(
            f"{args.eval} evaluation results are saved under "
            f"{os.path.join(save_root, mode_folder, args.eval, dataset_tag, config_name + ckpt_dir_tag)}."
        )
        sys.exit(0)

    try:
        from analyze import analyze_directory
        print("\n" + "="*65)
        print(f" Generating Summary Table for {dataset_tag}...")
        print("="*65)
        # Analyze only the specific dataset_tag subdirectory
        mode_folder = (
            'frozen_approach'
            if args.reedl
            else (
                f'frozen_approach_{"-".join(str(x) for x in router_hidden_dims)}'
                if router_hidden_dims is not None else 'frozen_approach'
            )
        )
        dataset_results_dir = os.path.join(save_root, mode_folder, dataset_tag)
        analyze_directory(
            base_dirs=dataset_results_dir,
            output_file=os.path.join(dataset_results_dir, 'summary_table.md')
        )
    except Exception as e:
        print(f"[Warning] Could not auto-generate summary table: {e}")

if __name__ == '__main__':
    main()