# M-EDL, thesis version

> This folder keeps the code of the bachelor thesis from which the project started. It trains
> networks that fuse opinions with different prior weights, a different method from the post-hoc M-EDL of the paper
> in the [main folder](../README.md).
> The scripts need `models/`, `architectures/`, `utils/`, and `main.py`, which are not part of this repository.

Multi-opinion Evidential Deep Learning with Adaptive Prior Weight Fusion (M-EDL) is a PyTorch implementation of a multi-opinion evidential deep-learning
pipeline for image classification and out-of-distribution (OOD) detection.
The repository includes experiment runners, configurable model architectures,
dataset loaders, and training/evaluation utilities.

## Acknowledgement

M-EDL builds upon the [Re-EDL repository](https://github.com/mengyuanchen21/re-edl),
the official implementation of **"Revisiting Essential and Non-Essential
Settings of Evidential Deep Learning"** ([TPAMI 2025](https://arxiv.org/pdf/2410.00393), Mengyuan Chen et al.).


M-EDL extends that foundation with a multi-opinion MEDL pipeline, feature
combination experiments, router/fusion variants, and additional analysis
utilities. The original Re-EDL source and paper remain the primary references
for the underlying evidential deep-learning methods.

## Requirements

- Python 3.10
- PyTorch/torchvision with CUDA 11.8 support (the pinned `requirements.txt`
  uses the CUDA 11.8 wheels)
- Enough disk space for datasets and checkpoints

Run commands from the repository root because dataset, config, and output
paths are relative to the current working directory.

## Installation

Using a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Or create the provided Conda environment and install the Python dependencies:

```bash
conda env create -f environment.yml
conda activate edl
python -m pip install -r requirements.txt
```

The pinned requirements target CUDA 11.8. For a CPU-only environment, install a
compatible CPU build of PyTorch and torchvision instead of the pinned CUDA
packages.

## Data

`dataset.py` uses `./data/` as its dataset root. This directory is intentionally
ignored by Git.

For common datasets, the loaders retry with download enabled when the dataset
is not already present. Full OOD experiments can also require SVHN,
CIFAR-100, GTSRB, LFWPeople, Places365, and Food101.

The repository does not include datasets or pretrained checkpoints. Checkpoints
are written to `saved_models/` or `saved_models_medl/`, and these directories
are also ignored.

## Usage

### Recommended experiment runner

`run_feature_combinations.py` is the main entry point for M-EDL feature
combinations:

```bash
python run_feature_combinations.py \
  --dataset CIFAR10 \
  --seeds 1000 \
  --max_epochs 1
```

Use `--help` to list all options:

```bash
python run_feature_combinations.py --help
```

The runner writes experiment reports and checkpoints under the ignored model
output directories. Use `--backbone-dir` and
`--backbone-checkpoint-template` when a pretrained backbone is stored in a
non-default location.

### Train backbone variants

`train_backbones.py` trains the predefined baseline and M-EDL backbone variants:

```bash
python train_backbones.py \
  --variant cifar10_baseline \
  --seeds 1000 \
  --lamb2 0.7
```

List the available variants and options with:

```bash
python train_backbones.py --help
```

### Analyze saved results

Aggregate CSV results into a Markdown table:

```bash
python analyze.py --dir saved_models_medl saved_models --out results_table.md
```

The output file is generated locally and is not required for training.

## Configuration

The recommended `run_feature_combinations.py` runner builds the required JSON
configuration from CLI arguments and writes it to `configs/` for the direct
`main_medl.py`/`main.py` entry points. The `configs/` directory is generated
and intentionally ignored; it does not need to be committed.

The runner also uses the generated config to resume evaluation and verify that
the requested feature combination matches the training configuration.

## Repository layout

- `main_medl.py`: direct M-EDL training/evaluation entry point.
- `run_feature_combinations.py`: feature-combination experiment runner.
- `train_backbones.py`: predefined backbone training variants.
- `main.py`: classical EDL experiment entry point.
- `models/`: M-EDL and evidential model implementations.
- `architectures/`: shared network building blocks.
- `dataset.py`: dataset loading and transforms.
- `analyze.py`: result aggregation.
- `utils/`: metrics, plotting, and I/O helpers.

## Outputs

Training and evaluation outputs are intentionally excluded from version control:

- `saved_models/`: classical EDL checkpoints and results.
- `saved_models_medl/`: M-EDL checkpoints and results.
- `configs/`: generated experiment configurations.
- `results/` and `results_medl/`: generated summaries and tables.
- `wandb/`: local Weights & Biases state.

Before publishing changes, check `git status` and ensure generated datasets,
checkpoints, caches, and local logs are not staged.

## License

M-EDL's own additions are licensed under the [MIT License](../LICENSE). The
upstream Re-EDL source is attributed above; review its repository for any
separate licensing terms before redistribution.
