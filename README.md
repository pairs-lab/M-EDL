M-EDL: Calibrated Confidence for Image Recognition via Multi-Opinion Evidential Learning
===

[Paper (coming soon)]() | [Video](media/MEDL_video.mp4)

<p align="center"><img src="media/teaser.png" width="70%" alt="Confidence of Re-EDL and M-EDL for a clean, a blurred, and an out-of-distribution image"></p>

Re-EDL accepts all three labels at a threshold of 90%, although two of them are wrong. M-EDL reads the
intermediate layers of the same network and lowers the confidence of both wrong labels below 50%.

## Overview

A service that accepts labels above a confidence threshold needs a calibrated confidence, also for corrupted and
out-of-distribution images. Evidential networks provide a confidence in one pass, but most of them apply one prior
strength, the evidence required for high confidence, to every image. M-EDL is a post-hoc method for trained
evidential networks:

- **Theory of the prior strength.** The ideal prior strength of an image makes its confidence equal to the
  probability of a correct label. No prior strength can reduce the part of the error that depends on how the
  evidence is distributed among the classes.
- **Opinions from intermediate layers.** Five layers compare the image with the training images of each class.
  Their opinions are combined with that of the output layer and can correct a wrong label.
- **One prior strength per image.** It grows with the novelty of the image, its distance from the training images.

M-EDL has eight learned parameters, needs one network pass, and leaves the network unchanged.

![overview](media/overview.png)

## Table of Contents

1. [Installation](#installation)
2. [Data](#data)
3. [Run](#run)
4. [Evaluation](#evaluation)
5. [Results](#results)
6. [Code structure](#code-structure)
7. [Acknowledgement](#acknowledgement)
8. [Citation](#citation)
9. [Contact](#contact)

## Installation

Tested on Ubuntu 24.04 with Python 3.12 and PyTorch 2.12. The install check also passes with PyTorch 2.16 on a CPU.
A GPU is only useful for reading the networks.

1. Clone the repository.
   ```bash
   git clone https://github.com/pairs-lab/M-EDL.git && cd M-EDL
   ```
2. Create an environment and install the package.
   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install -e ".[data,dev]"
   ```
3. Check the install. The tests use synthetic images, and the second command checks every formula of the analysis.
   ```bash
   python -m pytest tests -q
   python scripts/check_theory.py
   ```

## Data

1. Download the trained networks from the [Re-EDL repository](https://github.com/MengyuanChen21/Re-EDL) and unpack
   them to `saved_models/`. The experiments use `cifar10-{edl,iedl,redl,reedl}-test/{1000..1004}_best`.
2. Download [CIFAR-10-C](https://zenodo.org/records/2535967) (2.9 GB) and prepare all image sets. CIFAR-10,
   CIFAR-100, and SVHN are downloaded by the script.
   ```bash
   wget https://zenodo.org/records/2535967/files/CIFAR-10-C.tar && tar xf CIFAR-10-C.tar
   python scripts/prepare_data.py CIFAR-10-C data
   ```
3. Read the networks. Every image passes the frozen network once, and all experiments use the stored values
   (136 MB per network, about 3 minutes on a laptop GPU).
   ```bash
   python scripts/extract.py saved_models data outputs reedl_1000      # all runs: {edl,iedl,redl,reedl}_{1000..1004}
   ```

## Run

```python
from medl import PRIOR, fit_medl, fit_set, load

D = load("outputs", "reedl", 1000)             # stored values of the Re-EDL network, training run 1000
medl = fit_medl(fit_set(D), PRIOR["reedl"])    # held-out images and one perturbed copy of each
P, evidence, prior = medl(D["test"])           # probabilities, evidence, and prior strength of every test image
print(medl.numbers)                            # the eight learned parameters
```

The fit takes about 0.3 s on one processor core and never reads a test image.

## Evaluation

```bash
python scripts/evaluate.py outputs reedl 1000    # one network, all methods, about 9 minutes on one core
JOBS=10 scripts/run_all.sh                       # every experiment for all networks in outputs/, no GPU needed
python scripts/make_tables.py --std              # Tables 1 to 5 from results/, with standard deviations
```

`results/` holds the result files of the paper, so `make_tables.py` works without any download.

## Results

Mean over the five public Re-EDL networks on CIFAR-10, in percent. Lower is better for the expected calibration
error (ECE), the negative log-likelihood (NLL), and the Brier score. The corrupted images are CIFAR-10-C
(19 corruptions, 5 severities), which no fit has seen. AUPR measures the separation of clean and
out-of-distribution images. The best value is bold, the second best is underlined.

| Method | Accuracy, clean | ECE, clean | NLL, clean | Brier, clean | Accuracy, corrupted | ECE, corrupted | NLL, corrupted | Brier, corrupted | AUPR, SVHN | AUPR, CIFAR-100 |
|---|---|---|---|---|---|---|---|---|---|---|
| Re-EDL | 90.13 | 5.72 | 42.55 | 16.15 | 76.70 | 15.40 | 104.59 | 38.34 | 89.94 | <ins>88.31</ins> |
| Temperature scaling | 90.13 | 4.49 | 41.86 | 16.42 | 76.70 | 7.62 | 87.42 | 34.79 | 89.38 | 88.20 |
| One tuned prior | 90.13 | 6.98 | 42.76 | 15.68 | 76.70 | 8.28 | 85.78 | 34.06 | 89.94 | <ins>88.31</ins> |
| Isotonic regression | 90.13 | 3.15 | 37.24 | 15.32 | 76.70 | 4.91 | 83.69 | 33.92 | 86.74 | 86.48 |
| Histogram binning | 90.13 | 3.25 | 37.39 | 15.36 | 76.70 | 4.82 | 83.75 | 33.94 | 85.97 | 85.98 |
| PTS | 90.13 | 2.76 | 39.23 | 15.56 | 76.70 | <ins>4.70</ins> | 83.29 | 33.70 | 88.74 | 87.81 |
| Isotonic prior | 90.13 | 3.06 | 40.18 | 15.59 | 76.70 | 4.89 | 84.97 | 33.87 | 87.97 | 87.62 |
| DAC + ETS | 90.13 | 3.15 | 41.67 | 16.06 | 76.70 | 6.14 | 86.38 | 34.40 | **92.87** | 88.24 |
| LATES | <ins>90.47</ins> | <ins>2.60</ins> | <ins>33.14</ins> | <ins>14.72</ins> | 76.20 | 5.06 | <ins>77.43</ins> | <ins>33.42</ins> | 88.68 | 88.27 |
| **M-EDL** | **90.63** | **2.13** | **31.53** | **14.08** | **76.93** | **3.75** | **74.43** | **32.30** | <ins>92.67</ins> | **88.79** |

M-EDL also has the lowest ECE on the EDL, I-EDL, and R-EDL networks. LATES reaches a lower NLL there. On the
Re-EDL networks, DAC + ETS separates SVHN slightly better.

## Code structure

| Module | Contents |
|---|---|
| `medl/method.py` | M-EDL, the fit of its eight parameters, and the variants of the ablation study |
| `medl/opinion.py` | Evidence, class probabilities, and uncertainty of an opinion |
| `medl/fusion.py` | Fusion of several copies of one image |
| `medl/baselines.py` | Temperature scaling, isotonic regression, histogram binning, PTS, DAC + ETS, LATES |
| `medl/metrics.py` | ECE, NLL, Brier score, and reliability diagram |
| `medl/network.py` | The public networks (VGG-16), class distances at five layers, linear probes of LATES |
| `medl/perturb.py` | Twelve perturbations for the fit, none of them a corruption of CIFAR-10-C |
| `medl/data.py` | Stored network outputs and the images of the fit |

| Script | Paper | Contents |
|---|---|---|
| `scripts/evaluate.py` | Tables 1 to 5, Fig. 4 | One network on clean, corrupted, out-of-distribution, and fused images |
| `scripts/analysis.py` | Fig. 3 | Ideal prior strength of real images |
| `scripts/few_images.py` | Fig. 4(c) | Fits with 100 to 2,500 labeled images |
| `scripts/controls.py`, `details.py`, `ensemble.py` | Text | Control experiments, small facts, and the ensemble of five networks |
| `scripts/fresh_images.py` | Text | Test on images 4,001 to 6,000 of CIFAR-10-C |
| `scripts/equal_inputs.py` | Text | LATES and M-EDL with the same statistics |
| `scripts/figure_data.py`, `plot_data.py`, `timing.py` | Figs. 1 to 5 | Images and values of the figures, time of every step |
| `scripts/check_theory.py` | Propositions 1 to 3 | Numerical check of every formula |

Implementation notes:

- The keys `g0`, `g`, `b0`, and `b1` in the result files are the symbols g<sub>0</sub>, g<sub>1</sub> to
  g<sub>5</sub>, β<sub>0</sub>, and β<sub>1</sub> of the paper.
- `perturbed` images belong to the fit, and `corrupted` images (CIFAR-10-C) belong to the test.
- [`thesis/`](thesis/) holds the code of the bachelor thesis from which this project started.

## Acknowledgement

This work builds on the networks and the code of [Re-EDL](https://github.com/MengyuanChen21/Re-EDL). The compared
methods follow the public code or the papers of [PTS](https://arxiv.org/abs/2102.12182),
[DAC](https://arxiv.org/abs/2302.05118), [ETS](https://arxiv.org/abs/2003.07329), and
[LATES](https://arxiv.org/abs/2211.10193). The corrupted images are
[CIFAR-10-C](https://github.com/hendrycks/robustness). We thank the authors for releasing their work.

## Citation

```bibtex
@misc{medl2026,
  title   = {{M-EDL}: Calibrated Confidence for Image Recognition via Multi-Opinion Evidential Learning},
  author  = {Nguyen Duc Khanh, Huyen and HoangVan, Xiem and Nguyen Canh, Thanh},
  year    = {2026},
  note    = {Manuscript in preparation}
}
```

## Contact

For questions or bug reports, please open an issue.
