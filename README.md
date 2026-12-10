# Growing Flowers from Pure Noise (ML II final project, Project 32)

DDPM (linear and cosine noise schedules), DDIM sampling and flow matching, all written from scratch in PyTorch and compared on
**Oxford Flowers-102 (64×64)**: image quality (FID / KID against a held-out test split), sampling cost, ablations and memorization.
Yerevan State University, Machine Learning II.

![Same initial noise, different models and samplers](results/eval/qualitative_same_noise.png)
*Same initial noise for every column. Rows: DDPM cosine and linear (DDIM-10 / DDIM-50) and flow matching (Euler-5 / Euler-20).*

## Main results
Seed 0 (**one training seed only**, 10 000 steps, batch 64, EMA weights), test split, N = 1643 generated images, free Colab T4.
FID is lower-is-better. Reference points with the same protocol: real training images 15.6, PCA-Gaussian baseline 320.7, uniform noise 479.5.

| Model | Sampler, steps | FID | KID (mean ± std over subsets) | s / 1000 images |
|---|---|---|---|---|
| DDPM, cosine schedule | DDIM, 50 | 124.0 | 0.078 ± 0.003 | 243.9 |
| DDPM, linear schedule | DDIM, 50 | 111.6 | 0.067 ± 0.002 | 255.2 |
| Flow matching | Euler, 20 | **56.3** | **0.042 ± 0.003** | **102.9** |

FID against the number of sampling steps:

| sampler steps | cosine DDIM | linear DDIM | flow matching, Euler |
|---|---|---|---|
| 5   |        |        | 69.0 |
| 10  | 151.4  | 164.2  | 56.6 |
| 20  | 129.7  | 127.3  | 56.3 |
| 50  | 124.0  | 111.6  | 56.1 |
| 100 | 125.4  | 110.0  |      |

![FID vs sampling steps](results/eval/fig_fid_vs_steps.png)

Ablations (cosine DDPM, DDIM-50, each a separate run with seed 0): no EMA 136.1 (+12.1), no horizontal flips 126.3 (+2.3),
no self-attention 131.6 (+7.6) vs 124.0 for the full model.

Memorization (generated images closer to a training image than the 5th percentile of test→train distances; ≈5 % expected without copying):
in Inception-feature space 0 % (DDPM cosine), 0 % (DDPM linear) and 0.12 % (flow matching); in pixel space 5.6 %, 5.5 % and 7.2 %.
No evidence of memorization. Full table: [`results/eval/summary.md`](results/eval/summary.md); full discussion in the report.

**Limitation:** every model was trained once (seed 0), so there are no standard deviations over training seeds;
we only interpret large differences (flow matching vs DDPM, EMA, attention), not differences of a few FID points.

| DDPM cosine, DDIM-50 | DDPM linear, DDIM-50 | Flow matching, Euler-20 |
|---|---|---|
| ![](results/eval/cosine_s0_ddim50_grid.png) | ![](results/eval/linear_s0_ddim50_grid.png) | ![](results/eval/flow_s0_euler20_grid.png) |

## Fast generation from ready weights (no training)
The EMA weights (about 69 MB each) of the three models are attached to the GitHub Release `v1.0`
(`cosine_s0_ema.pt`, `linear_s0_ema.pt`, `flow_s0_ema.pt`, checksums in `SHA256SUMS.txt`).

* **Colab:** open [`notebooks/demo_colab.ipynb`](notebooks/demo_colab.ipynb), choose a free T4 GPU and *Run all* (about one minute).
* **Your own computer (Windows, Linux, macOS):** needs **Python 3.11, 3.12 or 3.13** (the pinned packages have no wheels for older or newer versions).
  Commands for Git Bash / Linux / macOS; in Windows PowerShell use `Invoke-WebRequest -OutFile` instead of `curl -L -o`, `venv\Scripts\activate`
  instead of `source venv/bin/activate`, and run the commands one per line (no `&&`).
```bash
git clone https://github.com/arencyya/ml2-project32-flowers.git && cd ml2-project32-flowers
python -m venv venv && source venv/bin/activate      # Windows Git Bash: source venv/Scripts/activate
pip install -r requirements.txt                      # see "Installing torch" below
mkdir weights
for m in flow linear cosine; do curl -L -o weights/${m}_s0_ema.pt https://github.com/arencyya/ml2-project32-flowers/releases/download/v1.0/${m}_s0_ema.pt; done
curl -L -o weights/SHA256SUMS.txt https://github.com/arencyya/ml2-project32-flowers/releases/download/v1.0/SHA256SUMS.txt
(cd weights && sha256sum -c SHA256SUMS.txt)          # macOS: shasum -a 256 -c SHA256SUMS.txt

python src/sample_grid.py --ckpt weights/flow_s0_ema.pt   --out grid_flow.png   --n 16 --steps 20 --seed 1   # flow matching, Euler-20
python src/sample_grid.py --ckpt weights/linear_s0_ema.pt --out grid_linear.png --n 16 --steps 50 --seed 1   # DDPM linear, DDIM-50
python src/sample_grid.py --ckpt weights/cosine_s0_ema.pt --out grid_cosine.png --n 16 --steps 50 --seed 1   # DDPM cosine, DDIM-50
```
The same `--seed` and `--n` give every model the same starting noise, so the grids can be compared tile by tile.
Images are written 8 per row (`--n 16` gives 2 rows). Sampling is deterministic: the same command gives the same PNG.

**Installing torch.** `pip install -r requirements.txt` installs the default torch build from PyPI: on Windows this is **CPU only**
(on Linux it is a CUDA build). The first install downloads a few hundred MB and can take 10-15 minutes on a slow connection.
For an NVIDIA GPU on Windows install the CUDA build first, using the command from <https://pytorch.org/get-started/locally/>, then run
`pip install -r requirements.txt`. Sampling uses the GPU automatically when `torch.cuda.is_available()` is true.

**Speed.** One network call costs about the same for every model, so time is proportional to the number of steps.
Measured on a laptop CPU (Intel i5-12450H, 8 threads, 16 images): flow matching Euler-20 about 22 s, DDPM DDIM-50 about 54 s.

**Scripts that need `runs/<name>/ckpt.pt`.** `src/qualitative_grid.py` and `src/feature_memorization.py` load `runs/<name>/ckpt.pt`,
while the release ships `<name>_ema.pt`. To use the released weights with them, copy each file to that path
(for example `mkdir -p runs/flow_s0 && cp weights/flow_s0_ema.pt runs/flow_s0/ckpt.pt`, the same for `linear_s0` and `cosine_s0`).

## Repository layout
```
src/data.py            download Flowers-102 (torchvision), merge the 3 official splits, 64x64 cache, stratified 70/10/20 split (seed 0)
src/eda.py             EDA figures
src/pca_baseline.py    PCA analysis + PCA-Gaussian generative baseline
src/fid_utils.py       FID / KID (torchmetrics), same function for every method
src/check_fid.py       FID sanity check (real vs real low, noise high)
src/diffusion.py       noise schedules (linear, cosine), forward process, loss, ancestral + DDIM sampling, flow matching (Euler)
src/unet.py            U-Net (17.2 M parameters), time embedding, residual blocks, self-attention
src/train.py           training (EMA, fp16 + GradScaler, checkpoints, resume, seeds, ablation switches)
src/evaluate.py        FID/KID vs the TEST split, timing, pixel-space memorization
src/feature_memorization.py   memorization in Inception-feature space
src/aggregate.py       results/eval/*.json -> summary.csv / summary.md / fig_fid_vs_steps.png
src/sample_grid.py     sample a grid of images from a checkpoint
src/qualitative_grid.py, src/plot_schedules.py   figures for the report
tests/smoke_test.py    CPU smoke tests with fake data
run_queue.sh, restore_and_eval.sh, run_ablations.sh, run_job.sh, make_bundle.sh   Colab job scripts
notebooks/             demo_colab.ipynb (generate from released weights), project32_colab.ipynb (runner for training/evaluation jobs)
results/               eval (JSON, grids, nearest-neighbour figures, summary), eda, pca, train_logs of the ablations
report/                LaTeX source of the report (main.tex, refs.bib, figures/) and main.pdf
```

## Reproducing the experiments (Colab free T4 or any CUDA GPU)
```bash
pip install -r requirements.txt            # Python 3.11-3.13; versions of the Colab session the experiments ran in (see the file)
python src/data.py                      # downloads Flowers-102 (~330 MB), writes data/flowers64.npz and data/split_seed0.json
python src/eda.py && python src/pca_baseline.py
python src/check_fid.py --n 1643        # sanity check: must pass before any model is evaluated
python src/train.py --steps 10000 --batch 64 --objective ddpm --schedule cosine --seed 0 --out runs/cosine_s0
python src/train.py --steps 10000 --batch 64 --objective ddpm --schedule linear --seed 0 --out runs/linear_s0
python src/train.py --steps 10000 --batch 64 --objective flow --seed 0 --out runs/flow_s0     # or: bash run_queue.sh
bash restore_and_eval.sh                # evaluation + step sweeps (FID/KID on the test split), aggregate
ONLY="noema noflip noattn" bash run_ablations.sh
python src/feature_memorization.py --runs cosine_s0:ddim:50 linear_s0:ddim:50 flow_s0:euler:20
python src/aggregate.py --dir results/eval
```
The data are **not** part of the repository (they are downloaded by `src/data.py`). Training uses only the train split (5728 images);
the test split (1643 images) is used only for the final numbers. One training run takes about 1-1.5 h on a free Colab T4.
The scripts assume `/content/project32` as the project directory on Colab.

## Authors
Aren Ghazaryan - Yerevan State University.

## Use of AI assistance
An AI assistant (Claude, Anthropic) was used throughout this project: to write and debug code, to draft the report and the slides, and to launch and
monitor the experiments on Google Colab. The author selected the project, directed the experiments, checked the results against the output files and is
responsible for the content. All models, losses, schedules, samplers and training/evaluation scripts in `src/` were implemented for this project (not copied
from diffusion libraries); PyTorch, torchvision and TorchMetrics (+ torch-fidelity) are used as libraries.

## License
MIT, see `LICENSE`. The Flowers-102 data set has its own terms (see the [Oxford VGG page](https://www.robots.ox.ac.uk/~vgg/data/flowers/102/)); it is not part of this repository.
