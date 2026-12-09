# Project 32 — Growing Flowers from Pure Noise (ML II final project)

DDPM written from scratch on Oxford Flowers-102 (64x64), compared with DDIM and flow matching.
Student project, YSU ML II. Work in progress: main evaluation is done, ablations and report are still open.

## Layout
```
src/data.py            download Flowers-102 (torchvision), merge 3 official splits, 64x64 cache, stratified 70/10/20 split (seed 0)
src/eda.py             EDA figures for the Data section
src/pca_baseline.py    PCA analysis + PCA-Gaussian generative baseline
src/fid_utils.py       FID / KID (torchmetrics), same function for every method
src/check_fid.py       FID sanity check: FID(train,test) low, FID(noise,test) high
src/diffusion.py       noise schedules (linear, cosine), forward process, loss, ancestral + DDIM sampling, flow matching (Euler)
src/unet.py            U-Net (~17.2 M params) with time embedding, residual blocks, self-attention
src/train.py           training (EMA, fp16 + GradScaler, checkpoints, resume, seeds, ablation switches)
src/evaluate.py        FID/KID vs. the TEST split, sampling time per 1000 images, pixel-space memorization check
src/aggregate.py       reads results/eval/*.json -> summary.csv, summary.md, fig_fid_vs_steps.png
src/sample_grid.py     sample grids from a checkpoint
src/plot_schedules.py  alpha-bar / beta figure for Q1
tests/smoke_test.py    CPU smoke tests with fake data
run_queue.sh           training queue (cosine, linear, flow matching)
restore_and_eval.sh    unpack weights, rebuild data cache, evaluate all models + step sweeps, aggregate
run_ablations.sh       ablations: no EMA / no flip / no attention (+ optional extra seeds)
results/eval/          real results: per-run JSON, sample grids, nearest-train-neighbour figures, summary table
```

## Run order (Colab / Kaggle, GPU)
```bash
pip install torchmetrics torch-fidelity
python src/data.py                      # downloads ~330 MB, writes data/flowers64.npz and data/split_seed0.json
python src/eda.py
python src/pca_baseline.py
python src/check_fid.py --n 1000        # must pass before any model is evaluated
python src/train.py --steps 10000 --batch 64 --objective ddpm --schedule cosine --seed 0 --out runs/cosine_s0
python src/train.py --steps 10000 --batch 64 --objective ddpm --schedule linear --seed 0 --out runs/linear_s0
python src/train.py --steps 10000 --batch 64 --objective flow --seed 0 --out runs/flow_s0
                                        # or all three at once: bash run_queue.sh (paths assume /content/project32 on Colab)
bash restore_and_eval.sh                # evaluation + sweeps (needs the saved EMA weights)
ONLY="noema noflip noattn" bash run_ablations.sh
```
Training only sees the train split (5728 images). The test split (1643) is used only for the final numbers;
FID/KID use N = 1643 generated images against the test split.

## Results so far (seed 0, 10 000 steps, batch 64, EMA weights, test split, 1 seed)
FID (lower is better). Sampling time per 1000 images on a free Colab T4: DDIM-50 ≈ 244–255 s, Euler-20 ≈ 103 s.

| sampler steps | cosine DDIM | linear DDIM | flow matching, Euler |
|---|---|---|---|
| 5   |        |        | 69.0 |
| 10  | 151.4  | 164.2  | 56.6 |
| 20  | 129.7  | 127.3  | 56.3 |
| 50  | 124.0  | 111.6  | 56.1 |
| 100 | 125.4  | 110.0  |      |

KID (steps 50 / Euler-20): cosine 0.078 ± 0.003, linear 0.067 ± 0.002, flow 0.042 ± 0.003.
Pixel-space memorization (share of generated images closer to a train image than the 5th percentile of test→train
distances; ~5 % expected without memorization): 5–7 % for DDIM-50 and Euler-20. The 92 % at Euler-5 is an artifact
of blurry samples being close to many images, not memorization.
Full table: `results/eval/summary.md` / `summary.csv`, figure `results/eval/fig_fid_vs_steps.png`.

## Not done yet
Ablations (no EMA / flip / attention), extra seeds (mean ± std), hyper-parameter choice on the validation split,
DDIM at 250/1000 steps, flow at 100 steps, memorization in feature space, report and slides.

## Notes
* `--no_ema`, `--no_flip`, `--no_attn` are the ablation switches.
* Model weights are not in the repo (about 69 MB each); the dataset is downloaded by `src/data.py`.
* Timing was measured on an idle T4; numbers from a busy GPU are not comparable.
