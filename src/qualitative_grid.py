"""Qualitative figure: the SAME initial noise pushed through every model / sampler (fair visual comparison).

Rows: cosine DDIM 10 and 50, linear DDIM 10 and 50, flow Euler 5 and 20 steps. Columns: the same 8 noise seeds.
Usage: python src/qualitative_grid.py --out outputs/eval/qualitative_same_noise.png
"""
import argparse, os, sys
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torchvision.utils import make_grid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_for_sampling  # noqa: E402
from diffusion import GaussianDiffusion, FlowMatching, make_betas  # noqa: E402
from data import to_uint8  # noqa: E402

ROWS = [("cosine_s0", "ddim", 10), ("cosine_s0", "ddim", 50), ("linear_s0", "ddim", 10), ("linear_s0", "ddim", 50),
        ("flow_s0", "euler", 5), ("flow_s0", "euler", 20)]


@torch.no_grad()
def sample(model, ta, smp, steps, n, seed, dev):
    g = torch.Generator(device=dev); g.manual_seed(seed)  # first draw = initial noise, identical for all rows
    if ta["objective"] == "ddpm":
        return GaussianDiffusion(make_betas(ta["schedule"], ta["T"]), dev).sample_ddim(model, (n, 3, 64, 64), num_steps=steps, generator=g)
    return FlowMatching(dev).sample_euler(model, (n, 3, 64, 64), num_steps=steps, generator=g)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="outputs/eval/qualitative_same_noise.png"); ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--seed", type=int, default=123); ap.add_argument("--runs_dir", default="runs")
    ap.add_argument("--rows", nargs="*", help="override rows as run:sampler:steps")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [tuple([r.split(":")[0], r.split(":")[1], int(r.split(":")[2])]) for r in a.rows] if a.rows else ROWS
    fig, axes = plt.subplots(len(rows), 1, figsize=(a.n * 1.3, len(rows) * 1.45))
    axes = [axes] if len(rows) == 1 else axes
    cache = {}
    for ax, (name, smp, st) in zip(axes, rows):
        if name not in cache: cache[name] = load_for_sampling(f"{a.runs_dir}/{name}/ckpt.pt", dev)
        m, ta = cache[name]
        x = to_uint8(sample(m, ta, smp, st, a.n, a.seed, dev)).cpu().float() / 255
        ax.imshow(make_grid(x, nrow=a.n, padding=1).permute(1, 2, 0).numpy()); ax.set_xticks([]); ax.set_yticks([])
        ax.set_ylabel(f"{name.split('_')[0]}\n{smp} {st}", rotation=0, ha="right", va="center", fontsize=9)
    fig.suptitle("Same initial noise, different models / samplers", fontsize=10)
    fig.tight_layout(); fig.savefig(a.out, dpi=170); print("saved", a.out)


if __name__ == "__main__":
    main()
