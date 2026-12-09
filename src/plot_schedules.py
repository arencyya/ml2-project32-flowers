"""Figure: abar_t and beta_t for the linear and cosine schedules (Q1). Output: outputs/fig_schedules.pdf"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from diffusion import make_betas  # noqa: E402


def main(out="outputs/fig_schedules.pdf", T=1000):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for s, c in (("linear", "tab:blue"), ("cosine", "tab:orange")):
        b = make_betas(s, T)
        abar = torch.cumprod(1 - b, 0)
        ax[0].plot(range(1, T + 1), abar.numpy(), color=c, label=s)
        ax[1].plot(range(1, T + 1), b.numpy(), color=c, label=s)
    ax[0].set_xlabel("diffusion step t"); ax[0].set_ylabel(r"$\bar\alpha_t$ (signal fraction)")
    ax[0].set_title(r"Cumulative signal $\bar\alpha_t$"); ax[0].legend()
    ax[1].set_xlabel("diffusion step t"); ax[1].set_yscale("log"); ax[1].set_ylabel(r"noise variance $\beta_t$ (log scale)")
    ax[1].set_title(r"Per-step noise $\beta_t$"); ax[1].legend()
    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out); fig.savefig(out.replace(".pdf", ".png"), dpi=150)
    print("saved", out)


if __name__ == "__main__":
    main()
