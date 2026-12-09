"""PCA baseline: (a) PCA analysis on flattened 64x64x3 vectors, (b) PCA-based Gaussian generative model.

PCA is fitted on the TRAIN split only. The generative baseline samples z ~ N(0, diag(lambda_1..lambda_d)) in the
PCA space, maps back with x = mean + z @ components, and clips to [0, 1]. Its FID is computed with the same
function and the same number of samples as for the diffusion models (see fid_utils.py).

Usage: python src/pca_baseline.py --data data/flowers64.npz --split_file data/split_seed0.json --out outputs/pca
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_cache, load_split, make_synthetic, stratified_split  # noqa: E402


def flatten01(x_uint8: np.ndarray) -> np.ndarray:
    return x_uint8.reshape(len(x_uint8), -1).astype(np.float32) / 255.0


def fit_pca(Xtrain: np.ndarray) -> dict:
    """Full PCA via SVD of the centered train matrix. Returns mean, components (k x D), eigenvalues (k)."""
    mean = Xtrain.mean(0)
    U, S, Vt = np.linalg.svd(Xtrain - mean, full_matrices=False)
    ev = (S ** 2) / (len(Xtrain) - 1)
    return {"mean": mean, "components": Vt, "eigvals": ev}


def components_for(var_frac: float, eigvals: np.ndarray) -> int:
    return int(np.searchsorted(np.cumsum(eigvals) / eigvals.sum(), var_frac) + 1)


def reconstruct(pca: dict, X: np.ndarray, d: int) -> np.ndarray:
    V = pca["components"][:d]
    return (X - pca["mean"]) @ V.T @ V + pca["mean"]


def sample_gaussian(pca: dict, n: int, d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, d)).astype(np.float32) * np.sqrt(pca["eigvals"][:d]).astype(np.float32)
    x = pca["mean"] + z @ pca["components"][:d]
    return np.clip(x, 0, 1)


def to_uint8_images(x01: np.ndarray, size: int = 64) -> np.ndarray:
    return (x01.reshape(-1, size, size, 3) * 255).round().astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/flowers64.npz")
    ap.add_argument("--split_file", default="data/split_seed0.json")
    ap.add_argument("--out", default="outputs/pca")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--var_frac", type=float, default=0.95, help="variance fraction that fixes d for sampling")
    ap.add_argument("--n_samples", type=int, default=5000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.synthetic:
        d = make_synthetic(); sp = stratified_split(d["labels"])
    else:
        d = load_cache(a.data); sp = load_split(a.split_file)
    X, y = flatten01(d["images"]), d["labels"]
    tr, te = sp["train"], sp["test"]
    pca = fit_pca(X[tr])
    ev = pca["eigvals"]
    cum = np.cumsum(ev) / ev.sum()
    k90, k95, k99 = (components_for(f, ev) for f in (0.90, 0.95, 0.99))
    print(f"components for 90/95/99% variance: {k90}/{k95}/{k99} (of {len(ev)} possible)")

    # scree + cumulative variance
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    nshow = min(200, len(ev))
    ax[0].plot(range(1, nshow + 1), ev[:nshow]); ax[0].set_yscale("log")
    ax[0].set_xlabel("component index"); ax[0].set_ylabel("eigenvalue (variance, log scale)"); ax[0].set_title("Scree plot (train PCA)")
    ax[1].plot(range(1, len(ev) + 1), cum)
    for f, k in ((0.9, k90), (0.95, k95), (0.99, k99)):
        ax[1].axhline(f, color="gray", ls=":", lw=0.8); ax[1].axvline(k, color="gray", ls=":", lw=0.8)
        ax[1].text(k, f - 0.06, f"{int(f*100)}%: {k}", fontsize=8)
    ax[1].set_xscale("log"); ax[1].set_xlabel("number of components d (log scale)"); ax[1].set_ylabel("cumulative explained variance")
    ax[1].set_title("Cumulative explained variance")
    fig.tight_layout(); fig.savefig(f"{a.out}/pca_scree.pdf"); fig.savefig(f"{a.out}/pca_scree.png", dpi=150); plt.close(fig)

    # 2-D projection colored by class
    Z = (X[tr] - pca["mean"]) @ pca["components"][:2].T
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=y[tr], s=4, cmap="nipy_spectral")
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2"); ax.set_title("First two principal components (train)")
    fig.colorbar(sc, ax=ax, label="class index")
    fig.tight_layout(); fig.savefig(f"{a.out}/pca_2d.pdf"); fig.savefig(f"{a.out}/pca_2d.png", dpi=150); plt.close(fig)

    # reconstruction error (train and test) vs d
    ds = sorted(set([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, len(ev)]) & set(range(1, len(ev) + 1)))
    err = {s: [] for s in ("train", "test")}
    for s, idx in (("train", tr), ("test", te)):
        for dd in ds:
            err[s].append(float(((reconstruct(pca, X[idx], dd) - X[idx]) ** 2).mean()))
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for s in err:
        ax.plot(ds, err[s], marker="o", label=s)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("number of components d"); ax.set_ylabel("reconstruction MSE (0-1 pixel scale)")
    ax.set_title("PCA reconstruction error"); ax.legend()
    fig.tight_layout(); fig.savefig(f"{a.out}/pca_recon_error.pdf"); fig.savefig(f"{a.out}/pca_recon_error.png", dpi=150); plt.close(fig)

    # generative samples at d = components for var_frac
    dsamp = components_for(a.var_frac, ev)
    S = to_uint8_images(sample_gaussian(pca, a.n_samples, dsamp, seed=0))
    np.save(f"{a.out}/pca_gauss_samples_uint8.npy", S)
    fig, axs = plt.subplots(2, 8, figsize=(12, 3.4))
    for ax_, im in zip(axs.ravel(), S[:16]):
        ax_.imshow(im); ax_.axis("off")
    fig.suptitle(f"PCA-Gaussian baseline samples (d = {dsamp}, {int(a.var_frac*100)}% variance)")
    fig.tight_layout(); fig.savefig(f"{a.out}/pca_gauss_samples.pdf"); fig.savefig(f"{a.out}/pca_gauss_samples.png", dpi=150); plt.close(fig)

    json.dump({"k90": k90, "k95": k95, "k99": k99, "d_sampling": dsamp, "recon_mse": {"d": ds, **err}},
              open(f"{a.out}/pca_summary.json", "w"), indent=1)
    print("saved to", a.out)


if __name__ == "__main__":
    main()
