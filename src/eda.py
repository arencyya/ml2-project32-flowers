"""EDA figures for the Data section (all computed on the cached 64x64 images / original sizes).

Usage: python src/eda.py --data data/flowers64.npz --split_file data/split_seed0.json --out outputs/eda
       python src/eda.py --synthetic --out outputs/eda_synthetic     (code test only)
Statistics that depend on pixel values (mean/std image, histograms) use the TRAIN split only.
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_cache, load_split, make_synthetic, stratified_split  # noqa: E402


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name + ".pdf")); fig.savefig(os.path.join(out, name + ".png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/flowers64.npz")
    ap.add_argument("--split_file", default="data/split_seed0.json")
    ap.add_argument("--out", default="outputs/eda")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.synthetic:
        d = make_synthetic(); sp = stratified_split(d["labels"])
    else:
        d = load_cache(a.data); sp = load_split(a.split_file)
    X, y, osz = d["images"], d["labels"], d["orig_sizes"]
    tr = sp["train"]
    rng = np.random.default_rng(0)

    # (1) random images with class ids
    pick = rng.choice(len(X), 24, replace=False)
    fig, axs = plt.subplots(3, 8, figsize=(12, 5))
    for ax, i in zip(axs.ravel(), pick):
        ax.imshow(X[i]); ax.set_title(f"class {y[i]}", fontsize=8); ax.axis("off")
    fig.suptitle("Random images after preprocessing (64x64), with class index")
    save(fig, a.out, "eda_samples")

    # (2) images per class
    cls, cnt = np.unique(y, return_counts=True)
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.bar(cls, cnt)
    ax.set_xlabel("class index"); ax.set_ylabel("number of images")
    ax.set_title(f"Images per class (min {cnt.min()} in class {cls[cnt.argmin()]}, max {cnt.max()} in class {cls[cnt.argmax()]})")
    save(fig, a.out, "eda_class_counts")

    # (3) original size and aspect ratio
    w, h = osz[:, 0], osz[:, 1]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    ax[0].hist(np.minimum(w, h), bins=40); ax[0].set_xlabel("shorter side before resizing (pixels)"); ax[0].set_ylabel("number of images")
    ax[0].set_title("Original image size")
    ax[1].hist(w / h, bins=40); ax[1].set_xlabel("aspect ratio width / height"); ax[1].set_ylabel("number of images")
    ax[1].set_title("Aspect ratio (center crop removes the excess)")
    save(fig, a.out, "eda_sizes")

    # (4) mean image and per-pixel std (train only)
    Xt = X[tr].astype(np.float32) / 255.0
    fig, ax = plt.subplots(1, 2, figsize=(6.5, 3.4))
    ax[0].imshow(Xt.mean(0)); ax[0].set_title("Mean image (train)"); ax[0].axis("off")
    im = ax[1].imshow(Xt.std(0).mean(-1), cmap="viridis"); ax[1].set_title("Pixel std (train, mean over RGB)"); ax[1].axis("off")
    fig.colorbar(im, ax=ax[1], fraction=0.046, label="std (0-1 scale)")
    save(fig, a.out, "eda_mean_std")

    # (5) RGB histograms (train only)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    for ch, c in enumerate(("red", "green", "blue")):
        ax.hist(X[tr][..., ch].ravel(), bins=64, range=(0, 255), histtype="step", color=c, label=c.upper(), density=True)
    ax.set_xlabel("pixel intensity (0-255)"); ax.set_ylabel("density"); ax.set_title("RGB intensity histograms (train)"); ax.legend()
    save(fig, a.out, "eda_rgb_hist")

    stats = {"n_images": int(len(X)), "n_classes": int(len(cls)), "class_min": int(cnt.min()), "class_max": int(cnt.max()),
             "n_train": int(len(sp["train"])), "n_val": int(len(sp["val"])), "n_test": int(len(sp["test"])),
             "orig_short_side_min": int(np.minimum(w, h).min()), "orig_short_side_max": int(np.minimum(w, h).max())}
    print(stats)


if __name__ == "__main__":
    main()
