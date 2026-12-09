"""FID sanity check (to-do, Phase 1): FID(train, test) must be LOW, FID(pure noise, test) must be HIGH.

Usage: python src/check_fid.py --data data/flowers64.npz --split_file data/split_seed0.json --n 1000
       python src/check_fid.py --synthetic --n 100      (code test only)
Also checks the PCA-Gaussian baseline if outputs/pca/pca_gauss_samples_uint8.npy exists.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_cache, load_split, make_synthetic, nhwc_to_nchw, stratified_split  # noqa: E402
from fid_utils import compute_fid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/flowers64.npz")
    ap.add_argument("--split_file", default="data/split_seed0.json")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=1000, help="same N for every comparison")
    ap.add_argument("--pca_samples", default="outputs/pca/pca_gauss_samples_uint8.npy")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    if a.synthetic:
        d = make_synthetic(); sp = stratified_split(d["labels"])
    else:
        d = load_cache(a.data); sp = load_split(a.split_file)
    rng = np.random.default_rng(0)
    pick = lambda idx: nhwc_to_nchw(d["images"][rng.choice(idx, min(a.n, len(idx)), replace=False)])
    tr, te = pick(sp["train"]), pick(sp["test"])
    noise = torch.randint(0, 256, tr.shape, dtype=torch.uint8)
    res = {"FID(train, test)": compute_fid(te, tr, a.device),
           "FID(uniform noise, test)": compute_fid(te, noise, a.device)}
    if os.path.exists(a.pca_samples):
        pcs = nhwc_to_nchw(np.load(a.pca_samples)[: a.n])
        res["FID(PCA-Gaussian, test)"] = compute_fid(te, pcs, a.device)
    for k, v in res.items():
        print(f"{k:28s} {v:9.2f}")
    assert res["FID(train, test)"] < res["FID(uniform noise, test)"], "sanity check FAILED: check the FID pipeline"
    print("sanity check passed: real-vs-real is much lower than noise-vs-real")


if __name__ == "__main__":
    main()
