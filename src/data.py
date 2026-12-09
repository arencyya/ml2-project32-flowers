"""Data utilities: load Oxford Flowers-102, split, preprocess to 64x64 uint8.

Design decisions (each one is justified in the report, Data section 3.2):
  * all three official splits are merged (8,189 images) and re-split by us;
  * stratified split 70/10/20 per class, seed 0, indices saved to a JSON file;
  * shorter side resized to 64 (bicubic), then center crop 64x64;
  * images stored as uint8 (N, 64, 64, 3); scaling to [-1, 1] happens on the fly;
  * horizontal flip is applied on the fly and ONLY to train batches.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMG_SIZE = 64


def preprocess_image(img: Image.Image, size: int = IMG_SIZE) -> np.ndarray:
    """Resize shorter side to `size` (bicubic) and center-crop to size x size."""
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = max(size, round(w * scale)), max(size, round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left, top = (new_w - size) // 2, (new_h - size) // 2
    img = img.crop((left, top, left + size, top + size))
    return np.asarray(img, dtype=np.uint8)


def build_cache(root: str, out_npz: str, size: int = IMG_SIZE) -> None:
    """Download Flowers-102 via torchvision, merge the 3 official splits, cache as npz."""
    from torchvision.datasets import Flowers102

    images, labels, orig_sizes = [], [], []
    for split in ("train", "val", "test"):
        ds = Flowers102(root=root, split=split, download=True)
        for img, y in ds:
            orig_sizes.append(img.size)  # (w, h)
            images.append(preprocess_image(img, size))
            labels.append(int(y))
    images = np.stack(images)
    labels = np.asarray(labels, dtype=np.int64)
    orig_sizes = np.asarray(orig_sizes, dtype=np.int64)
    assert len(images) == 8189, f"expected 8189 images, got {len(images)}"
    np.savez_compressed(out_npz, images=images, labels=labels, orig_sizes=orig_sizes)
    print(f"saved {out_npz}: images {images.shape}, classes {len(set(labels.tolist()))}")


def load_cache(npz_path: str) -> dict:
    d = np.load(npz_path)
    return {k: d[k] for k in d.files}


def stratified_split(labels: np.ndarray, fractions=(0.7, 0.1, 0.2), seed: int = 0) -> dict:
    """Per-class shuffle, then cut by fractions. Returns {'train':[...], 'val':[...], 'test':[...]}."""
    assert abs(sum(fractions) - 1.0) < 1e-9
    rng = np.random.default_rng(seed)
    out = {"train": [], "val": [], "test": []}
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(fractions[0] * n))
        n_va = int(round(fractions[1] * n))
        out["train"] += idx[:n_tr].tolist()
        out["val"] += idx[n_tr:n_tr + n_va].tolist()
        out["test"] += idx[n_tr + n_va:].tolist()
    for k in out:
        out[k] = np.asarray(sorted(out[k]), dtype=np.int64)
    return out


def save_split(split: dict, path: str, meta: dict | None = None) -> None:
    payload = {"meta": meta or {}, **{k: np.asarray(v).tolist() for k, v in split.items()}}
    Path(path).write_text(json.dumps(payload))


def load_split(path: str) -> dict:
    d = json.loads(Path(path).read_text())
    return {k: np.asarray(d[k], dtype=np.int64) for k in ("train", "val", "test")}


def check_split(split: dict, n_total: int) -> None:
    """Sanity checks: disjoint and exhaustive."""
    a, b, c = (set(split[k].tolist()) for k in ("train", "val", "test"))
    assert not (a & b) and not (a & c) and not (b & c), "splits overlap"
    assert len(a | b | c) == n_total, "splits do not cover all images"


def to_float(x_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 NHWC or NCHW-agnostic helper: expects NCHW uint8 -> float in [-1, 1]."""
    return x_uint8.float() / 127.5 - 1.0


def to_uint8(x: torch.Tensor) -> torch.Tensor:
    """float in [-1, 1] NCHW -> uint8 NCHW."""
    return ((x.clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def nhwc_to_nchw(a: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(a).permute(0, 3, 1, 2).contiguous()


def get_batch(x_uint8_nchw: torch.Tensor, idx: torch.Tensor, flip: bool,
              generator: torch.Generator | None = None) -> torch.Tensor:
    """Take a batch from a resident uint8 tensor, scale to [-1,1], optional random h-flip."""
    x = to_float(x_uint8_nchw[idx])
    if flip:
        mask = torch.rand(x.shape[0], device=x.device, generator=generator) < 0.5
        x = torch.where(mask[:, None, None, None], x.flip(-1), x)
    return x


def make_synthetic(n_per_class: int = 30, n_classes: int = 6, size: int = IMG_SIZE, seed: int = 0) -> dict:
    """Tiny fake 'flowers' (colored petals on a green background) for code tests ONLY.

    Not real data: used so that the pipeline can be smoke-tested without internet/GPU.
    """
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size]
    images, labels = [], []
    for c in range(n_classes):
        base_hue = np.array([[1, .2, .2], [.2, .3, 1], [1, .9, .2], [.8, .2, 1], [1, .5, .1], [.9, .9, .9]][c % 6])
        for _ in range(n_per_class):
            img = np.zeros((size, size, 3), dtype=np.float32)
            img[:] = np.array([0.15, 0.35 + 0.1 * rng.random(), 0.15])
            cx, cy = size / 2 + rng.normal(0, 3, 2)
            r = rng.uniform(8, 14)
            n_petals = 5 + c % 4
            ang = np.arctan2(yy - cy, xx - cx)
            dist = np.hypot(yy - cy, xx - cx)
            petal = dist < r * (1 + 0.5 * np.abs(np.cos(n_petals * ang / 2)))
            img[petal] = np.clip(base_hue + rng.normal(0, 0.05, 3), 0, 1)
            img[dist < r * 0.35] = np.array([1.0, 0.85, 0.1])
            img += rng.normal(0, 0.02, img.shape)
            images.append((np.clip(img, 0, 1) * 255).astype(np.uint8))
            labels.append(c)
    images = np.stack(images)
    labels = np.asarray(labels, dtype=np.int64)
    orig = np.stack([rng.integers(500, 700, len(images)), rng.integers(500, 700, len(images))], 1)
    return {"images": images, "labels": labels, "orig_sizes": orig}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Build 64x64 cache + stratified split for Flowers-102")
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--cache", default="data/flowers64.npz")
    ap.add_argument("--split_file", default="data/split_seed0.json")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    Path(a.cache).parent.mkdir(parents=True, exist_ok=True)
    if not Path(a.cache).exists():
        build_cache(a.root, a.cache)
    d = load_cache(a.cache)
    sp = stratified_split(d["labels"], seed=a.seed)
    check_split(sp, len(d["labels"]))
    save_split(sp, a.split_file, meta={"fractions": [0.7, 0.1, 0.2], "seed": a.seed, "stratified": True})
    print({k: len(v) for k, v in sp.items()})
