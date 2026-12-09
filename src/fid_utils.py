"""FID / KID wrappers around torchmetrics (Inception-v3 pool features, 2048-d).

All numbers in the report must come from these functions so that every method is evaluated identically:
 * inputs are uint8 tensors, shape (N, 3, 64, 64); torchmetrics resizes them to 299x299 internally;
 * `real` = the TEST split (or train split for the sanity check), `fake` = N generated images;
 * N must be the same for all methods that are compared (FID is biased for small N).
The Inception weights are downloaded on first use (needs internet; works on Colab/Kaggle).
"""
from __future__ import annotations

import torch


def _batches(x: torch.Tensor, bs: int):
    for i in range(0, len(x), bs):
        yield x[i:i + bs]


@torch.no_grad()
def compute_fid(real_uint8: torch.Tensor, fake_uint8: torch.Tensor, device: str = "cpu", batch: int = 100) -> float:
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)
    for b in _batches(real_uint8, batch):
        fid.update(b.to(device), real=True)
    for b in _batches(fake_uint8, batch):
        fid.update(b.to(device), real=False)
    return float(fid.compute())


@torch.no_grad()
def compute_kid(real_uint8: torch.Tensor, fake_uint8: torch.Tensor, device: str = "cpu", batch: int = 100,
                subset_size: int = 500, subsets: int = 50) -> tuple[float, float]:
    """KID mean and std; less biased than FID for small N (suggested for the 1,640-image test set)."""
    from torchmetrics.image.kid import KernelInceptionDistance

    subset_size = min(subset_size, len(real_uint8), len(fake_uint8))
    kid = KernelInceptionDistance(subset_size=subset_size, subsets=subsets, normalize=False).to(device)
    for b in _batches(real_uint8, batch):
        kid.update(b.to(device), real=True)
    for b in _batches(fake_uint8, batch):
        kid.update(b.to(device), real=False)
    m, s = kid.compute()
    return float(m), float(s)
