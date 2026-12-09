"""Smoke tests (CPU, a couple of minutes). Run: python tests/smoke_test.py

Checks the claims the code relies on, using FAKE data only (the real dataset is not reachable from the
sandbox). Passing this does NOT replace the real experiments; it only catches bugs before the expensive runs.
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from data import check_split, get_batch, make_synthetic, nhwc_to_nchw, stratified_split  # noqa: E402
from diffusion import FlowMatching, GaussianDiffusion, make_betas  # noqa: E402
from train import main as train_main, load_for_sampling  # noqa: E402
from unet import UNet, count_params  # noqa: E402


def ok(name):
    print(f"[ok] {name}", flush=True)


def test_schedules():
    for s in ("linear", "cosine"):
        b = make_betas(s, 1000)
        abar = torch.cumprod(1 - b, 0)
        assert (b > 0).all() and (b < 1).all()
        assert (abar[1:] < abar[:-1]).all(), "abar must decrease"
        print(f"   {s}: abar[0]={abar[0]:.5f} abar[T-1]={abar[-1]:.2e}")
        assert abar[-1] < 1e-2, "x_T must be almost pure noise"
    ok("schedules monotone, abar_T ~ 0")


def test_forward_is_gaussian_at_T():
    d = make_synthetic()
    x0 = nhwc_to_nchw(d["images"][:64]).float() / 127.5 - 1
    for s in ("linear", "cosine"):
        diff = GaussianDiffusion(make_betas(s, 1000))
        xT = diff.q_sample(x0, torch.full((64,), 999))
        m, v = xT.mean().item(), xT.var().item()
        print(f"   {s}: x_T mean={m:.3f} var={v:.3f}")
        assert abs(m) < 0.1 and abs(v - 1) < 0.1
    ok("x_T ~ N(0, 1)")


def test_unet_shapes():
    net = UNet(base=32, ch_mults=(1, 2, 2), attn_resolutions=(16,))
    x = torch.randn(2, 3, 64, 64)
    y = net(x, torch.tensor([0, 999]))
    assert y.shape == x.shape
    net2 = UNet(base=64)
    print(f"   small params={count_params(net)/1e6:.2f}M  default params={count_params(net2)/1e6:.2f}M")
    ok("U-Net output shape = input shape")


def test_split():
    d = make_synthetic(n_per_class=40, n_classes=6)
    sp = stratified_split(d["labels"], seed=0)
    check_split(sp, len(d["labels"]))
    sp2 = stratified_split(d["labels"], seed=0)
    assert all((sp[k] == sp2[k]).all() for k in sp)
    for k in sp:
        print(f"   {k}: {len(sp[k])}")
    ok("split disjoint, exhaustive, reproducible")


def test_train_and_sample():
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "run")
        train_main(["--synthetic", "--steps", "300", "--batch", "16", "--base", "32", "--mults", "1,2,2",
                    "--T", "100", "--schedule", "cosine", "--out", out, "--save_every", "300",
                    "--log_every", "50", "--device", "cpu", "--lr", "5e-4", "--ema_decay", "0.99"])
        import csv
        rows = list(csv.DictReader(open(os.path.join(out, "log.csv"))))
        l0, l1 = float(rows[0]["loss"]), float(rows[-1]["loss"])
        print(f"   loss {l0:.4f} -> {l1:.4f}")
        assert l1 < l0, "loss should decrease"
        model, args = load_for_sampling(os.path.join(out, "ckpt.pt"), "cpu")
        diff = GaussianDiffusion(make_betas("cosine", 100))
        g = torch.Generator().manual_seed(0)
        x_ddpm = diff.sample_ddpm(model, (4, 3, 64, 64), generator=g)
        x_ddim = diff.sample_ddim(model, (4, 3, 64, 64), num_steps=10, eta=0.0, generator=torch.Generator().manual_seed(0))
        x_ddim2 = diff.sample_ddim(model, (4, 3, 64, 64), num_steps=10, eta=0.0, generator=torch.Generator().manual_seed(0))
        assert x_ddpm.shape == (4, 3, 64, 64) and torch.isfinite(x_ddpm).all()
        assert torch.allclose(x_ddim, x_ddim2), "DDIM (eta=0) must be deterministic given the same noise"
        ok("training reduces loss; DDPM and DDIM sampling run; DDIM deterministic")


def test_flow():
    net = UNet(base=32, ch_mults=(1, 2, 2), attn_resolutions=())
    fm = FlowMatching()
    x1 = torch.rand(4, 3, 64, 64) * 2 - 1
    l = fm.loss(net, x1)
    assert torch.isfinite(l)
    s = fm.sample_euler(net, (2, 3, 64, 64), num_steps=3)
    assert s.shape == (2, 3, 64, 64)
    ok("flow matching loss and Euler sampler run")


def test_flip_train_only_semantics():
    x = torch.arange(2 * 3 * 4 * 4, dtype=torch.uint8).reshape(2, 3, 4, 4)
    idx = torch.tensor([0, 1])
    a = get_batch(x, idx, flip=False)
    assert torch.allclose(a, x.float() / 127.5 - 1)
    ok("no flip when flip=False (use for val/test)")


if __name__ == "__main__":
    torch.manual_seed(0)
    test_schedules()
    test_forward_is_gaussian_at_T()
    test_unet_shapes()
    test_split()
    test_flip_train_only_semantics()
    test_flow()
    test_train_and_sample()
    print("ALL SMOKE TESTS PASSED")
