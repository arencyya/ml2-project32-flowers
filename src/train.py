"""Training script for DDPM / flow matching on 64x64 Flowers-102 (or a synthetic stand-in for tests).

Example (Colab, after `python src/data.py`):
  python src/train.py --objective ddpm --schedule cosine --steps 60000 --batch 64 --seed 0 --out runs/ddpm_cosine_s0

Everything that matters for the report is recorded in <out>/args.json and <out>/log.csv.
Ablation switches: --no_ema (sample with raw weights), --no_flip, --no_attn, --schedule linear|cosine.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import get_batch, load_cache, load_split, make_synthetic, nhwc_to_nchw, to_uint8  # noqa: E402
from diffusion import FlowMatching, GaussianDiffusion, make_betas  # noqa: E402
from unet import UNet, count_params  # noqa: E402


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class EMA:
    """Exponential moving average of weights, with the usual warm-up of the decay."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval().requires_grad_(False)
        self.n = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.n += 1
        d = min(self.decay, (1 + self.n) / (10 + self.n))
        for s, p in zip(self.shadow.parameters(), model.parameters()):
            s.mul_(d).add_(p.detach(), alpha=1 - d)
        for sb, b in zip(self.shadow.buffers(), model.buffers()):
            sb.copy_(b)


def build_model(args) -> UNet:
    attn = () if args.no_attn else tuple(int(r) for r in args.attn_res.split(",") if r)
    return UNet(img_size=64, base=args.base, ch_mults=tuple(int(m) for m in args.mults.split(",")),
                num_res=args.num_res, attn_resolutions=attn, dropout=args.dropout)


def load_train_tensor(args) -> torch.Tensor:
    if args.synthetic:
        d = make_synthetic()
        idx = np.arange(len(d["labels"]))
    else:
        d = load_cache(args.data)
        idx = load_split(args.split_file)["train"]  # ONLY the train split is used for training
    return nhwc_to_nchw(d["images"][idx])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/flowers64.npz")
    p.add_argument("--split_file", default="data/split_seed0.json")
    p.add_argument("--synthetic", action="store_true", help="use fake data (code tests only)")
    p.add_argument("--objective", choices=["ddpm", "flow"], default="ddpm")
    p.add_argument("--schedule", choices=["linear", "cosine"], default="cosine")
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema_decay", type=float, default=0.9999)
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--no_flip", action="store_true")
    p.add_argument("--no_attn", action="store_true")
    p.add_argument("--base", type=int, default=64)
    p.add_argument("--mults", default="1,2,2,4")
    p.add_argument("--num_res", type=int, default=2)
    p.add_argument("--attn_res", default="16")
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/debug")
    p.add_argument("--save_every", type=int, default=5000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "args.json").write_text(json.dumps(vars(args), indent=2))
    set_seed(args.seed)
    dev = torch.device(args.device)

    x_train = load_train_tensor(args).to(dev)
    model = build_model(args).to(dev)
    ema = EMA(model, args.ema_decay)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    diff = GaussianDiffusion(make_betas(args.schedule, args.T), dev) if args.objective == "ddpm" else None
    flow = FlowMatching(dev) if args.objective == "flow" else None
    print(f"device={dev} train_images={len(x_train)} params={count_params(model)/1e6:.2f}M", flush=True)

    step, ckpt_path = 0, out / "ckpt.pt"
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=dev)
        model.load_state_dict(ck["model"]); ema.shadow.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        ema.n, step = ck["ema_n"], ck["step"]
        print(f"resumed from step {step}", flush=True)

    g = torch.Generator(device=dev); g.manual_seed(args.seed + step)
    log_f = open(out / "log.csv", "a", newline="")
    log = csv.writer(log_f)
    if step == 0:
        log.writerow(["step", "loss", "sec"])
    # mixed precision: bf16 only on Ampere+ (T4 has no bf16 tensor cores -> very slow); fp16 + GradScaler otherwise
    use_amp = dev.type == "cuda"
    bf16_ok = use_amp and torch.cuda.get_device_capability(dev)[0] >= 8
    amp_dtype = torch.bfloat16 if bf16_ok else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and not bf16_ok))
    print(f"amp={'bf16' if bf16_ok else 'fp16+scaler' if use_amp else 'off'}", flush=True)
    t0, run_loss = time.time(), 0.0
    model.train()
    while step < args.steps:
        idx = torch.randint(0, len(x_train), (args.batch,), device=dev, generator=g)
        x = get_batch(x_train, idx, flip=not args.no_flip, generator=g)
        with torch.autocast(device_type=dev.type, dtype=amp_dtype, enabled=use_amp):
            loss = diff.loss(model, x) if diff is not None else flow.loss(model, x)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model)
        step += 1
        run_loss += loss.item()
        if step % args.log_every == 0:
            log.writerow([step, run_loss / args.log_every, round(time.time() - t0, 1)]); log_f.flush()
            print(f"step {step} loss {run_loss/args.log_every:.4f} ({time.time()-t0:.0f}s)", flush=True)
            run_loss = 0.0
        if step % args.save_every == 0 or step == args.steps:
            torch.save({"model": model.state_dict(), "ema": ema.shadow.state_dict(), "opt": opt.state_dict(),
                        "ema_n": ema.n, "step": step, "args": vars(args)}, ckpt_path)
    log_f.close()
    print("done", flush=True)


@torch.no_grad()
def load_for_sampling(ckpt_path: str, device: str, use_ema: bool = True):
    """Load a checkpoint; returns (model_in_eval_mode, args_dict). Respects --no_ema ablation if use_ema=False."""
    ck = torch.load(ckpt_path, map_location=device)
    a = argparse.Namespace(**ck["args"])
    model = build_model(a).to(device)
    model.load_state_dict(ck["ema"] if (use_ema and not a.no_ema) else ck["model"])
    return model.eval(), ck["args"]


if __name__ == "__main__":
    main()
