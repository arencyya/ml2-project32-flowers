"""Evaluate one checkpoint: FID / KID vs the TEST split, sampling time, and memorization (nearest train neighbour).

Usage:
  python src/evaluate.py --ckpt runs/cosine_s0/ckpt.pt --sampler ddim --steps 50 --n 1643 --name cosine_s0_ddim50
  python src/evaluate.py --ckpt runs/flow_s0/ckpt.pt --sampler euler --steps 20 --n 1643 --name flow_s0_euler20
  (ddpm = full ancestral sampling over all T steps; slow, use a smaller --n only for a timing estimate)
Writes outputs/eval/<name>.json, outputs/eval/<name>_grid.png and outputs/eval/<name>_nn.png.
Every method is compared with the same N and the same test set (see fid_utils.py).
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np
import torch
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_for_sampling  # noqa: E402
from diffusion import GaussianDiffusion, FlowMatching, make_betas  # noqa: E402
from data import load_cache, load_split, nhwc_to_nchw, to_uint8, to_float  # noqa: E402
from fid_utils import compute_fid, compute_kid  # noqa: E402


@torch.no_grad()
def generate(model, targs, sampler, steps, n, dev, seed, batch=250):
    g = torch.Generator(device=dev); g.manual_seed(seed)
    diff = GaussianDiffusion(make_betas(targs["schedule"], targs["T"]), dev) if targs["objective"] == "ddpm" else None
    flow = FlowMatching(dev) if targs["objective"] == "flow" else None
    outs = []
    if dev == "cuda": torch.cuda.synchronize()
    t0 = time.time()
    for i in range(0, n, batch):
        shp = (min(batch, n - i), 3, 64, 64)
        if sampler == "ddpm": x = diff.sample_ddpm(model, shp, generator=g)
        elif sampler == "ddim": x = diff.sample_ddim(model, shp, num_steps=steps, generator=g)
        elif sampler == "euler": x = flow.sample_euler(model, shp, num_steps=steps, generator=g)
        else: raise ValueError(sampler)
        outs.append(to_uint8(x).cpu())
    if dev == "cuda": torch.cuda.synchronize()
    return torch.cat(outs), time.time() - t0


@torch.no_grad()
def nn_dist(a_u8, b_u8, dev, chunk=256):
    """L2 distance (on [-1,1] pixels, per-image RMS) from every a to its nearest b; returns (dist, index)."""
    a = to_float(a_u8).flatten(1).to(dev); b = to_float(b_u8).flatten(1).to(dev)
    ds, ix = [], []
    for i in range(0, len(a), chunk):
        d = torch.cdist(a[i:i + chunk], b) / a.shape[1] ** 0.5
        m, j = d.min(1); ds.append(m.cpu()); ix.append(j.cpu())
    return torch.cat(ds), torch.cat(ix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--name", required=True)
    ap.add_argument("--sampler", choices=["ddpm", "ddim", "euler"], default="ddim")
    ap.add_argument("--steps", type=int, default=50); ap.add_argument("--n", type=int, default=1643)
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--no_ema_weights", action="store_true")
    ap.add_argument("--data", default="data/flowers64.npz"); ap.add_argument("--split_file", default="data/split_seed0.json")
    ap.add_argument("--out", default="outputs/eval"); ap.add_argument("--skip_kid", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)

    d = load_cache(a.data); sp = load_split(a.split_file)
    test = nhwc_to_nchw(d["images"][sp["test"]]); train = nhwc_to_nchw(d["images"][sp["train"]])
    model, targs = load_for_sampling(a.ckpt, dev, use_ema=not a.no_ema_weights)

    fake, sec = generate(model, targs, a.sampler, a.steps, a.n, dev, a.seed)
    res = {"name": a.name, "ckpt": a.ckpt, "objective": targs["objective"], "schedule": targs.get("schedule"),
           "train_steps": targs["steps"], "train_seed": targs["seed"], "sampler": a.sampler,
           "sampler_steps": targs["T"] if a.sampler == "ddpm" else a.steps, "n_generated": a.n, "ema": (not a.no_ema_weights) and not targs.get("no_ema", False),
           "sec_per_1000_images": round(sec / a.n * 1000, 2), "n_test_reference": len(test)}
    res["fid"] = compute_fid(test, fake, dev)
    if not a.skip_kid:
        res["kid_mean"], res["kid_std"] = compute_kid(test, fake, dev)

    # memorization: generated->train NN distance vs the natural test->train NN distance (calibration)
    dg, ig = nn_dist(fake, train, dev); dt, _ = nn_dist(test, train, dev)
    thr = float(np.percentile(dt.numpy(), 5))
    res.update(nn_gen_median=float(dg.median()), nn_test_median=float(dt.median()), nn_threshold_p5_of_test=thr,
               frac_gen_closer_than_p5_test=float((dg < thr).float().mean()))
    json.dump(res, open(f"{a.out}/{a.name}.json", "w"), indent=2)
    save_image(fake[:64].float() / 255, f"{a.out}/{a.name}_grid.png", nrow=8, padding=1)
    k = dg.argsort()[:8]  # 8 closest generated images next to their nearest train image
    pairs = torch.stack([fake[k], train[ig[k]]], 1).flatten(0, 1)
    save_image(pairs.float() / 255, f"{a.out}/{a.name}_nn.png", nrow=8, padding=1)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
