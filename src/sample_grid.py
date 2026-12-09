"""Quick visual check: sample a grid of images from a checkpoint (DDIM or flow Euler) and save a PNG."""
import argparse, sys, time
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).parent))
from train import load_for_sampling
from diffusion import GaussianDiffusion, FlowMatching, make_betas
from data import to_uint8
from torchvision.utils import save_image

p = argparse.ArgumentParser()
p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True)
p.add_argument("--n", type=int, default=32); p.add_argument("--steps", type=int, default=50)
p.add_argument("--no_ema_weights", action="store_true"); p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model, ta = load_for_sampling(a.ckpt, dev, use_ema=not a.no_ema_weights)
g = torch.Generator(device=dev); g.manual_seed(a.seed)
t0 = time.time()
with torch.no_grad():
    if ta["objective"] == "ddpm":
        d = GaussianDiffusion(make_betas(ta["schedule"], ta["T"]), dev)
        x = d.sample_ddim(model, (a.n, 3, 64, 64), num_steps=a.steps, generator=g)
    else:
        x = FlowMatching(dev).sample_euler(model, (a.n, 3, 64, 64), num_steps=a.steps, generator=g)
print(f"sampled {a.n} images in {time.time()-t0:.1f}s")
save_image(to_uint8(x).float() / 255, a.out, nrow=8, padding=1)
