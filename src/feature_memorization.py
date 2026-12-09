"""Memorization in Inception-feature space (complements the pixel-space check of evaluate.py).

For every model: generate N images, embed generated / train / test images with the same Inception-v3 pool features
as FID (2048-d), and compare the cosine distance of each generated image to its nearest TRAIN image with the natural
test->train distance (5th percentile of the latter is the threshold). Pixel distance can miss copies that are shifted
or recoloured; feature distance is more robust to that. Output: outputs/eval/memorization_feature.json + PNG pairs.

Usage: python src/feature_memorization.py --runs cosine_s0:ddim:50 linear_s0:ddim:50 flow_s0:euler:20
"""
import argparse, json, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import load_for_sampling  # noqa: E402
from data import load_cache, load_split, nhwc_to_nchw  # noqa: E402
from evaluate import generate  # noqa: E402


@torch.no_grad()
def inception_features(x_u8, dev, batch=100):
    from torchmetrics.image.fid import FrechetInceptionDistance
    net = FrechetInceptionDistance(feature=2048, normalize=False).to(dev).inception
    out = [net(x_u8[i:i + batch].to(dev)).float().cpu() for i in range(0, len(x_u8), batch)]
    return torch.cat(out)


@torch.no_grad()
def nn_cos(a, b, dev, chunk=512):
    """cosine distance from each row of a to its nearest row of b; returns (dist, index)."""
    a = F.normalize(a.to(dev), dim=1); b = F.normalize(b.to(dev), dim=1)
    ds, ix = [], []
    for i in range(0, len(a), chunk):
        m, j = (1 - a[i:i + chunk] @ b.T).min(1); ds.append(m.cpu()); ix.append(j.cpu())
    return torch.cat(ds), torch.cat(ix)


def main(feat_fn=inception_features):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="run:sampler:steps, e.g. flow_s0:euler:20")
    ap.add_argument("--n", type=int, default=1643); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default="data/flowers64.npz"); ap.add_argument("--split_file", default="data/split_seed0.json")
    ap.add_argument("--out", default="outputs/eval")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_cache(a.data); sp = load_split(a.split_file)
    train = nhwc_to_nchw(d["images"][sp["train"]]); test = nhwc_to_nchw(d["images"][sp["test"]])
    ftr, fte = feat_fn(train, dev), feat_fn(test, dev)
    dt, _ = nn_cos(fte, ftr, dev); thr = float(np.percentile(dt.numpy(), 5))
    res = {"n_generated": a.n, "metric": "cosine distance in Inception pool features, nearest TRAIN image",
           "test_to_train_median": float(dt.median()), "threshold_p5_of_test": thr, "models": {}}
    os.makedirs(a.out, exist_ok=True)
    for spec in a.runs:
        name, smp, st = spec.split(":")
        model, ta = load_for_sampling(f"runs/{name}/ckpt.pt", dev)
        fake, _ = generate(model, ta, smp, int(st), a.n, dev, a.seed)
        dg, ig = nn_cos(feat_fn(fake, dev), ftr, dev)
        res["models"][f"{name}_{smp}{st}"] = {"gen_to_train_median": float(dg.median()),
                                              "frac_closer_than_p5_test": float((dg < thr).float().mean())}
        k = dg.argsort()[:8]
        save_image(torch.stack([fake[k], train[ig[k]]], 1).flatten(0, 1).float() / 255,
                   f"{a.out}/memfeat_{name}_{smp}{st}_nn.png", nrow=8, padding=1)
        print(name, res["models"][f"{name}_{smp}{st}"], flush=True)
        del model
    json.dump(res, open(f"{a.out}/memorization_feature.json", "w"), indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
