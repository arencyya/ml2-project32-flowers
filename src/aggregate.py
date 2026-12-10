"""Collect outputs/eval/*.json into one table (markdown + csv) and a FID-vs-steps plot.

Usage: python src/aggregate.py [--dir outputs/eval]
Writes <dir>/summary.md, <dir>/summary.csv and (if there are sweeps) <dir>/fig_fid_vs_steps.png.
"""
import argparse, csv, glob, json, os


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="outputs/eval")
    a = ap.parse_args()
    rows = [r for r in (json.load(open(f)) for f in sorted(glob.glob(f"{a.dir}/*.json"))) if "objective" in r]  # skip memorization_feature.json etc.
    if not rows:
        raise SystemExit("no eval json files in " + a.dir)
    rows.sort(key=lambda r: (r["objective"], str(r.get("schedule")), r["sampler"], r["sampler_steps"]))
    cols = ["name", "objective", "schedule", "sampler", "sampler_steps", "ema", "fid", "kid_mean", "kid_std",
            "sec_per_1000_images", "frac_gen_closer_than_p5_test"]
    with open(f"{a.dir}/summary.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for r in rows: w.writerow([r.get(c, "") for c in cols])

    def fmt(v):
        return f"{v:.4g}" if isinstance(v, float) else str(v)
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(fmt(r.get(c, "")) for c in cols) + " |\n" for r in rows)
    open(f"{a.dir}/summary.md", "w").write(head + body)
    print(head + body)

    # FID vs number of sampling steps, one line per model (only for models with >=2 step settings)
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    except ImportError:
        return
    groups = {}
    for r in rows:
        if r["sampler"] == "ddpm" or not r.get("ema", True) or "_no" in r["name"]: continue  # skip ablations
        groups.setdefault((r["objective"], r.get("schedule"), r["sampler"], r["train_seed"]), []).append(r)
    groups = {k: v for k, v in groups.items() if len({r["sampler_steps"] for r in v}) >= 2}
    if not groups: return
    plt.figure(figsize=(5, 3.6))
    nice = {("ddpm", "cosine", "ddim"): "DDPM, cosine schedule + DDIM", ("ddpm", "linear", "ddim"): "DDPM, linear schedule + DDIM",
            ("flow", "cosine", "euler"): "flow matching + Euler"}
    for k, v in groups.items():
        v.sort(key=lambda r: r["sampler_steps"])
        plt.plot([r["sampler_steps"] for r in v], [r["fid"] for r in v], "o-", label=nice.get(k[:3], "/".join(map(str, k[:3]))))
    plt.xscale("log"); plt.xlabel("sampling steps (number of network evaluations)"); plt.ylabel("FID on test split (lower is better)")
    plt.xticks([5, 10, 20, 50, 100], ["5", "10", "20", "50", "100"]); plt.legend(loc="upper right", fontsize=8); plt.grid(alpha=.3)
    plt.tight_layout(); plt.savefig(f"{a.dir}/fig_fid_vs_steps.png", dpi=150)


if __name__ == "__main__":
    main()
