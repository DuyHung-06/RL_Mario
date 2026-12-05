"""Tổng hợp kết quả các lần chạy trong runs/tuning và vẽ đường cong cho báo cáo.

    python tuning/analyze.py                       # bảng tóm tắt + biểu đồ mỗi nhóm
    python tuning/analyze.py --groups gamma ent    # chỉ vài nhóm
    python tuning/analyze.py --window 20

Đầu ra: runs/tuning/summary_runs.csv (từng lần chạy), summary.csv (trung bình theo seed),
        runs/tuning/plots/<nhóm>.png (nhóm nào cũng vẽ kèm baseline).
Cột 'clipfrac' chính là "tỉ lệ cắt" mà đề yêu cầu báo cáo.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRICS = ["flag_rate", "x_pos", "ep_return", "entropy", "approx_kl", "clipfrac"]
TITLES = {"flag_rate": "Tỉ lệ chạm cờ (100 lượt gần nhất)", "x_pos": "Vị trí x cuối lượt",
          "ep_return": "Lợi tức thô", "entropy": "Entropy", "approx_kl": "approxKL",
          "clipfrac": "Tỉ lệ cắt (clipfrac)"}


def load_runs(root, groups):
    runs = []
    for prog in sorted(Path(root).glob("*/*/seed*/progress.csv")):
        seed_dir = prog.parent
        name_dir = seed_dir.parent
        group = name_dir.parent.name
        if group == "plots" or (groups and group not in groups and group != "base"):
            continue
        df = pd.read_csv(prog)
        if df.empty:
            continue
        ev = seed_dir / "evals.csv"
        evals = pd.read_csv(ev) if ev.exists() and ev.stat().st_size > 0 else pd.DataFrame()
        runs.append({"group": group, "name": name_dir.name, "seed": seed_dir.name,
                     "prog": df, "evals": evals})
    return runs


def summarize(run, window):
    d = run["prog"]
    tail = d.tail(window)
    out = {"group": run["group"], "name": run["name"], "seed": run["seed"],
           "steps": int(d["global_step"].iloc[-1])}
    for m in METRICS + ["sps"]:
        out[m] = float(tail[m].mean()) if m in d else np.nan
    sm = d["flag_rate"].rolling(5, min_periods=1).mean()
    hit = d.loc[sm >= 0.5, "global_step"]
    out["steps_to_flag50"] = int(hit.iloc[0]) if len(hit) else np.nan
    ev = run["evals"]
    out["eval_best"] = float(ev["flag_rate"].max()) if len(ev) else np.nan
    out["eval_last"] = float(ev["flag_rate"].iloc[-1]) if len(ev) else np.nan
    return out


def plot_group(group, runs, outdir, window):
    names = sorted({r["name"] for r in runs if r["group"] == group} | {"base"} if group != "base" else {"base"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, m in zip(axes.ravel(), METRICS):
        for name in names:
            sel = [r for r in runs if r["name"] == name and (r["group"] == group or name == "base")]
            if not sel:
                continue
            grid = np.linspace(min(r["prog"]["global_step"].iloc[0] for r in sel),
                               min(r["prog"]["global_step"].iloc[-1] for r in sel), 200)
            ys = [np.interp(grid, r["prog"]["global_step"],
                            r["prog"][m].rolling(window, min_periods=1).mean()) for r in sel if m in r["prog"]]
            if not ys:
                continue
            mean = np.mean(ys, axis=0)
            ax.plot(grid, mean, label=f"{name} (n={len(ys)})", lw=2 if name == "base" else 1.4,
                    ls="--" if name == "base" else "-")
            if len(ys) > 1:
                ax.fill_between(grid, np.min(ys, axis=0), np.max(ys, axis=0), alpha=0.15)
        ax.set_title(TITLES[m])
        ax.set_xlabel("bước tác tử")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Nhóm thí nghiệm: {group}")
    fig.tight_layout()
    path = outdir / f"{group}.png"
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs/tuning")
    p.add_argument("--groups", nargs="*", default=None)
    p.add_argument("--window", type=int, default=10, help="số dòng progress cuối để lấy trung bình / làm mượt")
    args = p.parse_args()

    runs = load_runs(args.root, args.groups)
    if not runs:
        print("Không tìm thấy lần chạy nào trong", args.root)
        return
    root = Path(args.root)
    per_run = pd.DataFrame([summarize(r, args.window) for r in runs])
    per_run.to_csv(root / "summary_runs.csv", index=False)

    agg = (per_run.groupby(["group", "name"])
           .agg(seeds=("seed", "count"), steps=("steps", "min"), flag_rate=("flag_rate", "mean"),
                eval_best=("eval_best", "mean"), eval_last=("eval_last", "mean"), x_pos=("x_pos", "mean"),
                ep_return=("ep_return", "mean"), entropy=("entropy", "mean"), approx_kl=("approx_kl", "mean"),
                clipfrac=("clipfrac", "mean"), steps_to_flag50=("steps_to_flag50", "mean"), sps=("sps", "mean"))
           .reset_index())
    agg.to_csv(root / "summary.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20, "display.float_format", "{:.3f}".format):
        print(agg.to_string(index=False))

    outdir = root / "plots"
    outdir.mkdir(exist_ok=True)
    for g in sorted({r["group"] for r in runs}):
        if g == "base" and len({r["group"] for r in runs}) > 1:
            continue
        print("vẽ", plot_group(g, runs, outdir, args.window))


if __name__ == "__main__":
    main()
