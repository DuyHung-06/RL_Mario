"""Tổng hợp kết quả các lần chạy trong runs/tuning và vẽ đường cong cho báo cáo.

    python tuning/analyze.py                       # bảng tóm tắt + biểu đồ mỗi nhóm
    python tuning/analyze.py --groups gamma ent    # chỉ vài nhóm
    python tuning/analyze.py --window 20 --dpi 300
    python tuning/analyze.py --final-run runs/1-1_final

Đầu ra: runs/tuning/summary_runs.csv (từng lần chạy), summary.csv (mean & std theo seed),
        summary_mean_std.csv (định dạng sẵn "mean ± std" cho bảng báo cáo),
        runs/tuning/plots/<nhóm>.png & .pdf (nhóm nào cũng vẽ kèm baseline).
Cột 'clipfrac' chính là "tỉ lệ cắt" mà đề yêu cầu báo cáo.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = ["flag_rate", "x_pos", "ep_return", "entropy", "approx_kl", "clipfrac"]
SUMMARY_METRICS = METRICS + ["eval_best", "eval_last", "steps_to_flag50", "sps"]
TITLES = {"flag_rate": "Tỉ lệ chạm cờ (100 lượt gần nhất)", "x_pos": "Vị trí x cuối lượt",
          "ep_return": "Lợi tức thô", "entropy": "Entropy", "approx_kl": "approxKL",
          "clipfrac": "Tỉ lệ cắt (clipfrac)"}
PRECISIONS = {
    "flag_rate": 3,
    "eval_best": 3,
    "eval_last": 3,
    "x_pos": 1,
    "ep_return": 1,
    "entropy": 3,
    "approx_kl": 4,
    "clipfrac": 3,
    "steps_to_flag50": 0,
    "sps": 1,
}


def _read_csv_cols(path):
    """Đọc CSV thành dict[str, np.ndarray] (tương thích cả cột số lẫn chuỗi)."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return {}
    cols = {}
    for k in rows[0]:
        vals = [r[k] for r in rows]
        try:
            cols[k] = np.array([float(v) if v != "" else np.nan for v in vals], dtype=float)
        except ValueError:
            cols[k] = vals
    return cols


def _rolling_mean(arr, window):
    """Trung bình trượt (min_periods=1) trên mảng 1D."""
    arr = np.asarray(arr, dtype=float)
    out = np.empty_like(arr)
    for i in range(len(arr)):
        chunk = arr[max(0, i - window + 1): i + 1]
        valid = chunk[~np.isnan(chunk)]
        out[i] = float(np.mean(valid)) if len(valid) else np.nan
    return out


def load_runs(root, groups):
    """Nạp toàn bộ progress.csv và evals.csv hợp lệ trong `root`."""
    runs = []
    for prog in sorted(Path(root).glob("*/*/seed*/progress.csv")):
        seed_dir = prog.parent
        name_dir = seed_dir.parent
        group = name_dir.parent.name
        if group == "plots" or (groups and group not in groups and group != "base"):
            continue
        df = _read_csv_cols(prog)
        if not df:
            continue
        ev = seed_dir / "evals.csv"
        evals = _read_csv_cols(ev) if ev.exists() and ev.stat().st_size > 0 else {}
        runs.append({"group": group, "name": name_dir.name, "seed": seed_dir.name,
                     "prog": df, "evals": evals})
    return runs


def summarize(run, window):
    """Tóm tắt chỉ số cuối/tốt nhất của một lần chạy."""
    d = run["prog"]
    out = {"group": run["group"], "name": run["name"], "seed": run["seed"],
           "steps": int(d["global_step"][-1])}
    for m in METRICS + ["sps"]:
        if m in d:
            tail = d[m][-window:]
            valid = tail[~np.isnan(tail)]
            out[m] = float(np.mean(valid)) if len(valid) else np.nan
        else:
            out[m] = np.nan
    sm = _rolling_mean(d["flag_rate"], 5)
    hits = np.flatnonzero(sm >= 0.5)
    out["steps_to_flag50"] = int(d["global_step"][hits[0]]) if len(hits) else np.nan
    ev = run["evals"]
    if ev and "flag_rate" in ev and len(ev["flag_rate"]):
        out["eval_best"] = float(np.nanmax(ev["flag_rate"]))
        out["eval_last"] = float(ev["flag_rate"][-1])
    else:
        out["eval_best"] = np.nan
        out["eval_last"] = np.nan
    return out


def _format_mean_std(mean_val, std_val, dec):
    if np.isnan(mean_val):
        return "-"
    if np.isnan(std_val):
        return f"{mean_val:.{dec}f}"
    return f"{mean_val:.{dec}f} ± {std_val:.{dec}f}"


def aggregate_runs(per_run):
    """Tổng hợp mean và std (ddof=1) theo (group, name), đồng thời tạo bảng định dạng mean ± std."""
    grouped = defaultdict(list)
    for row in per_run:
        grouped[(row["group"], row["name"])].append(row)

    agg_rows = []
    fmt_rows = []
    for (group, name) in sorted(grouped):
        grp_runs = grouped[(group, name)]
        agg_row = {
            "group": group,
            "name": name,
            "seeds": len(grp_runs),
            "steps": min(r["steps"] for r in grp_runs),
        }
        fmt_row = dict(agg_row)
        for col in SUMMARY_METRICS:
            vals = [r[col] for r in grp_runs if not np.isnan(r[col])]
            mean_v = float(np.mean(vals)) if vals else np.nan
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan
            agg_row[f"{col}_mean"] = mean_v
            agg_row[f"{col}_std"] = std_v
            fmt_row[col] = _format_mean_std(mean_v, std_v, PRECISIONS.get(col, 3))
        agg_rows.append(agg_row)
        fmt_rows.append(fmt_row)
    return agg_rows, fmt_rows


def _write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            clean = {
                k: ("" if isinstance(v, float) and np.isnan(v) else v)
                for k, v in row.items()
            }
            w.writerow(clean)


def _print_table(rows):
    if not rows:
        return
    cols = list(rows[0].keys())
    widths = {c: max(len(c), *(len(str(r[c])) for r in rows)) for c in cols}
    header = "  ".join(f"{c:<{widths[c]}}" for c in cols)
    print(header)
    for r in rows:
        print("  ".join(f"{str(r[c]):<{widths[c]}}" for c in cols))


def plot_group(group, runs, outdir, window, dpi=300):
    """Vẽ 6 đường cong chẩn đoán (mean ± std) cho một nhóm thí nghiệm, lưu PNG và PDF."""
    names = sorted({r["name"] for r in runs if r["group"] == group} | {"base"} if group != "base" else {"base"})
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, m in zip(axes.ravel(), METRICS):
        for name in names:
            sel = [r for r in runs if r["name"] == name and (r["group"] == group or name == "base")]
            if not sel:
                continue
            grid = np.linspace(min(r["prog"]["global_step"][0] for r in sel),
                               min(r["prog"]["global_step"][-1] for r in sel), 200)
            ys = [np.interp(grid, r["prog"]["global_step"],
                            _rolling_mean(r["prog"][m], window)) for r in sel if m in r["prog"]]
            if not ys:
                continue
            mean = np.mean(ys, axis=0)
            ax.plot(grid, mean, label=f"{name} (n={len(ys)})", lw=2 if name == "base" else 1.4,
                    ls="--" if name == "base" else "-")
            if len(ys) > 1:
                std = np.std(ys, axis=0)
                ax.fill_between(grid, mean - std, mean + std, alpha=0.18)
        ax.set_title(TITLES[m])
        ax.set_xlabel("bước tác tử")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Nhóm thí nghiệm: {group}")
    fig.tight_layout()
    png_path = outdir / f"{group}.png"
    pdf_path = outdir / f"{group}.pdf"
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def plot_single_run(run_dir, outdir, window, dpi=300):
    """Vẽ 6 đường cong chẩn đoán chuẩn hóa cho một lần chạy đơn lẻ (ví dụ runs/1-1_final)."""
    run_path = Path(run_dir)
    prog_path = run_path / "progress.csv"
    if not prog_path.exists():
        print(f"[bỏ qua] Không tìm thấy {prog_path}")
        return None
    df = _read_csv_cols(prog_path)
    if not df:
        print(f"[bỏ qua] {prog_path} rỗng")
        return None

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    x = df["global_step"]
    for ax, m in zip(axes.ravel(), METRICS):
        if m in df:
            raw = df[m]
            smooth = _rolling_mean(raw, window)
            ax.plot(x, raw, alpha=0.25, lw=0.8, label="thô")
            ax.plot(x, smooth, lw=1.8, label=f"trung bình trượt (w={window})")
        ax.set_title(TITLES[m])
        ax.set_xlabel("bước tác tử")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Đường cong học: {run_path.name} ({int(x[-1]):,} bước)")
    fig.tight_layout()
    stem = run_path.name
    png_path = outdir / f"{stem}.png"
    pdf_path = outdir / f"{stem}.pdf"
    fig.savefig(png_path, dpi=dpi)
    fig.savefig(pdf_path)
    plt.close(fig)
    return png_path, pdf_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default="runs/tuning")
    p.add_argument("--groups", nargs="*", default=None)
    p.add_argument("--window", type=int, default=10, help="số dòng progress cuối để lấy trung bình / làm mượt")
    p.add_argument("--dpi", type=int, default=300, help="độ phân giải PNG đầu ra")
    p.add_argument("--final-run", default=None, help="thư mục lần chạy chính (ví dụ runs/1-1_final) để vẽ 6 đường cong")
    args = p.parse_args()

    runs = load_runs(args.root, args.groups)
    if not runs:
        print("Không tìm thấy lần chạy nào trong", args.root)
        return
    root = Path(args.root)
    per_run = [summarize(r, args.window) for r in runs]
    _write_csv(root / "summary_runs.csv", per_run)

    agg_rows, fmt_rows = aggregate_runs(per_run)
    _write_csv(root / "summary.csv", agg_rows)
    _write_csv(root / "summary_mean_std.csv", fmt_rows)
    _print_table(fmt_rows)

    outdir = root / "plots"
    outdir.mkdir(exist_ok=True)
    for g in sorted({r["group"] for r in runs}):
        if g == "base" and len({r["group"] for r in runs}) > 1:
            continue
        png_path, pdf_path = plot_group(g, runs, outdir, args.window, dpi=args.dpi)
        print("vẽ", png_path, pdf_path)

    if args.final_run:
        res = plot_single_run(args.final_run, outdir, args.window, dpi=args.dpi)
        if res:
            print("vẽ", res[0], res[1])


if __name__ == "__main__":
    main()
