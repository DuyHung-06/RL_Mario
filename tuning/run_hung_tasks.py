"""Script điều phối tự động phần thực nghiệm của Hưng (nhánh exp/ablation-and-1-1).

Chạy toàn bộ các giai đoạn (tự bỏ qua bước đã có DONE):
    python tuning/run_hung_tasks.py

Hoặc chạy từng giai đoạn:
    python tuning/run_hung_tasks.py --phase final      # 1) Huấn luyện 1-1 3M bước + đánh giá chuẩn 20 lượt
    python tuning/run_hung_tasks.py --phase ablation   # 2) Chạy seed=2 (base, g0.99, ent0.03) + noop0 (seed 1, 2)
    python tuning/run_hung_tasks.py --phase analyze    # 3) Xuất summary.csv, summary_mean_std.csv và đồ thị PNG/PDF
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run_cmd(cmd, desc):
    """Chạy lệnh con với sys.executable và dừng ngay nếu thất bại."""
    print(f"\n=== {desc} ===", flush=True)
    print("+", " ".join(str(c) for c in cmd), flush=True)
    res = subprocess.run(cmd)
    if res.returncode != 0:
        sys.exit(f"[LỖI {res.returncode}] Thất bại ở bước: {desc}")


def pick_best_checkpoint(run_dir):
    """Chọn checkpoint có eval flag_rate cao nhất (hòa thì lấy global_step lớn nhất)."""
    evals_path = run_dir / "evals.csv"
    if evals_path.exists() and evals_path.stat().st_size > 0:
        with open(evals_path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if rows:
            best = max(rows, key=lambda r: (float(r["flag_rate"]), int(r["global_step"])))
            ckpt = run_dir / "checkpoints" / f"step_{int(best['global_step']):09d}.pt"
            if ckpt.exists():
                return ckpt

    ckpts = sorted((run_dir / "checkpoints").glob("step_*.pt"))
    if not ckpts:
        sys.exit(f"Không tìm thấy checkpoint nào trong {run_dir / 'checkpoints'}")
    return ckpts[-1]


def run_final_1_1():
    """Giai đoạn 1: Huấn luyện 1-1 lên 3M bước, chạy evaluate.py 20 lượt và cập nhật kết quả gốc nếu tốt hơn/bằng."""
    run_dir = Path("runs/1-1_final")
    done_file = run_dir / "DONE"
    if done_file.exists():
        print(f"[đã xong] Bỏ qua huấn luyện {run_dir}")
    else:
        run_cmd(
            [sys.executable, "-m", "mario_ppo.train", "--config", "configs/1-1_final.yaml"],
            "Huấn luyện màn 1-1 (3.000.000 bước)",
        )
        done_file.write_text("ok", encoding="utf-8")

    eval_done = run_dir / "EVAL_DONE"
    out_json = run_dir / "ket-qua-1-1.json"
    out_video = run_dir / "1-1.mp4"
    if eval_done.exists() and out_json.exists() and out_video.exists():
        print(f"[đã xong] Bỏ qua đánh giá 20 lượt trong {run_dir}")
    else:
        best_ckpt = pick_best_checkpoint(run_dir)
        print(f"[chọn checkpoint] {best_ckpt}", flush=True)
        run_cmd(
            [
                sys.executable, "-m", "mario_ppo.evaluate",
                "--ckpt", str(best_ckpt),
                "--level", "1-1",
                "--episodes", "20",
                "--seed", "2026",
                "--out", str(out_json),
                "--video", str(out_video),
            ],
            "Đánh giá 20 lượt (seed 2026) cho checkpoint 1-1 tốt nhất",
        )
        eval_done.write_text("ok", encoding="utf-8")

    new_res = json.loads(out_json.read_text(encoding="utf-8"))
    new_rate = float(new_res["flag_rate"])
    root_json = Path("ket-qua-1-1.json")
    root_video = Path("1-1.mp4")
    old_rate = float(json.loads(root_json.read_text(encoding="utf-8"))["flag_rate"]) if root_json.exists() else 0.0

    print(f"[so sánh 1-1] mới: flag_rate={new_rate:.2f}, cũ ở root: flag_rate={old_rate:.2f}", flush=True)
    if new_rate >= old_rate:
        shutil.copy2(out_json, root_json)
        if out_video.exists():
            shutil.copy2(out_video, root_video)
        print(f"[cập nhật] Đã ghi đè {root_json} và {root_video} (flag_rate={new_rate:.2f})", flush=True)
    else:
        print(f"[giữ nguyên] Kết quả mới ({new_rate:.2f}) thấp hơn root ({old_rate:.2f}), giữ nguyên file gốc.", flush=True)


def run_ablation(jobs, threads):
    """Giai đoạn 2: Chạy seed=2 cho base/g0.99/ent0.03 và chạy cặp đối chứng noop0 (seed 1, 2)."""
    extra = ["--threads", str(threads)] if threads else []
    run_cmd(
        [
            sys.executable, "tuning/sweep.py",
            "--names", "base", "g0.99", "ent0.03",
            "--seeds", "2",
            "--steps", "1000000",
            "--jobs", str(jobs),
            *extra,
        ],
        "Ablation seed=2 cho base, g0.99, ent0.03",
    )
    run_cmd(
        [
            sys.executable, "tuning/sweep.py",
            "--names", "noop0",
            "--seeds", "1", "2",
            "--steps", "1000000",
            "--jobs", str(jobs),
            *extra,
        ],
        "Ablation cặp đối chứng noop0 (seed 1, 2)",
    )


def run_analyze():
    """Giai đoạn 3: Tổng hợp bảng mean ± std và vẽ toàn bộ biểu đồ PNG/PDF độ phân giải cao."""
    run_cmd(
        [sys.executable, "tuning/analyze.py", "--final-run", "runs/1-1_final", "--dpi", "300"],
        "Tổng hợp kết quả và vẽ biểu đồ PNG/PDF (300 DPI)",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phase", choices=["all", "final", "ablation", "analyze"], default="all")
    p.add_argument("--jobs", type=int, default=1, help="số tiến trình sweep song song (mặc định 1 để tránh tràn RAM trên Windows)")
    p.add_argument("--threads", type=int, default=0, help="torch_threads cho sweep (0 = mặc định config)")
    args = p.parse_args()

    if args.phase in ("all", "final"):
        run_final_1_1()
    if args.phase in ("all", "ablation"):
        run_ablation(args.jobs, args.threads)
    if args.phase in ("all", "analyze"):
        run_analyze()


if __name__ == "__main__":
    main()
