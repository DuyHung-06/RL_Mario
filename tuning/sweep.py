"""Chạy hàng loạt thí nghiệm siêu tham số (TV2 - tuần 2).

Chạy từ thư mục gốc của repo (nơi có thư mục mario_ppo/ và configs/):

    python tuning/sweep.py --list                          # xem danh sách thí nghiệm
    python tuning/sweep.py --groups base gamma --dry-run   # in lệnh, chưa chạy
    python tuning/sweep.py --groups base gamma ent --steps 1000000 --seeds 1 --jobs 2
    python tuning/sweep.py --names base g0.99 ent0.03 --steps 1000000 --jobs 2   # chọn theo tên
    python tuning/sweep.py --custom final --set algo.lr=0.0001 algo.ent_coef=0.01 --steps 5000000

Mỗi lần chạy lưu ở runs/tuning/<nhóm>/<tên>/seed<k>/ (config.yaml, progress.csv, evals.csv, checkpoints/).
Lần chạy đã xong có tệp DONE nên chạy lại script sẽ bỏ qua. Thí nghiệm có giá trị trùng baseline
(configs/default.yaml) cũng bị bỏ qua vì đã có trong nhóm base.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

# (nhóm, tên, ghi đè). Mỗi thí nghiệm chỉ đổi MỘT thứ so với baseline.
EXPERIMENTS = [
    ("base", "base", {}),
    # gamma (cũng ảnh hưởng NormalizeReward vì train.py truyền algo.gamma vào env)
    ("gamma", "g0.9", {"algo.gamma": 0.9}),
    ("gamma", "g0.99", {"algo.gamma": 0.99}),
    ("gamma", "g0.995", {"algo.gamma": 0.995}),
    # tốc độ học
    ("lr", "lr1e-4", {"algo.lr": 0.0001}),
    ("lr", "lr2.5e-4", {"algo.lr": 0.00025}),
    ("lr", "lr5e-4", {"algo.lr": 0.0005}),
    ("lr", "lr1e-3", {"algo.lr": 0.001}),
    ("lr", "no_anneal", {"algo.anneal_lr": False}),
    # entropy
    ("ent", "ent0", {"algo.ent_coef": 0.0}),
    ("ent", "ent0.001", {"algo.ent_coef": 0.001}),
    ("ent", "ent0.01", {"algo.ent_coef": 0.01}),
    ("ent", "ent0.03", {"algo.ent_coef": 0.03}),
    # clip epsilon
    ("clip", "clip0.1", {"algo.clip_coef": 0.1}),
    ("clip", "clip0.2", {"algo.clip_coef": 0.2}),
    ("clip", "clip0.3", {"algo.clip_coef": 0.3}),
    # GAE lambda
    ("lambda", "lam0.9", {"algo.gae_lambda": 0.9}),
    ("lambda", "lam0.95", {"algo.gae_lambda": 0.95}),
    ("lambda", "lam0.98", {"algo.gae_lambda": 0.98}),
    # độ dài đoạn thu
    ("rollout", "T64", {"algo.num_steps": 64}),
    ("rollout", "T128", {"algo.num_steps": 128}),
    ("rollout", "T256", {"algo.num_steps": 256}),
    ("rollout", "T512", {"algo.num_steps": 512}),
    # số epoch / minibatch
    ("epochs", "ep3", {"algo.update_epochs": 3}),
    ("epochs", "ep4", {"algo.update_epochs": 4}),
    ("epochs", "ep8", {"algo.update_epochs": 8}),
    ("epochs", "mb8", {"algo.num_minibatches": 8}),
    # chuẩn hóa
    ("norm", "no_norm_adv", {"algo.norm_adv": False}),
    ("norm", "no_norm_reward", {"env.normalize_reward": False}),
    ("norm", "no_clip_vloss", {"algo.clip_vloss": False}),
    # NOOP ngẫu nhiên khi huấn luyện
    ("noop", "noop0", {"env.noop_max": 0}),
    ("noop", "noop30", {"env.noop_max": 30}),
    # tập hành động
    ("actions", "right_only", {"env.actions": "right_only"}),
    ("actions", "simple", {"env.actions": "simple"}),
    ("actions", "complex", {"env.actions": "complex"}),
]


def fmt(v):
    return str(v).lower() if isinstance(v, bool) else str(v)


def is_same_as_base(base_cfg, overrides):
    """True nếu mọi ghi đè đều bằng giá trị trong cấu hình gốc (và có ít nhất một ghi đè)."""
    if not overrides:
        return False
    from omegaconf import OmegaConf
    return all(OmegaConf.select(base_cfg, k) == v for k, v in overrides.items())


def build_cmd(config, run_dir, overrides, seed, steps, threads, video):
    cmd = [sys.executable, "-m", "mario_ppo.train", "--config", config]
    cmd += [f"{k}={fmt(v)}" for k, v in overrides.items()]
    cmd += [f"run_dir={run_dir}", f"seed={seed}", f"algo.total_steps={steps}", f"video={fmt(video)}"]
    if threads:
        cmd.append(f"torch_threads={threads}")
    return cmd


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--root", default="runs/tuning")
    p.add_argument("--groups", nargs="*", default=None, help="nhóm cần chạy (mặc định: base)")
    p.add_argument("--names", nargs="*", default=None, help="chạy đúng các thí nghiệm theo tên, ví dụ g0.99 ent0.03")
    p.add_argument("--seeds", nargs="*", type=int, default=[1])
    p.add_argument("--steps", type=int, default=1_000_000, help="số bước tác tử mỗi lần chạy")
    p.add_argument("--jobs", type=int, default=1, help="số lần chạy song song")
    p.add_argument("--threads", type=int, default=0, help="torch_threads mỗi lần chạy (0 = để mặc định)")
    p.add_argument("--video", action="store_true", help="ghi video ở mỗi checkpoint (mặc định tắt cho nhanh)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--custom", default=None, help="tên cho một cấu hình tự định nghĩa (nhóm 'custom')")
    p.add_argument("--set", nargs="*", default=[], help="ghi đè cho --custom, dạng khóa=giá trị")
    args = p.parse_args()

    if args.list:
        for g, n, o in EXPERIMENTS:
            print(f"{g:8s} {n:16s} {o}")
        return

    from omegaconf import OmegaConf
    base_cfg = OmegaConf.load(args.config)

    jobs = []
    if args.custom:
        ov = dict(kv.split("=", 1) for kv in args.set)
        exps = [("custom", args.custom, ov)]
        raw = True
    elif args.names:
        exps = [e for e in EXPERIMENTS if e[1] in args.names]
        missing = set(args.names) - {e[1] for e in exps}
        if missing:
            sys.exit(f"Không có thí nghiệm tên: {sorted(missing)} (xem --list)")
        raw = False
    else:
        groups = args.groups or ["base"]
        exps = [e for e in EXPERIMENTS if e[0] in groups or (e[0] == "base" and "base" in groups)]
        raw = False
    for g, n, ov in exps:
        if not raw and is_same_as_base(base_cfg, ov):
            print(f"[bỏ qua] {g}/{n}: trùng baseline")
            continue
        for s in args.seeds:
            run_dir = Path(args.root) / g / n / f"seed{s}"
            if (run_dir / "DONE").exists():
                print(f"[đã xong] {run_dir}")
                continue
            jobs.append((run_dir, build_cmd(args.config, run_dir, ov, s, args.steps, args.threads, args.video)))

    print(f"{len(jobs)} lần chạy, {args.jobs} song song, {args.steps:,} bước mỗi lần")
    if args.dry_run:
        for rd, cmd in jobs:
            print(" ".join(cmd))
        return

    running = []  # (Popen, run_dir, logfile)
    queue = list(jobs)
    while queue or running:
        while queue and len(running) < args.jobs:
            rd, cmd = queue.pop(0)
            rd.mkdir(parents=True, exist_ok=True)
            log = open(rd / "stdout.log", "w")
            print(f"[chạy] {rd}")
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), rd, log))
        time.sleep(5)
        for item in running[:]:
            proc, rd, log = item
            if proc.poll() is not None:
                log.close()
                running.remove(item)
                if proc.returncode == 0:
                    (rd / "DONE").write_text("ok")
                    print(f"[xong] {rd}")
                else:
                    print(f"[LỖI {proc.returncode}] {rd} - xem {rd / 'stdout.log'}")


if __name__ == "__main__":
    main()
