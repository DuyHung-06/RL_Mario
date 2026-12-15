# `RL_Mario` — Huấn luyện tác tử chơi Super Mario Bros bằng PPO (Nhóm 6)

Đồ án cuối kỳ học phần **Học tăng cường** (Học kỳ 1, Năm học 2026–2027).  
**Thành viên Nhóm 6:** Phạm Thái Dương, Nguyễn Duy Hưng, Nguyễn Tiến Dũng, Lê Hoàng Quân.  
Đề bài đầy đủ: [`de-bai.md`](de-bai.md).

---

## 1. Kết quả đánh giá chính thức (Giao thức Mục 4)

Toàn bộ đánh giá chính thức chạy bằng `mario_ppo/evaluate.py` (`episodes=20`, `seed=2026`, không dùng mẹo huấn luyện, ngưỡng vượt màn `0,80`):

| Hạng mục | Màn | Tỉ lệ chạm cờ | `mean_x_pos` | Bước nộp / Tổng ngân sách | Checkpoint nộp | Kết quả & Video |
|---|---|---:|---:|---|---|---|
| **Bắt buộc** | `1-1` | **0,95** (19/20) | 3.092,5 | 2,00M / 3,00M (từ đầu) | `runs/1-1_final/checkpoints/step_002002944.pt` | `ket-qua-1-1.json`, `1-1.mp4` |
| **Màn thưởng** | `2-1` | **0,95** (19/20) | 3.153,0 | 6,00M / 7,00M (chuyển giao) | `runs/bonus/2-1_transfer_s2/checkpoints/step_006000640.pt` | `ket-qua-2-1.json`, `2-1.mp4` |
| **Ngoài danh sách** | `5-1` | **0,90** (18/20) | 3.044,1 | 5,00M / 6,00M (2 pha) | `runs/5-1/polish_ent003/checkpoints/step_005001216.pt` | `ket-qua-5-1.json`, `5-1.mp4` |

- **Kiểm thử tự động (`pytest`):** **35/35 đạt** (`wrappers`: 7, `model`: 5, `gae`: 8, `ppo`: 10, `pipeline`: 5).
- **Tuân thủ Quy định 3.5:** `mario_ppo/evaluate.py` và nhánh `eval_mode=True` của `mario_ppo/env.py` giữ nguyên bản; mạng `ActorCritic` chỉ nhận tensor ảnh `(B, 4, 84, 84)` `uint8` và không dùng trọng số ngoài nhóm.

---

## 2. Cài đặt môi trường

Yêu cầu **Python 3.10–3.12** và trình biên dịch C++ (để biên dịch `nes-py`). Lưu ý **`numpy<2` (`1.26.4`)** được ghim trong `pyproject.toml` nhằm tránh lỗi tràn số nguyên 8-bit không dấu của `nes-py 8.2.1` trên NumPy 2.x.

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cpu   # hoặc bản CUDA phù hợp GPU
pip install -e .
pytest -v
```

### macOS / Linux
```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # bỏ --index-url nếu dùng GPU CUDA
pip install -e .
pytest -v
```

---

## 3. Cấu trúc kho mã nguồn

| Đường dẫn | Vai trò |
|---|---|
| `mario_ppo/wrappers.py` | `FrameSkip`, `GrayResize`, `ScalarizeReward` và các wrapper định hình phần thưởng chỉ dùng khi train (`StagnationWrapper`, `FlagBonusWrapper`) |
| `mario_ppo/model.py` | Kiến trúc CNN dùng chung kiểu Nature DQN `ActorCritic` (đầu vào `(B, 4, 84, 84)` `uint8`, `m=7` hành động `simple`) |
| `mario_ppo/ppo.py` | `compute_gae`, `clipped_policy_loss`, `value_loss`, `approx_kl_and_clipfrac`, `ppo_loss`, `ppo_update` (hỗ trợ dừng sớm theo `target_kl`) |
| `mario_ppo/env.py` | Chuỗi tiền xử lý `make_env`; toàn bộ mẹo huấn luyện (`RandomNoopStart`, `StagnationWrapper`, `FlagBonusWrapper`, `NormalizeReward`) nằm trong khối `if not eval_mode:` |
| `mario_ppo/train.py` | Vòng huấn luyện song song đa nền tảng (`spawn` trên Windows, `forkserver` trên POSIX), hỗ trợ CUDA, `resume` và `init_from` (transfer learning) |
| `mario_ppo/evaluate.py` | Script đánh giá chuẩn dùng để chấm điểm (giữ nguyên bản theo Quy định 3.5) |
| `configs/` | Cấu hình chuẩn: `default.yaml`, `1-1_final.yaml`, `bonus_2-1.yaml`, `extra_5-1_phase1.yaml`, `extra_5-1_phase2.yaml` |
| `tuning/` | Script chạy đối chứng và tổng hợp: `sweep.py`, `run_hung_tasks.py`, `analyze.py` |
| `tests/` | 35 bài kiểm thử tự động (`test_wrappers.py`, `test_model.py`, `test_gae.py`, `test_ppo.py`, `test_pipeline.py`) |
| `runs/` | Nhật ký `config.yaml`, `progress.csv`, `evals.csv` và các checkpoint nộp + kết quả ablation |
| `ket-qua-*.json`, `*.mp4` | Kết quả đánh giá 20 lượt (`seed=2026`) và video lượt tiêu biểu cho `1-1`, `2-1`, `5-1` |

---

## 4. Đánh giá lại các checkpoint đã nộp

Chạy lại đúng giao thức chấm điểm của đề bài (Mục 4):

```bash
# Màn bắt buộc 1-1
python -m mario_ppo.evaluate --ckpt runs/1-1_final/checkpoints/step_002002944.pt --level 1-1 --episodes 20 --seed 2026 --out ket-qua-1-1.json --video 1-1.mp4

# Màn thưởng 2-1
python -m mario_ppo.evaluate --ckpt runs/bonus/2-1_transfer_s2/checkpoints/step_006000640.pt --level 2-1 --episodes 20 --seed 2026 --out ket-qua-2-1.json --video 2-1.mp4

# Màn mở rộng ngoài danh sách 5-1
python -m mario_ppo.evaluate --ckpt runs/5-1/polish_ent003/checkpoints/step_005001216.pt --level 5-1 --episodes 20 --seed 2026 --out ket-qua-5-1.json --video 5-1.mp4
```

---

## 5. Hướng dẫn tái lập huấn luyện (Quy định 3.5.4)

### 5.1 Màn bắt buộc `1-1` (3,00M bước, nộp checkpoint mốc 2,00M)
```bash
python -m mario_ppo.train --config configs/1-1_final.yaml
```

### 5.2 Màn thưởng `2-1` (Transfer Learning 6,00M bước)
Khởi tạo trọng số từ checkpoint `1-1` mốc 1,00M (`runs/tuning/base/base/seed1/checkpoints/step_001003520.pt`, đã kèm sẵn trong repo):
```bash
python -m mario_ppo.train --config configs/bonus_2-1.yaml
```
> **Lưu ý phần cứng:** `configs/bonus_2-1.yaml` đặt sẵn `device: cuda`. Nếu tái lập trên máy chỉ có CPU hoặc macOS, hãy ghi đè `device=auto`:
> ```bash
> python -m mario_ppo.train --config configs/bonus_2-1.yaml device=auto
> ```

### 5.3 Màn mở rộng `5-1` (Chiến lược hai pha: 3,00M + 2,00M)
Checkpoint trung gian cuối Pha 1 (`runs/5-1/transfer_base_ent02/checkpoints/step_003002368.pt`) không lưu trong Git để tránh phình dung lượng kho. Do đó, để tái lập màn `5-1` từ đầu, cần **chạy tuần tự hai lệnh sau**:
```bash
# Pha 1: Transfer từ 1-1 mốc 1,00M, khám phá (ent_coef=0.02, 3,00M bước)
python -m mario_ppo.train --config configs/extra_5-1_phase1.yaml

# Pha 2: Resume từ checkpoint cuối Pha 1, tinh chỉnh (ent_coef=0.003, target_kl=0.015, đến 5,00M bước)
python -m mario_ppo.train --config configs/extra_5-1_phase2.yaml
```

### 5.4 Thí nghiệm đối chứng có kiểm soát (`n = 2` seed, mốc 1,00M bước)
Gồm 4 cấu hình trên màn `1-1`: `base`, `g0.99` (`algo.gamma=0.99`), `ent0.03` (`algo.ent_coef=0.03`), `noop0` (`env.noop_max=0`).
```bash
python tuning/sweep.py --names base g0.99 ent0.03 noop0 --seeds 1 2 --steps 1000000 --jobs 1
python tuning/analyze.py --final-run runs/1-1_final --dpi 300
```
> **Lưu ý trên Windows:** Nên giữ `--jobs 1` để các cấu hình chạy tuần tự; mỗi tiến trình `train.py` đã tự mở `16` môi trường NES song song qua `spawn`, tránh chạy nhiều job song song gây thiếu RAM.

---

## 6. Các thành phần mở rộng đã cài đặt

- **Học chuyển giao (`init_from` vs `resume`):** `mario_ppo/train.py` tách riêng `init_from` (chỉ nạp trọng số mạng, đặt lại `global_step = 0` và khởi tạo mới Adam để giữ lịch giảm tốc độ học khi đổi màn) khỏi `resume` (tiếp tục nguyên bộ đếm bước và trạng thái tối ưu hóa trên cùng màn).
- **Định hình phần thưởng chỉ khi huấn luyện (`if not eval_mode:`):**
  - `StagnationWrapper`: đặt `truncated=True` kèm phạt `-1,0` nếu Mario không tiến thêm tối thiểu `10` điểm ảnh sau `180` bước liên tiếp (`2-1` và `5-1`).
  - `FlagBonusWrapper`: cộng thưởng `+50,0` (`2-1`) hoặc `+5,0` (`5-1`) khi chạm cờ để khuếch đại tín hiệu kết thúc màn.
- **Tương thích đa nền tảng:** Chọn động ngữ cảnh đa tiến trình `spawn` trên Windows / `forkserver` trên POSIX, đồng bộ thiết bị CUDA trong `compute_gae`, và dùng `target_kl` dừng sớm theo epoch trong `ppo_update`.
