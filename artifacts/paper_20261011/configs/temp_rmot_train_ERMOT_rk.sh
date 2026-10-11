#!/usr/bin/env bash
# ============================================================================
# ERMOT 在 Refer-KITTI (V1) 上训练 —— 对齐社区标准 V1 协议
#   本次实例：batch_size = 2，memory length = 4
#
# 【协议来源】
#   1. 官方 TempRMOT 仓库 configs/temp_rmot_train_rk.sh（后续论文复现的基准）
#   2. TempRMOT 论文 arXiv:2406.05039 实现细节：
#        "For Refer-KITTI and Refer-KITTI-V2, memory lengths are 4 and 5,
#         respectively. ... we train for 60 epochs ... on 4 RTX 4090 GPUs"
#   3. 后续论文明确的复现口径，如 CDRMT (arXiv:2503.11496) Table 4：
#        "TempRMOT‡ results reproduced using official code and weights"
#      → 即使用官方 config 的超参
#
# 【memory length = 4 在两处体现，必须对上】
#   --hist_len        4        # 时序记忆帧数
#   --sampler_lengths 4 4 4 4  # 采样器各阶段长度；代码里 num_frames_per_batch = lengths[0]
#   （datasets/refer_kitti.py:59 断言 len(lengths) == len(sampler_steps) + 1）
#
# 【与官方的唯一差异 —— 硬件所限，论文里必须写明】
#   官方：4×RTX4090 DDP，batch_size=1/卡 → 等效 batch 4
#   本机：单卡 RTX 4090D 24GB。
#         实测 --batch_size 4 会 OOM（torch.OutOfMemoryError，崩在
#         engine.py:138 losses.backward()，nvidia-smi 21436 MiB 时失败）
#         实测 --batch_size 3 峰值 19656 MiB / 24.5GB（80%），为单卡上限
#         本次按用户指定取 **batch_size = 2**（峰值 14364 MiB / 58.5%，最稳）
#   注：b=2 与 b=3 单 epoch 墙钟几乎相同（V2 上 54.5 vs 54.1 min），b=2 显存更宽裕。
#
# 【用法】
#   cd /home/xjw/TempRMOT
#   nohup bash configs/temp_rmot_train_ERMOT_rk.sh > /dev/null 2>&1 &
#
# 【预计耗时】V1 训练集 4977 帧 → item_num 4974 → 2487 iter/epoch（batch=2）
#            单 epoch ≈ 55 min → 60 epoch ≈ **55 小时（约 2.3 天）**
# ============================================================================
set -u

# ---------- 可覆盖变量 ----------
PY=${PY:-/home/ad/.conda/envs/TempRMOT/bin/python}   # 系统 python3(3.10) 没装 torch，必须用 conda 环境
PRETRAIN=${PRETRAIN:-./r50_deformable_detr_plus_iterative_bbox_refinement-checkpoint.pth}
EXP_DIR=${EXP_DIR:-ermot_rk1_b2_hl4_60ep}
OUT=${OUT:-debug}
BATCH=${BATCH:-2}
EPOCHS=${EPOCHS:-60}

TRAIN_LOG_FILE="${OUT}/${EXP_DIR}/train_log.txt"
PID_FILE="${OUT}/${EXP_DIR}/train_pid.txt"

DATAPATH_rk1=../datasets/refer-kitti-v1
DATA_TRAIN_rk1=./datasets/data_path/refer-kitti-v1.train

mkdir -p "${OUT}/${EXP_DIR}"

# ---------- 显存分配器 ----------
# ⚠️ 绝不要用 expandable_segments:True —— WSL2 下 batch>1 会在第一次 backward
#    抛 "CUDA driver error: unknown error"（4 组对照实验已锁定）。详见
#    Desktop/ERMOT/ERMOT_batch大于1崩溃_根因定位.md
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export PYTHONUNBUFFERED=1

# ---------- 训练 ----------
nohup ${PY} main.py \
   --meta_arch temp_rmot \
   --use_checkpoint \
   --rmot_path ${DATAPATH_rk1} \
   --dataset_file e2e_rmot \
   --epoch ${EPOCHS} \
   --with_box_refine \
   --lr_drop 40 \
   --lr 1e-4 \
   --lr_backbone 1e-5 \
   --pretrained ${PRETRAIN} \
   --output_dir ./${OUT}/${EXP_DIR} \
   --save_dir ./${OUT}/${EXP_DIR} \
   --batch_size ${BATCH} \
   --num_queries 300 \
   --sample_mode random_interval \
   --sample_interval 1 \
   --sampler_steps 60 80 90 \
   --sampler_lengths 4 4 4 4 \
   --update_query_pos \
   --merger_dropout 0 \
   --dropout 0 \
   --random_drop 0.1 \
   --fp_ratio 0.3 \
   --num_workers 4 \
   --query_interaction_layer QIM \
   --data_txt_path_train ${DATA_TRAIN_rk1} \
   --hist_len 4 \
   --refer_loss_coef 2 \
   >"${TRAIN_LOG_FILE}" 2>&1 & echo $! >"${PID_FILE}"

echo "[ERMOT-rk1] started  pid=$(cat ${PID_FILE})  batch=${BATCH}  hist_len=4  epochs=${EPOCHS}"
echo "[ERMOT-rk1] log=${TRAIN_LOG_FILE}"
