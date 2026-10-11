#!/usr/bin/env bash
# ============================================================================
# ERMOT @ Refer-KITTI V1 —— 从「总计 40 轮」继续跑到 60 轮，
# 但把学习率衰减点从总第 40 轮改到**总第 50 轮**，以与官方 TempRMOT 发布权重一致。
#
# 【为什么这么做】
#   官方发布权重（TempRMOT.pth）内部记录：epochs=100 计划、lr_drop=50、实跑 60 epoch
#     ⇒ lr 轨迹 = 1e-4（0–49）→ 1e-5（50–59）
#   本项目现有 60 轮模型（debug_res）用的是 lr_drop=20（StepLR 每 20 轮衰减）
#     ⇒ lr 轨迹 = 1e-4（0–39）→ 1e-5（40–59）
#   本脚本从「总计 40 轮、全程 lr=1e-4」的 checkpoint 出发，续跑 20 轮：
#     前 10 轮仍用 1e-4  →（StepLR 在第 10 轮衰减）→ 后 10 轮用 1e-5
#   ⇒ 总量 60 轮、衰减落在总第 50 轮，与官方完全一致。**只有 lr 调度变了，其余不动。**
#
# 【起点】
#   debug_res/try/checkpoint0019.pth
#     元数据：epoch=19, lr_scheduler.last_epoch=20, lr=1e-5, optimizer step=49000
#     真实含义：**总计 40 轮**（前 20 轮来自 debug_batch2_30_4_..._refer-kittiv1 的
#     checkpoint0019，后 20 轮来自 debug_res 续跑段的前 20 轮），且这 40 轮**全程 lr=1e-4**。
#
# 【与官方的一致性 / 已知差异】
#   一致：总 60 epoch、衰减在总第 50 epoch、lr 1e-4→1e-5、hist_len 4、
#         sampler_steps/lengths 等价于"恒 4 帧"、seed 42
#   差异：官方 4×RTX4090 DDP × batch1 = 等效 batch 4；本机单卡取 batch 2
#         （batch 3 实测 19656 MiB / 80% 为上限，batch 4 OOM）
#   另注：优化器在续跑处重建（与用户既有的分段衔接方式一致，`--pretrained` 只加载模型权重）
#
# 【预计耗时】V1 训练集 4977 帧 → item_num 4974 → 2487 iter/epoch（batch=2）
#            ≈ 54.5 min/epoch → 20 epoch ≈ **18.2 小时**
#
# 【用法】
#   cd /home/xjw/TempRMOT
#   tmux new-session -d -s rk1c "bash configs/temp_rmot_train_ERMOT_rk_cont.sh"
# ============================================================================
set -u

# ---------- 可覆盖变量 ----------
PY=${PY:-/home/ad/.conda/envs/TempRMOT/bin/python}
# ⚠️ 这里是起点（总计 40 轮的 checkpoint），不是 r50 DETR 预训练
PRETRAIN=${PRETRAIN:-/home/xjw/TempRMOT/debug_res/try/checkpoint0019.pth}
EXP_DIR=${EXP_DIR:-ermot_rk1_cont40_drop50_60ep}
OUT=${OUT:-debug}
BATCH=${BATCH:-2}
EPOCHS=${EPOCHS:-20}     # 本次续跑的轮数（40 + 20 = 60）
LR_DROP=${LR_DROP:-10}   # StepLR 每 10 轮衰减 → 落在总第 50 轮

TRAIN_LOG_FILE="${OUT}/${EXP_DIR}/train_log.txt"
PID_FILE="${OUT}/${EXP_DIR}/train_pid.txt"

DATAPATH_rk1=../datasets/refer-kitti-v1
DATA_TRAIN_rk1=./datasets/data_path/refer-kitti-v1.train

mkdir -p "${OUT}/${EXP_DIR}"

# ---------- 显存分配器 ----------
# ⚠️ 绝不要用 expandable_segments:True —— WSL2 下 batch>1 会在第一次 backward 抛
#    "CUDA driver error: unknown error"（4 组对照实验已锁定）
export PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync
export PYTHONUNBUFFERED=1

echo "[ERMOT-rk1-cont] 起点 checkpoint : ${PRETRAIN}"
echo "[ERMOT-rk1-cont] 本次续跑        : ${EPOCHS} epoch（累计 60），lr_drop=${LR_DROP}（累计第 50 轮衰减）"

# ---------- 训练 ----------
# ⚠️ 不要用 `nohup ... &`：实测在 tmux 会话结束时会被带走（脚本 exit → 会话结束 →
#    进程组被清），日志会留下 0 字节。改为 **前台 exec**，由 tmux 会话全程持有。
#    `exec` 之后 shell 被 python 替换，因此 $$ 就是 python 的 PID。
echo $$ >"${PID_FILE}"
exec ${PY} main.py \
   --meta_arch temp_rmot \
   --use_checkpoint \
   --rmot_path ${DATAPATH_rk1} \
   --dataset_file e2e_rmot \
   --epoch ${EPOCHS} \
   --with_box_refine \
   --lr_drop ${LR_DROP} \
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
   --refer_loss_coef 2

echo "[ERMOT-rk1-cont] finished pid=${PID_FILE}"
