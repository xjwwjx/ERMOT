#!/usr/bin/env bash
# =============================================================================
# 补跑 ablA 格：Baseline + ETTL（无 OMS），论文值 35.59/23.96/52.98
#   —— 替换跑不起来的 Baseline(w/ OMS) 格（其 896 张量的 track_embed 属上游
#      qim_pro_base 布局，配套代码未进 git，需同时回退 3 个耦合文件 ⇒ 按项目
#      记忆的纪律放弃，改用同样 missing=0 的 ablA 构成可比的第三点）
#
#   ablA 体检：repo=TempRMOT ckpt=checkpoint0059.pth model_keys=908 missing=0 unexpected=0 ✅
#
# 守卫：等前一个 tmux 会话 `sdump` 消失再开跑（不能用「GPU 空闲」判，见 skill §4.2）
# =============================================================================
set -uo pipefail

P=/home/ad/.conda/envs/TempRMOT/bin/python
SCR=/home/xjw/ermot_scripts/inference_statedump.py
REPO=/home/xjw/TempRMOT
ROOT=/home/xjw/statedump/subset_0005
TAG=ablA_nooms
CKPT=/home/xjw/ablation_runs/A_ettl_nooms_v2_b2_60ep/checkpoint0059.pth
BASE="$ROOT/$TAG"
VID=0005

echo "=== 守卫：等待 sdump 会话结束 $(date '+%F %T') ==="
while tmux has-session -t '=sdump' 2>/dev/null; do sleep 60; done
echo "=== 前一格已结束，再等 GPU 无 compute 进程 $(date '+%F %T') ==="
for i in $(seq 1 30); do
  n=$(/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  [ "$n" -eq 0 ] && break
  sleep 20
done
echo "=== 开跑 ablA $(date '+%F %T') ==="

[ -f "$CKPT" ] || { echo "[FATAL] 缺权重"; exit 2; }

if ! $P /home/xjw/ermot_scripts/check_ab_load.py "$REPO" "$CKPT" > "$BASE.load.txt" 2>&1; then
  echo "[FATAL] 加载体检崩溃"; tail -5 "$BASE.load.txt"; exit 3
fi
grep -E "^repo=" "$BASE.load.txt"
grep -q "missing=0 unexpected=0" "$BASE.load.txt" || { echo "[FATAL] 体检未过"; exit 3; }

rm -rf "$BASE"; mkdir -p "$BASE/state" "$BASE/raw" "$BASE/out"

cd "$REPO" || exit 2
export PYTHONPATH="$REPO"
export PYTHONUNBUFFERED=1

DUMP_STATE_DIR="$BASE/state" DUMP_RAW_DIR="$BASE/raw" \
  $P "$SCR" \
  --meta_arch temp_rmot --dataset_file e2e_rmot \
  --rmot_path ../datasets/refer-kitti-v2 \
  --data_txt_path_train ./datasets/data_path/refer-kitti-v2.train \
  --epoch 200 --with_box_refine --lr_drop 100 --lr 2e-4 --lr_backbone 2e-5 \
  --batch_size 1 --num_queries 300 \
  --sample_mode random_interval --sample_interval 1 \
  --sampler_steps 50 90 150 --sampler_lengths 2 3 4 5 \
  --update_query_pos --merger_dropout 0 --dropout 0 --random_drop 0.1 --fp_ratio 0.3 \
  --query_interaction_layer QIM --hist_len 8 \
  --video_ids "$VID" \
  --prob_threshold 0.7 --ref_threshold 0.5 \
  --resume "$CKPT" --output_dir "$BASE/out" > "$BASE/inference.log" 2>&1
rc=$?

NS=$(find "$BASE/state" -name '*.pt' 2>/dev/null | wc -l)
NP=$(find "$BASE/out" -name 'predict.txt' 2>/dev/null | wc -l)
echo "ABLA_DONE rc=$rc state=$NS predict=$NP $(date '+%F %T')"
[ "$NP" -eq 197 ] || { echo "[FATAL] predict.txt=$NP != 197"; tail -20 "$BASE/inference.log"; }
