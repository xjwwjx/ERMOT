#!/usr/bin/env bash
# =============================================================================
# 三件套「状态演化」dump —— 子集先行（2026-10-07）
#   子集 = 仅序列 0005（197 条表达式），预估 ~45-55 min/格，三格串行 ≈ 2.5-3 h
#
#   三件套（同一个 ee159ca 家族、同 60ep 配方，只差"跨 query 混合做几次"）：
#     baseline : Baseline(w/ OMS)         34.91/23.34/52.33 @0.6/0.4
#     ermot    : ERMOT                    36.69/25.62/52.68 @0.7/0.4
#     qimsa    : ERMOT + QIM self_attn    35.74/24.29/52.66
#
#   ⚠ qimsa 的权重在 ablB_qimsa worktree 里训练 ⇒ PYTHONPATH 必须指向该 worktree
#     （其中 qim_pro.py:47 = self_attn(q[:, None], ...) 即 L=n 真跨 track）
#
#   ⚠ 状态在 STReasoner 前向时抓取，早于任何分数/参照分数过滤
#     ⇒ 状态指标与 prob/ref 阈值无关，三件套天然可比。
# =============================================================================
set -uo pipefail

P=/home/ad/.conda/envs/TempRMOT/bin/python
SCR=/home/xjw/ermot_scripts/inference_statedump.py
MAIN=/home/xjw/TempRMOT
ABLB=/home/xjw/ablB_qimsa
ROOT=/home/xjw/statedump/subset_0005
VID=0005

COMMON=(
  --meta_arch temp_rmot --dataset_file e2e_rmot
  --rmot_path ../datasets/refer-kitti-v2
  --data_txt_path_train ./datasets/data_path/refer-kitti-v2.train
  --epoch 200 --with_box_refine --lr_drop 100 --lr 2e-4 --lr_backbone 2e-5
  --batch_size 1 --num_queries 300
  --sample_mode random_interval --sample_interval 1
  --sampler_steps 50 90 150 --sampler_lengths 2 3 4 5
  --update_query_pos --merger_dropout 0 --dropout 0 --random_drop 0.1 --fp_ratio 0.3
  --query_interaction_layer QIM --hist_len 8
  --video_ids "$VID"
  --prob_threshold 0.7 --ref_threshold 0.5
)

mkdir -p "$ROOT"

run_cell () {
  local TAG="$1" REPO="$2" CKPT="$3"
  local BASE="$ROOT/$TAG"

  echo "############################################################"
  echo "### [$TAG]  repo=$REPO"
  echo "###        ckpt=$CKPT"
  echo "###        start $(date '+%F %T')"
  echo "############################################################"

  [ -f "$CKPT" ] || { echo "[FATAL] 缺权重 $CKPT"; return 2; }
  [ -f "$SCR"  ] || { echo "[FATAL] 缺脚本 $SCR";   return 2; }

  # ---- 加载体检（§20 铁律：missing 里出现可学习模块名就立刻停）----
  if ! $P /home/xjw/ermot_scripts/check_ab_load.py "$REPO" "$CKPT" > "$BASE.load.txt" 2>&1; then
    echo "[FATAL] 加载体检崩溃"; tail -5 "$BASE.load.txt"; return 3
  fi
  if ! grep -q "missing=0" "$BASE.load.txt"; then
    echo "[FATAL] 加载 missing != 0 —— 会静默退化，停止"
    grep -E "missing\[" "$BASE.load.txt"
    return 3
  fi
  grep -E "^repo=" "$BASE.load.txt"

  rm -rf "$BASE"
  mkdir -p "$BASE/state" "$BASE/raw" "$BASE/out"

  cd "$REPO" || return 2
  export PYTHONPATH="$REPO"
  export PYTHONUNBUFFERED=1

  echo "--- 推理 + 状态 dump  $(date '+%F %T') ---"
  DUMP_STATE_DIR="$BASE/state" DUMP_RAW_DIR="$BASE/raw" \
    $P "$SCR" "${COMMON[@]}" --resume "$CKPT" --output_dir "$BASE/out" \
    > "$BASE/inference.log" 2>&1
  local rc=$?
  echo "    推理 exit=$rc  $(date '+%F %T')"

  local NS NR NP
  NS=$(find "$BASE/state" -name '*.pt' 2>/dev/null | wc -l)
  NR=$(find "$BASE/raw"   -name '*.pt' 2>/dev/null | wc -l)
  NP=$(find "$BASE/out"   -name 'predict.txt' 2>/dev/null | wc -l)
  echo "    state=$NS  raw=$NR  predict.txt=$NP  (期望 197)"
  echo "    state 体积 $(du -sh "$BASE/state" 2>/dev/null | cut -f1)"
  if [ "$NP" -ne 197 ]; then
    echo "[FATAL] predict.txt=$NP != 197"; tail -25 "$BASE/inference.log"; return 4
  fi
  if [ "$NS" -eq 0 ]; then
    echo "[FATAL] state dump 为空"; tail -25 "$BASE/inference.log"; return 4
  fi
  echo "### [$TAG] DONE $(date '+%F %T')"
  echo
  return 0
}

run_cell baseline "$MAIN" "$MAIN/debug_batch2_60_4_one_match/try/checkpoint0039.pth"
rc1=$?
run_cell ermot    "$MAIN" "$MAIN/debug_batch2_60_4_one_match_Temper_enhance/try/checkpoint0039.pth"
rc2=$?
run_cell qimsa    "$ABLB" "/home/xjw/ablation_runs/B_noqimsa_v2_b2_60ep/checkpoint0059.pth"
rc3=$?

echo "============================================================"
echo "SUBSET_ALL_DONE $(date '+%F %T')   rc: baseline=$rc1 ermot=$rc2 qimsa=$rc3"
for t in baseline ermot qimsa; do
  printf "  %-9s state=%-6s raw=%-6s size=%s\n" "$t" \
    "$(find $ROOT/$t/state -name '*.pt' 2>/dev/null | wc -l)" \
    "$(find $ROOT/$t/raw   -name '*.pt' 2>/dev/null | wc -l)" \
    "$(du -sh $ROOT/$t/state 2>/dev/null | cut -f1)"
done
echo "============================================================"
