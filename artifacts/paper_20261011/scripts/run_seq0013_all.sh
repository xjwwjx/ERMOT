#!/usr/bin/env bash
# =============================================================================
# 序列 0013（V2 最难）三格状态 dump + 分析 —— 2026-10-07
#   目的：检验 0005 上的结论（第二次跨 query 混合 → 状态漂移 +36~72%）
#         在难度另一端是否同样成立 ⇒ 回应 Heng Fan 的 bullet (b)
#
#   三格：ermot(36.69) / qimsa(35.74) / ablA_nooms(35.59)
#   预期表达式数 207；单格约 45 min，三格串行 ≈ 2.3 h
#   ⚠ qimsa 必须在 ablB_qimsa worktree 下跑（PYTHONPATH 决定导入哪套 models）
#   ⚠ 输出目录 epoch 号随 ckpt 号：ermot→39，qimsa/ablA→59
# =============================================================================
set -uo pipefail

P=/home/ad/.conda/envs/TempRMOT/bin/python
SCR=/home/xjw/ermot_scripts/inference_statedump.py
MAIN=/home/xjw/TempRMOT
ABLB=/home/xjw/ablB_qimsa
ROOT=/home/xjw/statedump/seq0013
VID=0013
EXPECT=207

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
echo "=========== SEQ0013 START $(date '+%F %T') ==========="

run_cell () {
  local TAG="$1" REPO="$2" CKPT="$3"
  local BASE="$ROOT/$TAG"
  echo "############################################################"
  echo "### [$TAG] repo=$REPO  start $(date '+%F %T')"
  echo "############################################################"
  [ -f "$CKPT" ] || { echo "[FATAL] 缺权重 $CKPT"; return 2; }

  if ! $P /home/xjw/ermot_scripts/check_ab_load.py "$REPO" "$CKPT" > "$BASE.load.txt" 2>&1; then
    echo "[FATAL] 体检崩溃"; tail -5 "$BASE.load.txt"; return 3
  fi
  grep -E "^repo=" "$BASE.load.txt"
  if ! grep -q "missing=0" "$BASE.load.txt"; then
    echo "[FATAL] missing != 0 —— 会静默退化，停止"; grep -E "missing\[" "$BASE.load.txt"; return 3
  fi

  rm -rf "$BASE"; mkdir -p "$BASE/state" "$BASE/raw" "$BASE/out"
  cd "$REPO" || return 2
  export PYTHONPATH="$REPO"
  export PYTHONUNBUFFERED=1

  DUMP_STATE_DIR="$BASE/state" DUMP_RAW_DIR="$BASE/raw" \
    $P "$SCR" "${COMMON[@]}" --resume "$CKPT" --output_dir "$BASE/out" \
    > "$BASE/inference.log" 2>&1
  local rc=$?

  local NS NP
  NS=$(find "$BASE/state" -name '*.pt' 2>/dev/null | wc -l)
  NP=$(find "$BASE/out" -name 'predict.txt' 2>/dev/null | wc -l)
  echo "    exit=$rc  state=$NS  predict.txt=$NP (预期 $EXPECT)  $(date '+%F %T')"
  [ "$NP" -eq "$EXPECT" ] || echo "    ⚠ predict.txt 数不等于预期（不中止，仅提示）"
  [ "$NS" -gt 0 ] || { echo "[FATAL] state dump 为空"; tail -20 "$BASE/inference.log"; return 4; }
  echo "### [$TAG] DONE"
  return 0
}

run_cell ermot "$MAIN" "$MAIN/debug_batch2_60_4_one_match_Temper_enhance/try/checkpoint0039.pth"; r1=$?
run_cell qimsa "$ABLB" "/home/xjw/ablation_runs/B_noqimsa_v2_b2_60ep/checkpoint0059.pth";        r2=$?
run_cell ablA  "$MAIN" "/home/xjw/ablation_runs/A_ettl_nooms_v2_b2_60ep/checkpoint0059.pth";    r3=$?

echo "=========== 三格结束 rc=$r1/$r2/$r3  $(date '+%F %T') ==========="
for t in ermot qimsa ablA_nooms; do
  printf "  %-11s %s 条  %s\n" "$t" \
    "$(ls $ROOT/$t/state/results_epoch*/$VID 2>/dev/null | wc -l)" \
    "$(du -sh $ROOT/$t/state 2>/dev/null | cut -f1)"
done

echo
echo "=========== 开始分析（单线程 BLAS：小矩阵 SVD/CKA 多线程反而慢 5×）$(date '+%F %T') ==========="
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  $P /home/xjw/ermot_scripts/analyze_state.py "$ROOT" ermot qimsa ablA_nooms \
  --out "$ROOT/report_0013_3cell.json" > "$ROOT/report_0013_3cell.txt" 2>&1

echo "=========== SEQ0013 ALL_DONE $(date '+%F %T') ==========="
