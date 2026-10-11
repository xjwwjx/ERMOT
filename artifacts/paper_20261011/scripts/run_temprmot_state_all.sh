#!/usr/bin/env bash
set -euo pipefail
P=/home/ad/.conda/envs/TempRMOT/bin/python
SCR=/home/xjw/ermot_scripts/inference_temprmot_statedump.py
REPO=/home/xjw/TempRMOT_base_official
CKPT=/home/xjw/weights/checkpoint_rk2.pth
ROOT=/home/xjw/statedump/temprmot_official_v2
SMOKE=/home/xjw/statedump/temprmot_official_v2_smoke
cd "$REPO"
export PYTHONPATH="$REPO" PYTHONUNBUFFERED=1 CKPT_ID=0
COMMON=(--meta_arch temp_rmot --dataset_file e2e_rmot --rmot_path /home/xjw/datasets/refer-kitti-v2 --with_box_refine --batch_size 1 --num_queries 300 --sample_mode random_interval --sample_interval 1 --sampler_steps 50 90 150 --sampler_lengths 2 3 4 5 --update_query_pos --merger_dropout 0 --dropout 0 --random_drop 0.1 --fp_ratio 0.3 --query_interaction_layer QIM --hist_len 8 --prob_threshold 0.7 --ref_threshold 0.5 --resume "$CKPT")
mkdir -p "$ROOT" "$SMOKE"
echo "BASELINE_START $(date '+%F %T')"
$P /home/xjw/ermot_scripts/check_ab_load.py "$REPO" "$CKPT" > "$ROOT/load_check.txt" 2>&1
grep '^repo=' "$ROOT/load_check.txt"
grep -q 'missing=0' "$ROOT/load_check.txt"
for mode in plain hook; do
  mkdir -p "$SMOKE/$mode/raw" "$SMOKE/$mode/out"
  if [ "$mode" = hook ]; then export DUMP_STATE_DIR="$SMOKE/$mode/state"; else unset DUMP_STATE_DIR; fi
  EXPR_LIMIT=1 STATE_WORKERS=1 DUMP_RAW_DIR="$SMOKE/$mode/raw" $P "$SCR" "${COMMON[@]}" --video_ids 0005 --output_dir "$SMOKE/$mode/out" > "$SMOKE/$mode/inference.log" 2>&1
done
$P /home/xjw/ermot_scripts/validate_temprmot_smoke.py | tee "$SMOKE/validation.txt"
unset DUMP_STATE_DIR
for vid in 0005 0011 0013 0019; do
  case "$vid" in 0005) expected=197;; 0011) expected=228;; 0013) expected=207;; 0019) expected=230;; esac
  cell="$ROOT/seq$vid/temprmot"
  mkdir -p "$cell/state" "$cell/raw" "$cell/out"
  echo "SEQ$vid START $(date '+%F %T')"
  STATE_WORKERS=4 DUMP_STATE_DIR="$cell/state" DUMP_RAW_DIR="$cell/raw" $P "$SCR" "${COMMON[@]}" --video_ids "$vid" --output_dir "$cell/out" > "$cell/inference.log" 2>&1
  np=$(find "$cell/out" -name predict.txt | wc -l)
  ng=$(find "$cell/out" -name gt.txt | wc -l)
  ns=$(find "$cell/state" -name '*.pt' | wc -l)
  echo "SEQ$vid DONE predictions=$np gt=$ng states=$ns expected=$expected $(date '+%F %T')"
  [ "$np" -eq "$expected" ] && [ "$ng" -eq "$expected" ] && [ "$ns" -gt 0 ]
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $P /home/xjw/ermot_scripts/analyze_state.py "$ROOT/seq$vid" temprmot --out "$ROOT/seq$vid/report_temprmot.json" > "$ROOT/seq$vid/report_temprmot.txt" 2>&1
  echo "SEQ$vid ANALYSIS_DONE $(date '+%F %T')"
done
echo "TEMPRMOT_ALL_DONE $(date '+%F %T')"
