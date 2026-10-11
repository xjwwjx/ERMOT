#!/usr/bin/env bash
# =============================================================================
# 补测 0011 / 0019 三格状态 dump + 分析 —— 2026-10-08
#
#   目的：把 (a) 的状态演化实验从 2/4 个 V2 测试序列补齐到 4/4
#   预期表达式数：0011 = 228，0019 = 230（0005 = 197，0013 = 207）
#   三格：ermot / qimsa / ablA；单格 458 条 ≈ 1.6 h，三段串行 ≈ 4.8 h + 分析
#
#   ⚠ qimsa 必须在 ablB_qimsa worktree 下跑（PYTHONPATH 决定导入哪套 models）
#   ✅ ablA 用主库跑是【正确】的，已核实：
#      diff 主库 vs ablA_ettl_nooms 的 models/transrmot_pro.py，差异【全部落在
#      `if self.training:` 块内】，推理走的 `else` 分支两版逐字相同。
#      OMS 是纯训练侧改动（改匹配/loss 的施加次数），推理不涉及匹配。
#
#   ⚠ 输出目录 epoch 号随 ckpt 号：ermot → results_epoch39，qimsa/ablA → results_epoch59
#      ⇒ 统计一律用 results_epoch* 通配
#   ⚠ 本脚本 TAG 统一为 ablA（不再用 ablA_nooms），统计/分析与实际目录名保持一致
# =============================================================================
set -uo pipefail

P=/home/ad/.conda/envs/TempRMOT/bin/python
SCR=/home/xjw/ermot_scripts/inference_statedump.py
MAIN=/home/xjw/TempRMOT
ABLB=/home/xjw/ablB_qimsa

echo "############ SEQ0011 + 0019 ALL START $(date '+%F %T') ############"

for VID in 0011 0019; do
  case "$VID" in
    0011) EXPECT=228 ;;
    0019) EXPECT=230 ;;
    *)    EXPECT=0 ;;
  esac
  ROOT=/home/xjw/statedump/seq$VID
  mkdir -p "$ROOT"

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

  run_cell () {
    local TAG="$1" REPO="$2" CKPT="$3"
    local BASE="$ROOT/$TAG"
    echo "############################################################"
    echo "### [seq$VID / $TAG] repo=$REPO  start $(date '+%F %T')"
    echo "############################################################"
    [ -f "$CKPT" ] || { echo "[FATAL] 缺权重 $CKPT"; return 2; }

    if ! $P /home/xjw/ermot_scripts/check_ab_load.py "$REPO" "$CKPT" > "$BASE.load.txt" 2>&1; then
      echo "[FATAL] 加载体检崩溃"; tail -5 "$BASE.load.txt"; return 3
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

    local NS NP NG
    NS=$(find "$BASE/state" -name '*.pt' 2>/dev/null | wc -l)
    NP=$(find "$BASE/out" -name 'predict.txt' 2>/dev/null | wc -l)
    NG=$(find "$BASE/out" -name 'gt.txt' 2>/dev/null | wc -l)
    echo "    exit=$rc  state=$NS  predict.txt=$NP / gt.txt=$NG (预期 $EXPECT)  $(date '+%F %T')"
    [ "$NP" -eq "$EXPECT" ] || echo "    ⚠ predict.txt 数不等于预期（不中止，仅提示）"
    [ "$NS" -gt 0 ] || { echo "[FATAL] state dump 为空"; tail -20 "$BASE/inference.log"; return 4; }
    echo "### [seq$VID / $TAG] DONE $(date '+%F %T')"
    return 0
  }

  run_cell ermot "$MAIN" "$MAIN/debug_batch2_60_4_one_match_Temper_enhance/try/checkpoint0039.pth"; r1=$?
  run_cell qimsa "$ABLB" "/home/xjw/ablation_runs/B_noqimsa_v2_b2_60ep/checkpoint0059.pth";        r2=$?
  run_cell ablA  "$MAIN" "/home/xjw/ablation_runs/A_ettl_nooms_v2_b2_60ep/checkpoint0059.pth";    r3=$?

  echo "=========== seq$VID 三格结束 rc=$r1/$r2/$r3  $(date '+%F %T') ==========="
  for t in ermot qimsa ablA; do
    printf "  %-7s %s 条  %s\n" "$t" \
      "$(ls $ROOT/$t/state/results_epoch*/$VID 2>/dev/null | wc -l)" \
      "$(du -sh $ROOT/$t/state 2>/dev/null | cut -f1)"
  done

  echo "=========== seq$VID 开始分析（单线程 BLAS）$(date '+%F %T') ==========="
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    $P /home/xjw/ermot_scripts/analyze_state.py "$ROOT" ermot qimsa ablA \
    --out "$ROOT/report_${VID}_3cell.json" > "$ROOT/report_${VID}_3cell.txt" 2>&1
  echo "    analyze rc=$?  $(date '+%F %T')"
done

echo "############ SEQ0011 + 0019 ALL_DONE $(date '+%F %T') ############"
for VID in 0011 0019; do
  echo "--- seq$VID ---"
  grep -A3 "序列\|drift" /home/xjw/statedump/seq$VID/report_${VID}_3cell.txt 2>/dev/null | head -8
done
