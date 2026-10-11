#!/usr/bin/env bash
# ============================================================================
# ERMOT 自家 V2 权重（36.69 那份）零样本跨划分评测 —— 走主库 TempRMOT
# ----------------------------------------------------------------------------
# 与 run_official_zeroshot.sh 的 run_cell 参数逐字相同，唯一差别是权重与代码库：
#   ERMOT V2 权重在主库训练 ⇒ 必须在主库跑（官方权重则必须走 base 库）。
# 权重：debug_batch2_60_4_one_match_Temper_enhance/try/checkpoint0039.pth
#   （同名目录是评测输出目录，真权重在 try/ 子目录 —— 09-28 踩过的坑）
# 身份已验证：rmot_path=refer-kitti-v2、epoch=39、lr_drop=20、912 张量，
#   在主库复现出论文 Table 1 的 36.692 / 25.618 / 52.680。
# 本脚本原本是 run_official_zeroshot.sh 的兜底路径（万一第 3 格没能摘掉）。
# ============================================================================
set -uo pipefail

M=/home/xjw/TempRMOT
P=/home/ad/.conda/envs/TempRMOT/bin/python
CKPT_ERMOT_V2=$M/debug_batch2_60_4_one_match_Temper_enhance/try/checkpoint0039.pth

DUMPROOT=/home/xjw/ermot_scripts/zs_base_dump
ROOT=$M/debug/zeroshot_base
GTF=../datasets/refer-kitti-v1/KITTI/training/image_02
PROBS=0.4,0.5,0.6,0.7,0.8,0.9
REFS=0.2,0.3,0.4,0.5,0.6

mkdir -p "$DUMPROOT" "$ROOT"

run_cell () {
  local LIB="$1" TAG="$2" CKPT="$3" DS="$4" SEQMAP="$5" CID="$6" SCR="$7"
  local DUMP="$DUMPROOT/$TAG" PRED="$ROOT/$TAG/pred" SCAN="$ROOT/$TAG/scan"
  mkdir -p "$ROOT/$TAG"
  echo
  echo "##################################################################"
  echo "# [$TAG]  lib=$LIB"
  echo "#   ckpt=$CKPT"
  echo "#   data=$DS   seqmap=$SEQMAP   ckpt_id=$CID"
  echo "#   开始 $(date '+%F %T')"
  echo "##################################################################"
  if [ ! -f "$CKPT" ]; then echo "[FATAL] 权重不存在: $CKPT —— 跳过"; return 2; fi
  rm -rf "$DUMP" "$PRED" "$SCAN"; mkdir -p "$PRED" "$SCAN"
  cd "$LIB" || return 1
  export PYTHONPATH="$LIB" PYTHONUNBUFFERED=1 DUMP_RAW_DIR="$DUMP" CKPT_ID="$CID"

  echo "--- (1) 推理 + dump（过滤前落盘）---"
  "$P" "$SCR" \
    --meta_arch temp_rmot --dataset_file e2e_rmot \
    --rmot_path "../datasets/$DS" \
    --data_txt_path_train ./datasets/data_path/refer-kitti-v1.train \
    --epoch 200 --with_box_refine --lr_drop 100 --lr 2e-4 --lr_backbone 2e-5 \
    --batch_size 1 --num_queries 300 --sample_mode random_interval --sample_interval 1 \
    --sampler_steps 50 90 150 --sampler_lengths 2 3 4 5 --update_query_pos \
    --merger_dropout 0 --dropout 0 --random_drop 0.1 --fp_ratio 0.3 \
    --query_interaction_layer QIM --hist_len 8 \
    --prob_threshold 0.7 --ref_threshold 0.4 \
    --resume "$CKPT" --output_dir "$PRED" > "$ROOT/$TAG/inference.log" 2>&1
  local NP NPJ
  NP=$(find "$DUMP" -name '*.pt' 2>/dev/null | wc -l)
  NPJ=$(find "$PRED" -name 'predict.txt' 2>/dev/null | wc -l)
  echo "  推理结束 $(date '+%F %T')  dump .pt=$NP  predict.txt=$NPJ  gt.txt=$(find "$PRED" -name gt.txt 2>/dev/null | wc -l)"
  [ "$NP" -eq 0 ] && { echo "[FATAL] dump 为空"; tail -20 "$ROOT/$TAG/inference.log"; return 3; }

  echo "--- (2) 离线阈值扫描 $PROBS x $REFS ---"
  "$P" /home/xjw/ermot_scripts/scan_thr.py "$DUMP" "$PRED" "$SCAN" "$PROBS" "$REFS" \
    > "$ROOT/$TAG/scan.log" 2>&1

  echo "--- (3) TrackEval 逐 tag ---"
  local TAGROOT
  TAGROOT=$(ls -d "$SCAN"/results_epoch* 2>/dev/null | head -1)
  [ -z "$TAGROOT" ] && { echo "[FATAL] 无 scan 产物"; return 4; }
  OUT="$TAGROOT" RES="$ROOT/$TAG/scan_eval.txt" \
  SEQMAP="./datasets/data_path/$SEQMAP" GTFOLDER="$GTF" \
  TITLE="[$TAG] $LIB $DS" \
    bash /home/xjw/ermot_scripts/eval_tags.sh > "$ROOT/$TAG/tags.log" 2>&1

  echo "--- (4) [$TAG] 关键读数 ---"
  grep -E '^p(0\.4|0\.5|0\.6|0\.7)_r(0\.2|0\.3|0\.4|0\.5) ' "$ROOT/$TAG/scan_eval.txt" 2>/dev/null
  echo "  [$TAG] 完成 $(date '+%F %T')"
}

echo "=============== ERMOT V2 权重零样本矩阵（主库）$(date '+%F %T') ==============="
echo " 阈值网格: prob $PROBS x ref $REFS"
# ⚠ 脚本路径必须显式给：主库**没有** inference_scan.py（只有 Jul-13 的 inference.py，无 dump 能力）；
#   ERMOT 权重一直是用 /home/xjw/ermot_scripts/inference_scan.py 跑 dump 的
#   （与 base_official 那份 md5 同为 be581ee，通用脚本，靠 PYTHONPATH 决定导入哪套 models）。
#   09-28 11:48 就是这里传了 "$LIB/inference_scan.py" ⇒ [Errno 2] No such file ⇒ dump=0 ⇒ 两格 FATAL。
SCR=/home/xjw/ermot_scripts/inference_scan.py

run_cell "$M" ermot_v2_rk1 "$CKPT_ERMOT_V2" refer-kitti-v1   seqmap-v1.txt     39 "$SCR"
run_cell "$M" ermot_v2_rkp "$CKPT_ERMOT_V2" refer-kitti-plus seqmap-v1plus.txt 39 "$SCR"

echo
echo "=================== ERMOT 两格完成 $(date '+%F %T') ==================="
echo "参照（同一 seqmap 口径、既有结果）："
echo "  ERMOT debug_res  @ V1   (0.7/0.4): 50.439 / 38.827 / 65.645   [GT_Dets 66461]"
echo "  ERMOT cont50     @ V1   (0.7/0.4): 50.043 / 38.310 / 65.490"
echo "  官方 TempRMOT V1 @ V1   (0.7/0.4): 52.750   (在线 52.498 @0.7/0.5)"
echo "  ERMOT debug_res  @ V1+  (0.7/0.5): 40.766 / 26.789 / 62.176   [GT_Dets 67011]"
echo "ERMOT_ZEROSHOT_DONE $(date '+%F %T')"
