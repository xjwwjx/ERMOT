#!/usr/bin/env bash
# ============================================================================
# 官方 TempRMOT 权重零样本跨划分评测 —— 必须用 base_official 代码库
# ----------------------------------------------------------------------------
# 【为什么必须换库】2026-09-28 实测：
#   /home/xjw/TempRMOT              （主库，ERMOT 改造版）: missing=24 unexpected=85
#   /home/xjw/TempRMOT_base_official（官方原版）          : missing= 0 unexpected= 1
#   主库把 track_embed 改成多层 transformer_layers.*，而官方权重是单层 track_embed.*
#   ⇒ load_state_dict(strict=False) 静默丢弃整块 track_embed ⇒ 时序分支随机初始化
#   ⇒ dump 里 scores 上限恰好 0.5000（logits≈0）、30 组阈值 HOTA≈0。
#   ERMOT 自己的权重在主库跑是对的（它就是在主库训练的）。
# ============================================================================
set -uo pipefail

B=/home/xjw/TempRMOT_base_official
M=/home/xjw/TempRMOT
P=/home/ad/.conda/envs/TempRMOT/bin/python
CKPT_V2=/home/xjw/weights/checkpoint_rk2.pth
CKPT_V1=/home/xjw/weights/TempRMOT_official.pth
CKPT_ERMOT_V2=$M/debug_batch2_60_4_one_match_Temper_enhance/try/checkpoint0039.pth

DUMPROOT=/home/xjw/ermot_scripts/zs_base_dump
ROOT=$M/debug/zeroshot_base
GTF=../datasets/refer-kitti-v1/KITTI/training/image_02
PROBS=0.4,0.5,0.6,0.7,0.8,0.9
REFS=0.2,0.3,0.4,0.5,0.6

mkdir -p "$DUMPROOT" "$ROOT"
# base 库缺 seqmap-v1plus.txt（diff 实测 Only in 主库）
if [ ! -f "$B/datasets/data_path/seqmap-v1plus.txt" ]; then
  cp "$M/datasets/data_path/seqmap-v1plus.txt" "$B/datasets/data_path/" && echo "已补 seqmap-v1plus.txt 到 base 库"
fi

run_cell () {
  local LIB="$1" TAG="$2" CKPT="$3" DS="$4" SEQMAP="$5" CID="$6"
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
  "$P" "$LIB/inference_scan.py" \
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

echo "=============== 官方权重零样本矩阵（base 库）$(date '+%F %T') ==============="
echo " 阈值网格: prob $PROBS x ref $REFS"
echo " base 库: $B"
echo " 主库    : $M"

# ---------- 第一优先：用户要的「V2 训练的 TempRMOT → V1 / V1+」 ----------
run_cell "$B" offi_v2_rk1 "$CKPT_V2" refer-kitti-v1   seqmap-v1.txt     60
run_cell "$B" offi_v2_rkp "$CKPT_V2" refer-kitti-plus seqmap-v1plus.txt 60
# ---------- 第二优先：KITTI+ 归因（官方 V1 权重 → V1+）—— 09-28 用户要求不做 ----------
# 摘除理由：归因值由 offi_v2_rkp（官方 V2 权重 @ V1+）与 ermot_v2_rkp（我方 V2 权重 @ V1+）
#   在同一训练集（refer-kitti-v2）上给出更干净的对照；offi_v1_rkp 与之功能重叠，省约 40 min GPU。
# ⚠ 摘除【运行中】脚本里的格子必须做「字节等长就地改写」（open 'r+b' + seek + write，不 truncate）：
#   改长度会让 bash 按旧偏移读新文件 → unexpected EOF / EXIT=2（09-28 上午已踩）。
#   生效性判定：目标行字节偏移 > /proc/<bash_pid>/fdinfo/<fd> 的 pos ⇒ 该行尚未读入 ⇒ 补丁必然生效。
#   本次实测：该行偏移 4818，bash(fd 255) pos=4661 ⇒ 生效。具体见 skill §19.6。
# run_cell "$B" offi_v1_rkp "$CKPT_V1" refer-kitti-plus seqmap-v1plus.txt 60   # ← 停用，勿恢复
# ---------- 第三优先：ERMOT 自家 V2 权重 → V1 / V1+（主库）----------
run_cell "$M" ermot_v2_rk1 "$CKPT_ERMOT_V2" refer-kitti-v1   seqmap-v1.txt     39
run_cell "$M" ermot_v2_rkp "$CKPT_ERMOT_V2" refer-kitti-plus seqmap-v1plus.txt 39

echo
echo "=================== 全部完成 $(date '+%F %T') ==================="
echo "参照（同一 seqmap 口径、既有结果）："
echo "  ERMOT debug_res  @ V1   (0.7/0.4): 50.439 / 38.827 / 65.645   [GT_Dets 66461]"
echo "  ERMOT cont50     @ V1   (0.7/0.4): 50.043 / 38.310 / 65.490"
echo "  官方 TempRMOT V1 @ V1   (0.7/0.4): 52.750   (在线 52.498 @0.7/0.5)"
echo "  ERMOT debug_res  @ V1+  (0.7/0.5): 40.766 / 26.789 / 62.176   [GT_Dets 67011]"
echo "  公开 KITTI+ 基线: TransRMOT 35.32 / EchoTrack 37.46 / ReferGPT 43.44 (HOTA)"
echo "ZEROSHOT_BASE_DONE $(date '+%F %T')"
