#!/usr/bin/env bash
# 逐 tag 调 TrackEval 并汇总（这套 TrackEval 一次只能评一个 tracker）
#
# 用法：在仓库根目录下运行
#   OUT=<含 <tag>/<video>/<expr>/{gt.txt,predict.txt} 的目录> \
#   RES=<结果文件> [SEQMAP=<seqmap 路径>] [TITLE=<标题>] bash eval_tags.sh
set -uo pipefail
: "${OUT:?必须设置 OUT}"
RES=${RES:-/home/xjw/ermot_scripts/scan_eval2.txt}
SEQMAP=${SEQMAP:-./datasets/data_path/seqmap-v1.txt}
GTFOLDER=${GTFOLDER:-../datasets/refer-kitti-v1/KITTI/training/image_02}
TITLE=${TITLE:-阈值扫描}
P=/home/ad/.conda/envs/TempRMOT/bin/python
: > "$RES"

for tagdir in $(ls -d "$OUT"/*/ 2>/dev/null | sort); do
  tag=$(basename "$tagdir")
  log="$(dirname "$OUT")/te_${tag}.log"
  timeout 1800 "$P" ./TrackEval/scripts/run_mot_challenge.py \
    --METRICS HOTA --SEQMAP_FILE "$SEQMAP" --SKIP_SPLIT_FOL True \
    --GT_FOLDER "$GTFOLDER" \
    --TRACKERS_FOLDER "$tagdir" --TRACKERS_TO_EVAL "$tagdir" \
    --GT_LOC_FORMAT "{gt_folder}{video_id}/{expression_id}/gt.txt" \
    --USE_PARALLEL True --NUM_PARALLEL_CORES 2 --PLOT_CURVES False > "$log" 2>&1
  rc=$?
  line=$(grep "^COMBINED" "$log" | head -1)
  if [ -z "$line" ]; then
    echo "$tag ERROR rc=$rc  $(grep -E 'Traceback|Exception' "$log" | tail -1 | cut -c1-90)" | tee -a "$RES"
  else
    echo "$tag $(echo "$line" | awk '{printf "%.3f %.3f %.3f", $2, $3, $4}')" | tee -a "$RES"
  fi
done
echo "SCAN_EVAL_DONE" >> "$RES"

echo
echo "============================================================================================"
echo "$TITLE（HOTA / DetA / AssA）"
echo "============================================================================================"
RES="$RES" TITLE="$TITLE" $P - <<'PYEOF'
import os, re
res = os.environ["RES"]
rows = {}
for ln in open(res):
    m = re.match(r"^p([0-9.]+)_r([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+)", ln)
    if m:
        rows[(float(m.group(1)), float(m.group(2)))] = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
probs = sorted({k[0] for k in rows}); refs = sorted({k[1] for k in rows})
print("%-10s %s" % ("prob\\ref", "".join("%18s" % ("r=%.1f" % r) for r in refs)))
best = None
for p in probs:
    cells = []
    for r in refs:
        v = rows.get((p, r))
        s = "%.2f/%.2f/%.2f" % v if v else "-"
        cells.append("%18s" % s)
        if v and (best is None or v[0] > best[0]):
            best = (v[0], p, r, v)
    print("%-10s %s" % ("p=%.1f" % p, "".join(cells)))
if best:
    print()
    print("最优 HOTA = %.3f  (prob=%.1f, ref=%.1f)  DetA=%.2f AssA=%.2f"
          % (best[0], best[1], best[2], best[3][1], best[3][2]))
PYEOF
