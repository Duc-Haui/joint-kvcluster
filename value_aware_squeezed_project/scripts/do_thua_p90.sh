#!/bin/bash
# do_thua_p90.sh - kiem tra do thua lop 0 (40 cau, seed 0) cua Joint KVCluster beta=0.3 so voi Squeezed.
#   bash do_thua_p90.sh xem    # chi doc log, vai giay, khong can GPU
#   bash do_thua_p90.sh chay   # gom cum + chay lai beta=0.3 o p=70/80/90, roi in bang (can GPU)
# Dat file nay trong value_aware_squeezed_project/scripts/
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
export REPO="${REPO:-$(cd ../../SqueezedAttention-main && pwd)}"
LB="$REPO/LongBench"

xem() {
  LB="$LB" python3 - <<'PY'
import glob, os, re
lb = os.environ["LB"]
def doc(f):
    t = open(f, errors="ignore").read()
    r = re.findall(r"\[SQDBG\][^\n]*?L0 mode=threshold[^\n]*?kept=([\d.]+)[^\n]*?T=(\S+)", t)
    return [float(a) for a, _ in r], [b for _, b in r]
for ds in ("qasper", "narrativeqa", "multifieldqa_en"):
    for p in ("0.7", "0.8", "0.9"):
        f0 = f"{lb}/logs_SQ/{ds}_s0-lim40_thr_PERC{p}.log"
        if not os.path.exists(f0): print(f"{ds:16s} p={p}  THIEU log SQ"); continue
        k0, t0 = doc(f0); s0 = 100 * (1 - sum(k0) / len(k0))
        fs = sorted(glob.glob(f"{lb}/logs_E1*/**/{ds}_b0.3_g0_s0-lim40_thr_PERC{p}.log*", recursive=True))
        if not fs: print(f"{ds:16s} p={p}  SQ bo qua {s0:5.1f}%  THIEU log JKV")
        for f in fs:
            k, t = doc(f)
            if not k: print(f"{ds:16s} p={p}  log JKV rong: {os.path.relpath(f, lb)}"); continue
            s = 100 * (1 - sum(k) / len(k))
            loi = "  <-- SAI: nguong T trung SQ, nhieu kha nang dung nham cum SQ" if sum(x in set(t0) for x in t) > 0.5 * len(t) else "  OK"
            print(f"{ds:16s} p={p}  SQ bo qua {s0:5.1f}%  JKV {s:5.1f}%  chenh {s-s0:+5.1f}{loi}  {os.path.relpath(f, lb)}")
PY
}

chay() {
  H=$(date +%m%d_%H%M%S)
  # Cat rieng ban cu (khong xoa), neu khong script se [SKIP] hoac dung lai cum cu.
  for d in "$LB/pred_E1_b0.3_g0_s0-lim40_thr" "$REPO/Clusters-E1-b0.3-g0-s0-lim40"; do
    if [ -e "$d" ]; then mv "$d" "${d}_cu_$H"; fi
  done
  mkdir -p "$LB/logs_E1_cu_$H"
  for f in "$LB"/logs_E1/*_b0.3_g0_s0-lim40_thr_PERC0.[789].log; do
    if [ -e "$f" ]; then mv "$f" "$LB/logs_E1_cu_$H/"; fi
  done
  SQ_SELECT_MODE=threshold SQ_LIMIT=40 SQ_DEBUG=1 SQ_RM_CLUSTERS=0 SEEDS=0 \
  FULL_PCTS="0.7 0.8 0.9" ONLY=e1 DATASETS="qasper narrativeqa multifieldqa_en" \
  BETAS=0.3 GAMMAS=0 bash run_repeat.sh
  xem | tee ket_qua_do_thua.txt
  echo "Gui lai file: $(pwd)/ket_qua_do_thua.txt"
}

case "${1:-}" in xem) xem ;; chay) chay ;; *) sed -n 2,5p "$0" ;; esac
