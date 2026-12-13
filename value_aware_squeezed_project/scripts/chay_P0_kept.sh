#!/bin/bash
# ==============================================================================
# chay_P0_kept.sh — P0 trong docs/SPEC_FJCAI.md
# Do kept% (ty le token giu) tren MOI layer cho SQ-T (γ=0) va SQ-T+VB (γ=4), threshold,
# 2 mau qasper_val, nen 70/80/90%. Khoang 30 phut GPU.
#
# CACH DUNG (trong thu muc scripts/):
#   bash chay_P0_kept.sh
# Ket qua: ket_qua_P0.txt  -> gui file nay (hoac 6 dong "TB moi layer").
# ==============================================================================
set -u
cd "$(dirname "$0")"
SCR=$(pwd)
REPO=${REPO:-/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main}
ROOT=${ROOT:-$REPO/LongBench}
OUT="$SCR/ket_qua_P0.txt"
LOGD="$SCR/logs_P0"
mkdir -p "$LOGD"
: > "$OUT"

for g in 0 4; do
  # run_joint_kvcluster.sh bo qua neu file pred da co -> doi ten ban chay thu cu (khong xoa)
  for d in "$ROOT"/pred_E1_b0_g${g}_s0-lim2-bn_thr_gl0-1; do
    [ -d "$d" ] && mv "$d" "${d}.bak_$(date +%m%d%H%M)" && echo "  [doi ten] $d -> .bak_*"
  done
  for p in 0.7 0.8 0.9; do
    log="$LOGD/g${g}_p${p}.log"
    echo "== γ=$g p=$p  $(date +%H:%M) =="
    SQ_BOOST_NORM=1 SQ_SELECT_MODE=threshold SQ_VMODE=gl0-1 BETA=0 GAMMA=$g SQ_SEED=0 \
    SQ_DEBUG=1 SQ_DEBUG_LAYER=-1 SQ_DATASETS=qasper_val SQ_PERCENTILES=$p SQ_LIMIT=2 \
      bash run_joint_kvcluster.sh > "$log" 2>&1
    {
      echo "γ=$g  p=$p  (muc tieu giu $(awk "BEGIN{print 100*(1-$p)}")%)"
      grep "\[SQDBG\]" "$log" | grep -o "L[0-9]* mode=threshold target=[0-9.]* kept=[0-9.]*" \
       | awk '{split($1,l,"L"); split($4,k,"="); s[l[2]]+=k[2]; n[l[2]]++; S+=k[2]; N++}
              END {if (N==0) {print "  !! khong co dong SQDBG (xem log)"; exit}
                   printf "  TB moi layer: %.3f   (%d dong)\n", S/N, N;
                   printf "  L0 %.3f  L1 %.3f  L2 %.3f  L15 %.3f  L31 %.3f\n",
                          s[0]/n[0], s[1]/n[1], s[2]/n[2], s[15]/n[15], s[31]/n[31];
                   lo=1; hi=0; for (i=2;i<32;i++) if (n[i]) {v=s[i]/n[i]; if (v<lo) lo=v; if (v>hi) hi=v}
                   printf "  layer 2-31: min %.3f  max %.3f\n", lo, hi}'
    } | tee -a "$OUT"
  done
done
echo "Xong. Gui file: $OUT"
