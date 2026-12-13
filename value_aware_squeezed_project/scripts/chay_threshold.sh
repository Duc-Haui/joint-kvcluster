#!/bin/bash
# ==============================================================================
# chay_threshold.sh — γ boost (σ_V, layer 0-1) o che do THRESHOLD, so truc tiep voi SQ.
# He so boost duoc chuan hoa TB = 1 trong moi head (SQ_BOOST_NORM=1), de γ chi doi
# thu hang cum chu khong keo token tu layer nay sang layer khac qua nguong chung T.
# Ket qua: Clusters-E1-b0-g4-s<seed>-bn/  va  pred_E1_b0_g4_s<seed>-bn_thr_gl0-1/
#
# CACH DUNG (trong thu muc scripts/):
#   bash chay_threshold.sh kiem_tra   # 1. kiem tra code + GPU, khong chay gi
#   bash chay_threshold.sh thu        # 2. chay thu 2 mau + kiem tra σ' va kept% tung layer
#   bash chay_threshold.sh chay       # 3. chay that (nen, nohup), cac seed lan luot
#   bash chay_threshold.sh danh_gia   # 4. CPU: tach MFQA + kept% + bang xlsx
#
# Mac dinh: SEEDS="0 1 2", val + test, nen 70/80/90.  Muon chay 1 seed truoc:
#   SEEDS="0" bash chay_threshold.sh chay
# ==============================================================================
set -u
cd "$(dirname "$0")"
SCR=$(pwd)
VA=$(cd .. && pwd)
REPO=${REPO:-/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main}
ROOT=${ROOT:-$REPO/LongBench}
VMODE=${SQ_VMODE:-gl0-1}
GAMMA=${GAMMA:-4}
SEEDS=${SEEDS:-"0 1 2"}
PCTS=${SQ_PERCENTILES:-"0.7 0.8 0.9"}
DSS=${SQ_DATASETS:-"qasper_val narrativeqa_val multifieldqa_en qasper narrativeqa"}
RUN=run_joint_kvcluster.sh
PATCH=$VA/patches/offline_clustering_value_aware.py

env_chung() {   # $1 = seed
  echo SQ_BOOST_NORM=1 SQ_SELECT_MODE=threshold SQ_VMODE=$VMODE BETA=0 GAMMA=$GAMMA SQ_SEED=$1
}

kiem_tra() {
  local loi=0
  echo "== Kiem tra =="
  [ -d "$ROOT" ] || { echo "  !! khong thay ROOT=$ROOT"; loi=1; }
  if grep -q "SQ_BOOST_NORM" "$PATCH"; then echo "  [ok] $PATCH co SQ_BOOST_NORM"
  else echo "  !! $PATCH CHUA co SQ_BOOST_NORM -> chep ban moi len server"; loi=1; fi
  if grep -q 'SQ_BOOST_NORM' "$RUN"; then echo "  [ok] $RUN co dong -bn"
  elif pgrep -f "bash [^ ]*$RUN" >/dev/null; then
    echo "  !! $RUN dang chay -> KHONG sua luc nay. Doi chay xong."; loi=1
  else
    cp "$RUN" "$RUN.bak_bn"
    sed -i '/SQ_PLACEBO:-0/a if [ "${SQ_BOOST_NORM:-0}" = "1" ]; then SUFFIX="${SUFFIX}-bn"; fi' "$RUN"
    grep -q 'SQ_BOOST_NORM' "$RUN" && echo "  [sua] them dong -bn vao $RUN (ban cu: $RUN.bak_bn)" \
      || { echo "  !! khong chen duoc dong -bn; them tay"; loi=1; }
  fi
  grep -q 'threshold) *MODE_TAG' "$RUN" && echo "  [ok] $RUN ho tro SQ_SELECT_MODE=threshold"
  local n_sq; n_sq=$(ls -d "$ROOT"/pred_s*_thr 2>/dev/null | wc -l)
  echo "  Ket qua SQ (moc) co san: $n_sq thu muc pred_s*_thr"
  if command -v nvidia-smi >/dev/null; then
    echo "  GPU (MiB dang dung / tong):"
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/    /'
  fi
  return $loi
}

kiem_bn() {   # $1 = thu muc cluster
  python3 - "$1" "$GAMMA" <<'EOF'
import glob, os, sys, torch
d, g = sys.argv[1], float(sys.argv[2])
fs = sorted(glob.glob(os.path.join(d, "**", "normalized_variance_0_*.pt"), recursive=True))
if not fs:
    sys.exit(f"  !! khong thay normalized_variance_0_*.pt trong {d}")
nv = torch.load(fs[0], map_location="cpu")
lb = torch.load(fs[0].replace("normalized_variance", "centroids_labels_dict"), map_location="cpu")
ok = True
for l in (0, 1, 2):
    h = 1 + g * nv[l].squeeze(0).float()                      # (H, K)
    lab = lb[l].squeeze(0).long()
    w = torch.zeros_like(h).scatter_add_(1, lab, torch.ones_like(lab, dtype=h.dtype))
    tb = (h * w).sum(-1) / w.sum(-1)
    print(f"  layer {l}: TB(1+γσ') theo token moi head = {tb.min():.4f}..{tb.max():.4f} "
          f"| he so min {h.min():.3f} max {h.max():.3f}")
    ok = ok and torch.allclose(tb, torch.ones_like(tb), atol=1e-3)
print("  [ok] he so da chuan hoa (TB = 1)" if ok else "  !! TB khac 1 -> SQ_BOOST_NORM chua co tac dung")
EOF
}

case "${1:-}" in
  kiem_tra) kiem_tra ;;
  thu)
    kiem_tra || exit 1
    s=${SEEDS%% *}
    echo "== Chay thu 2 mau: qasper_val, nen 90%, seed $s, SQ_DEBUG=1 =="
    env $(env_chung "$s") SQ_DEBUG=1 SQ_DATASETS="qasper_val" SQ_PERCENTILES="0.9" SQ_LIMIT=2 \
      bash $RUN > "$SCR/thu_threshold.log" 2>&1
    tail -15 "$SCR/thu_threshold.log"
    d="$ROOT/pred_E1_b0_g${GAMMA}_s${s}-lim2-bn_thr_${VMODE}"
    [ -d "$d" ] && echo "  [ok] $d" || echo "  !! khong thay $d (xem ten thu muc trong thu_threshold.log)"
    kiem_bn "$REPO/Clusters-E1-b0-g${GAMMA}-s${s}-lim2-bn"
    echo "== kept% thuc te (muc tieu 10%) =="
    grep "\[SQDBG\]" "$SCR/thu_threshold.log" | grep -o "L[0-9]* mode=[a-z]* target=[0-9.]* kept=[0-9.]*" \
      | awk '{split($4,a,"="); split($1,l,"L"); s[l[2]]+=a[2]; n[l[2]]++}
             END {for (k in s) printf "  layer %s: kept TB %.3f (%d dong)\n", k, s[k]/n[k], n[k]}' | sort -k2 -n
    echo "  (log chi in cac layer SQ_DEBUG_LAYER chon; muon xem layer khac: SQ_DEBUG_LAYER=<l>)"
    ;;
  chay)
    kiem_tra || exit 1
    echo "== Chay that: seeds [$SEEDS] | $DSS | nen $PCTS =="
    nohup bash -c "
      for s in $SEEDS; do
        echo \"===== seed \$s =====\"
        env \$(echo $(env_chung X) | sed \"s/SQ_SEED=X/SQ_SEED=\$s/\") \
          SQ_DATASETS=\"$DSS\" SQ_PERCENTILES=\"$PCTS\" bash $RUN
      done" > "$SCR/chay_threshold.log" 2>&1 &
    echo "  PID $!  —  theo doi: tail -f $SCR/chay_threshold.log"
    ;;
  danh_gia)
    echo "== Tach MFQA (50 val / 100 test) =="
    ROOT=$ROOT python3 tach_mfqa.py
    echo "== kept% thuc te (SQ va γ threshold) =="
    python3 kept_pc.py --logs "$ROOT/logs_E1" | tail -40
    echo "== Bang xlsx =="
    python3 kiem_tra_cau_hinh_gamma.py --root "$ROOT"
    echo "Xem sheet so_voi_SQ, dong 'γ=4 σ_V thr' (cung che do threshold voi SQ)."
    ;;
  *) sed -n 3,16p "$0" ;;
esac
