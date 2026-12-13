#!/bin/bash
# ==============================================================================
# chay_sigmaK_val.sh — Phuong an A: boost theo phuong sai KEY (σ_K), tap VAL, 1 seed.
# Giong het lan chay γ=4 σ_V (budget, chi layer 0-1), chi them SQ_VAR_SRC=key.
#
# CACH DUNG (trong thu muc scripts/):
#   bash chay_sigmaK_val.sh kiem_tra   # 1. kiem tra code + GPU, khong chay gi
#   bash chay_sigmaK_val.sh thu        # 2. chay thu 2 mau (vai phut) + kiem tra σ_K da bat
#   bash chay_sigmaK_val.sh chay       # 3. chay that (nen, nohup), log: chay_sigmaK_s0.log
#   bash chay_sigmaK_val.sh danh_gia   # 4. CPU: tach MFQA + so voi Full KV / SQ / σ_V + xlsx
#
# Doi duong dan / tham so bang bien moi truong, vd:  REPO=/duong/dan bash chay_sigmaK_val.sh thu
# ==============================================================================
set -u
cd "$(dirname "$0")"
SCR=$(pwd)
VA=$(cd .. && pwd)
REPO=${REPO:-/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main}
ROOT=${ROOT:-$REPO/LongBench}
VMODE=${SQ_VMODE:-gl0-1}        # phai GIONG lan chay γ=4 σ_V (thu muc ..._bgt_gl0-1)
GAMMA=${GAMMA:-4}
SEED=${SQ_SEED:-0}
PCTS=${SQ_PERCENTILES:-"0.7 0.8 0.9"}
DSS=${SQ_DATASETS:-"qasper_val narrativeqa_val multifieldqa_en"}
RUN=run_joint_kvcluster.sh
PATCH=$VA/patches/offline_clustering_value_aware.py

env_chung() {
  echo SQ_VAR_SRC=key SQ_VMODE=$VMODE BETA=0 GAMMA=$GAMMA SQ_SEED=$SEED SQ_SELECT_MODE=budget
}

kiem_tra() {
  local loi=0
  echo "== Kiem tra =="
  echo "  REPO=$REPO"
  echo "  ROOT=$ROOT"
  [ -d "$ROOT" ] || { echo "  !! khong thay ROOT"; loi=1; }
  if grep -q "SQ_VAR_SRC" "$PATCH"; then echo "  [ok] $PATCH co SQ_VAR_SRC"
  else echo "  !! $PATCH CHUA co SQ_VAR_SRC -> chep ban moi len server truoc"; loi=1; fi
  if grep -q 'SQ_VAR_SRC' "$RUN"; then echo "  [ok] $RUN co dong -vk"
  elif pgrep -f "bash [^ ]*$RUN" >/dev/null; then
    echo "  !! $RUN dang chay -> KHONG sua luc nay (bash doc script dan dan). Doi chay xong."; loi=1
  else
    cp "$RUN" "$RUN.bak_vk"
    sed -i '/SQ_PLACEBO:-0/a if [ "${SQ_VAR_SRC:-value}" = "key" ]; then SUFFIX="${SUFFIX}-vk"; fi' "$RUN"
    if grep -q 'SQ_VAR_SRC' "$RUN"; then echo "  [sua] them dong -vk vao $RUN (ban cu: $RUN.bak_vk)"
    else echo "  !! khong tim thay dong SQ_PLACEBO de chen; them tay dong -vk"; loi=1; fi
  fi
  if [ -f kiem_tra_gamma_layer.py ]; then
    echo "  Bien lan chay γ σ_V (kiem tra SQ_VMODE=$VMODE co khop khong):"
    grep -n "SQ_VMODE\|gl0-1" kiem_tra_gamma_layer.py | head -5 | sed 's/^/    /'
  fi
  local dir_v="$ROOT/pred_E1_b0_g${GAMMA}_s${SEED}_bgt_${VMODE}"
  [ -d "$dir_v" ] && echo "  [ok] co ket qua σ_V de so: $dir_v" || echo "  !! khong thay ket qua σ_V: $dir_v"
  if command -v nvidia-smi >/dev/null; then
    echo "  GPU (MiB dang dung / tong):"
    nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader | sed 's/^/    /'
  fi
  return $loi
}

kiem_sigma() {   # $1 = thu muc cluster σ_K
  python3 - "$1" "$REPO/Clusters-E1-b0-g${GAMMA}-s${SEED}" <<'EOF'
import glob, os, sys, torch
moi, cu = sys.argv[1], sys.argv[2]
fs = sorted(glob.glob(os.path.join(moi, "**", "normalized_variance_*.pt"), recursive=True))
if not fs:
    sys.exit(f"  !! khong thay normalized_variance_*.pt trong {moi}")
f = fs[0]; d = torch.load(f, map_location="cpu")
s = lambda l: float(d[l].abs().sum())
print(f"  {f}\n  tong |σ|: layer0={s(0):.3f} layer1={s(1):.3f} layer2={s(2):.3f}")
ok = s(0) > 0 and s(2) == 0
fc = os.path.join(cu, os.path.relpath(f, moi))
if os.path.exists(fc):
    c = torch.load(fc, map_location="cpu")
    khac = not torch.allclose(d[0].float(), c[0].float())
    print(f"  so voi σ_V ({fc}): layer0 {'KHAC (dung)' if khac else 'GIONG -> σ_K CHUA BAT'}")
    ok = ok and khac
else:
    print("  (khong co file σ_V cung ten de so; bo qua buoc so sanh)")
print("  [ok] σ_K dang duoc dung" if ok else "  !! KIEM TRA LAI truoc khi chay that")
EOF
}

case "${1:-}" in
  kiem_tra) kiem_tra ;;
  thu)
    kiem_tra || exit 1
    echo "== Chay thu 2 mau: qasper_val, nen 90% =="
    env $(env_chung) SQ_DATASETS="qasper_val" SQ_PERCENTILES="0.9" SQ_LIMIT=2 bash $RUN 2>&1 | tail -25
    echo "== Kiem tra thu muc va σ =="
    d="$ROOT/pred_E1_b0_g${GAMMA}_s${SEED}-lim2-vk_bgt_${VMODE}"
    [ -d "$d" ] && echo "  [ok] $d" || echo "  !! khong thay $d (xem ten thu muc trong log o tren)"
    kiem_sigma "$REPO/Clusters-E1-b0-g${GAMMA}-s${SEED}-lim2-vk"
    ;;
  chay)
    kiem_tra || exit 1
    echo "== Chay that: $DSS | nen $PCTS | seed $SEED =="
    nohup env $(env_chung) SQ_DATASETS="$DSS" SQ_PERCENTILES="$PCTS" bash $RUN \
      > "$SCR/chay_sigmaK_s${SEED}.log" 2>&1 &
    echo "  PID $!  —  theo doi: tail -f $SCR/chay_sigmaK_s${SEED}.log"
    ;;
  danh_gia)
    echo "== Tach MFQA (50 val / 100 test) =="
    ROOT=$ROOT python3 tach_mfqa.py
    K="pred_E1_b0_g{g}_s{s}-vk_bgt_${VMODE}"
    echo "== (a) σ_K so voi SQ =="
    python3 so_voi_fullkv.py --root "$ROOT" --tap val --seeds "$SEED" --gamma "$GAMMA" --mau_gamma "$K" --ten sigmaK >/dev/null
    echo "== (b) σ_K so voi σ_V (dung de QUYET DINH) =="
    python3 so_voi_fullkv.py --root "$ROOT" --tap val --seeds "$SEED" --gamma "$GAMMA" \
      --mau_moc "pred_E1_b0_g${GAMMA}_s{s}_bgt_${VMODE}" --mau_gamma "$K" --ten sigmaK_vs_sigmaV >/dev/null
    echo "== (c) σ_V so voi SQ, chi seed $SEED =="
    python3 so_voi_fullkv.py --root "$ROOT" --tap val --seeds "$SEED" --gamma "$GAMMA" --ten sigmaV_s${SEED} >/dev/null
    echo "== Bang xlsx moi cau hinh =="
    python3 kiem_tra_cau_hinh_gamma.py --root "$ROOT"
    echo
    echo "Ket qua trong ket_qua_gamma/:"
    ls -1 ket_qua_gamma/so_voi_fullkv_val_g${GAMMA}_sigma*.md ket_qua_gamma/kiem_tra_cau_hinh_gamma.xlsx 2>/dev/null | sed 's/^/  /'
    echo "QUYET DINH (file sigmaK_vs_sigmaV, cot 'SQ' = σ_V, cot 'γ' = σ_K): giu σ_K neu"
    echo "  (1) Phan 2: Δ giong Full KV TB 9 o > 0 va CI thap > 0;"
    echo "  (2) Phan 1: F1 chuan TB 9 o cua σ_K khong thap hon σ_V qua 1 diem."
    ;;
  *) sed -n 3,13p "$0" ;;
esac
