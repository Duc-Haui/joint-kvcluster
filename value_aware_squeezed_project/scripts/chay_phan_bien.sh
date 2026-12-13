#!/bin/bash
# ==============================================================================
# chay_phan_bien.sh - cac lan chay con thieu cho ban sua WCCCT2027 (WT1014)
#
#   C1 (R2): Joint KVCluster beta=0.3 + luat BUDGET tren TEST, 3 seed, nen 70/80/90
#            -> so voi ClusterKV (pred_E1_b0_g0_s*_bgt, da co) o CUNG muc thua.
#   C2 (R4): kept% (ty le token thuc su doc) o p=0.9, luat threshold, 40 cau, seed 0,
#            cho Squeezed (beta=0) va Joint KVCluster (beta=0.3) -> bo chu "where measured".
#
# CACH DUNG (trong thu muc scripts/ tren may GPU):
#   bash chay_phan_bien.sh thu       # 2 cau/lenh: kiem tra duong ong + do thoi gian
#   bash chay_phan_bien.sh C1        # chay that (nen dung nohup, xem duoi)
#   bash chay_phan_bien.sh C2
#   bash chay_phan_bien.sh bang      # CPU: tach MFQA + kept% + in Table IV
#
#   nohup bash chay_phan_bien.sh C1 > chay_C1.log 2>&1 &
#   Moi lenh co [SKIP] (theo run_repeat.sh) nen bi ngat thi chay lai lenh cu.
# ==============================================================================
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=${REPO:-/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main}
ROOT=${ROOT:-$REPO/LongBench}
export REPO ROOT
BETA_CHON=0.3
TEST_DS="qasper narrativeqa multifieldqa_en"

C1() {  # $1 = so cau (0 = day du)
  SQ_SELECT_MODE=budget SQ_LIMIT="$1" SEEDS="0 1 2" FULL_PCTS="0.7 0.8 0.9" REPEAT_PCT="0.7 0.8 0.9" \
  ONLY=e1 DATASETS="$TEST_DS" BETAS="$BETA_CHON" GAMMAS="0" bash run_repeat.sh
}

C2() {  # $1 = so cau (40 nhu bai bao)
  for DS in $TEST_DS; do
    SQ_SELECT_MODE=threshold SQ_LIMIT="$1" SQ_DEBUG=1 SEEDS="0" FULL_PCTS="0.9" \
    ONLY=sq DATASETS="$DS" BETAS="0" GAMMAS="0" bash run_repeat.sh
    SQ_SELECT_MODE=threshold SQ_LIMIT="$1" SQ_DEBUG=1 SEEDS="0" FULL_PCTS="0.9" \
    ONLY=e1 DATASETS="$DS" BETAS="$BETA_CHON" GAMMAS="0" bash run_repeat.sh
  done
}

case "${1:-}" in
  thu)
    t0=$(date +%s)
    SQ_SELECT_MODE=budget SQ_LIMIT=2 SEEDS="0" FULL_PCTS="0.9" ONLY=e1 \
      DATASETS="qasper" BETAS="$BETA_CHON" GAMMAS="0" bash run_repeat.sh
    echo "== 2 cau qasper, 1 muc nen: $(( $(date +%s) - t0 )) s =="
    ls -d "$ROOT"/pred_E1_b${BETA_CHON}_g0_s0-lim2_bgt/*/ 2>/dev/null || echo "!! khong thay thu muc pred -lim2"
    echo "Xoa ban thu: rm -rf $REPO/Clusters-*-lim2 $ROOT/pred_*-lim2_*"
    ;;
  C1) C1 0 ;;
  C2) C2 40 ;;
  bang)
    python3 tach_mfqa.py --pred_root "$ROOT"
    echo; echo "===== Table IV (test) ====="
    python3 bang_iso_budget.py --root "$ROOT" --beta $BETA_CHON --tap test | tee ket_qua_bang4_test.txt
    echo; echo "===== kept% (C2) ====="
    python3 kept_pc.py --logs "$ROOT/logs_E1" | tee ket_qua_kept_p09.txt | tail -40
    echo; echo "Gui lai 2 file: ket_qua_bang4_test.txt  ket_qua_kept_p09.txt"
    ;;
  *) sed -n 3,18p "$0" ;;
esac
