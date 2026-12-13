#!/bin/bash
# ==============================================================================
# chay_lien_tuc.sh — Chay noi tiep, khong can ngoi canh:
#   1. VAL  : them gamma lon (mac dinh 16 32) de xem gamma tang con tot hon khong
#   2. TEST : gamma 2 4 8 tren qasper, narrativeqa (MFQA-test da co tu luot val)
#   3. Tong hop: chon gamma (val, du moi gamma), bao cao test tung gamma,
#      kiem tra xu huong theo gamma, dem cau loi, ve hinh
# Moi buoc chay lai duoc: phan da xong tu [SKIP].
#
# CACH CHAY (thu muc scripts/), tat terminal van chay tiep:
#   nohup bash chay_lien_tuc.sh > chay_lien_tuc.log 2>&1 &
#   tail -f chay_lien_tuc.log            # xem tien do
# Tuy chon:
#   GAMMA_VAL_THEM="16 32"  GAMMA_TEST="2 4 8"  GAMMA_CHINH=4  SEEDS="0 1 2"
#   BO_VAL=1 (bo buoc 1)    BO_TEST=1 (bo buoc 2)
# ==============================================================================
set -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
SCRIPTS="$(pwd)"
PY="${PY:-python3}"
SEEDS="${SEEDS:-0 1 2}"
GAMMA_CU="${GAMMA_CU:-2 4 8}"
GAMMA_VAL_THEM="${GAMMA_VAL_THEM:-16 32}"
GAMMA_TEST="${GAMMA_TEST:-2 4 8}"
GAMMA_CHINH="${GAMMA_CHINH:-4}"
OUT="${SCRIPTS}/ket_qua_gamma"
mkdir -p "$OUT/figs"
GAMMA_VAL_ALL="$(echo $GAMMA_CU $GAMMA_VAL_THEM | tr ' ' '\n' | sort -n | uniq | tr '\n' ' ')"
export SQ_DEBUG=0 TU_DONG=0          # tong hop lam o buoc 3, khong de run_repeat_gamma ghi de

moc () { echo ""; echo "=================== $(date '+%F %T')  $* ==================="; }

if [ "${BO_VAL:-0}" != "1" ] && [ -n "$GAMMA_VAL_THEM" ]; then
    moc "BUOC 1/3: VAL them gamma = $GAMMA_VAL_THEM"
    DATASETS="qasper_val narrativeqa_val multifieldqa_en" GAMMAS="$GAMMA_VAL_THEM" SEEDS="$SEEDS" \
        bash run_repeat_gamma.sh || echo "!! buoc 1 loi (xem log) - van chay tiep"
    $PY tach_mfqa.py || echo "!! tach_mfqa loi"
fi

if [ "${BO_TEST:-0}" != "1" ]; then
    moc "BUOC 2/3: TEST gamma = $GAMMA_TEST"
    DATASETS="qasper narrativeqa" GAMMAS="$GAMMA_TEST" SEEDS="$SEEDS" \
        bash run_repeat_gamma.sh || echo "!! buoc 2 loi (xem log) - van chay tiep"
fi

moc "BUOC 3/3: TONG HOP"
$PY kiem_tra_gamma_layer.py --gammas "$GAMMA_VAL_ALL" --seeds "$SEEDS" | tee "$OUT/chon_gamma_val_full.txt"
for G in $GAMMA_TEST; do
    $PY kiem_tra_gamma_layer.py --gammas "$G" --seeds "$SEEDS" --bao_cao_test "$G" | tee "$OUT/bao_cao_test_g${G}.txt"
done
$PY xu_huong_gamma.py --gammas "$GAMMA_VAL_ALL" --gammas_test "$GAMMA_TEST" --seeds "$SEEDS" | tee "$OUT/xu_huong_gamma.txt"
$PY dem_cau_loi.py --gammas "$GAMMA_VAL_ALL" --seeds "$SEEDS" | tee "$OUT/dem_cau_loi_val.txt"
$PY dem_cau_loi.py --ds "qasper narrativeqa multifieldqa_en_test" --gammas "$GAMMA_TEST" --seeds "$SEEDS" \
    | tee "$OUT/dem_cau_loi_test.txt"
$PY ve_hinh_longbench.py --gammas "$GAMMA_VAL_ALL" --seeds "$SEEDS" --lang en --out "$OUT/figs" \
    --test "$GAMMA_CHINH" || echo "!! ve hinh loi"
$PY xem_mau_cau.py --gammas "$GAMMA_VAL_ALL" --seed 0 --out "$OUT/mau_cau_val.md" || true
$PY xem_mau_cau.py --ds "qasper narrativeqa multifieldqa_en_test" --gammas "$GAMMA_TEST" --seed 0 \
    --out "$OUT/mau_cau_test.md" || true

moc "XONG. Ket qua trong $OUT"
ls -1 "$OUT" "$OUT/figs"
