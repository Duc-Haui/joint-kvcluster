#!/bin/bash
# ==============================================================================
# run_repeat_gamma.sh — SWEEP GAMMA cho boost theo layer (beta = 0), nhieu seed.
# ==============================================================================
# Moi seed:
#   1. Moc   : gamma = 0, KHONG gate      -> pred_E1_b0_g0_s<S>_bgt
#   2. Sweep : moi gamma trong GAMMAS, chi boost o LAYERS
#                                         -> pred_E1_b0_g<G>_s<S>_bgt_gl0-1
#   3. Xoa thu muc cluster cua seed do, CHI KHI du moi file .jsonl ket qua.
#
# DUNG CHUNG CUM (DUNG_CHUNG_CUM=1, mac dinh):
#   Voi beta = 0 va luat budget, cum (nhan k-means, value_variance) KHONG phu thuoc gamma;
#   gamma chi vao nguong T cua luat threshold, ma luat budget khong dung T.
#   -> cac gamma > 0 dung lai cum cua gamma = 0 (symlink), khong phan cum lai.
#   Loi them: moi gamma dung DUNG cung mot bo cum voi moc -> so sanh theo cap chat hon.
#   Chi bat khi SQ_SELECT_MODE=budget (script ep budget).
#
# CACH DUNG (thu muc scripts/):
#   bash run_repeat_gamma.sh 2>&1 | tee sweep_gamma.log
#   SEEDS=0 bash run_repeat_gamma.sh                       # thu 1 seed truoc
#   GAMMAS="2 4 8" LAYERS=0,1 PCTS="0.7 0.8 0.9" bash run_repeat_gamma.sh
#   DATASETS="qasper narrativeqa" GAMMAS=4 bash run_repeat_gamma.sh   # buoc B (test)
#   SQ_LIMIT=2 SEEDS=0 bash run_repeat_gamma.sh            # chay thu 2 mau
# Chay lai cung lenh neu bi ngat: phan da xong tu [SKIP].
#
# TU DONG SAU KHI CHAY XONG (TU_DONG=1, mac dinh) - can CUNG thu muc scripts/:
#   tach_mfqa.py, xuat_ket_qua.py, kiem_tra_gamma_layer.py, ve_hinh_longbench.py, ve_hinh_vong2.py
#   - DATASETS co *_val  -> tach MFQA, chon gamma (quy tac 1-SE), ve hinh val, in lenh buoc B
#   - DATASETS khong *_val (test) -> bao cao test + ve hinh test cho moi gamma trong GAMMAS
#   - VONG2_JSONL=<file> -> ve them 3 hinh co che
#   - TACH_MFQA=1|0 (mac dinh 1): tach MFQA val/test, DUNG LAI data_val/multifieldqa_en_split.json neu co;
#     MFQA_N_DEV=50 MFQA_SEED=2024 chi dung khi chua co file chia
#   Ket qua: OUT_DIR (mac dinh scripts/ket_qua_gamma/), hinh trong OUT_DIR/figs/
# ==============================================================================
set -e
set -o pipefail

SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VA_PROJECT="${VA_PROJECT:-$(dirname "$SCRIPTS")}"
REPO="${REPO:-$(dirname "$VA_PROJECT")/SqueezedAttention-main}"
AWQ_MODEL_PATH="${AWQ_MODEL_PATH:-$HOME/models/LLaMA-2-7B-32K-AWQ}"
export REPO VA_PROJECT AWQ_MODEL_PATH

SEEDS="${SEEDS:-0 1 2}"
GAMMAS="${GAMMAS:-2 4 8}"
LAYERS="${LAYERS:-0,1}"
PCTS="${PCTS:-0.7 0.8 0.9}"
DATASETS="${DATASETS:-qasper_val narrativeqa_val multifieldqa_en}"
DUNG_CHUNG_CUM="${DUNG_CHUNG_CUM:-1}"
XOA_CUM="${XOA_CUM:-1}"

MODEL_NAME="LLaMA-2-7B-32K"     # phai khop run_joint_kvcluster.sh
PERC_CLUSTERS=5

if [ -n "${SQ_SELECT_MODE:-}" ] && [ "$SQ_SELECT_MODE" != "budget" ]; then
    echo "!! Script nay chi dung luat budget (SQ_SELECT_MODE=$SQ_SELECT_MODE)."; exit 1
fi
export SQ_SELECT_MODE=budget
export SQ_DATASETS="$DATASETS"
export SQ_PERCENTILES="$PCTS"
export SQ_LIMIT="${SQ_LIMIT:-0}"
export SQ_DEBUG="${SQ_DEBUG:-1}"
unset SQ_VBLEND SQ_VMODE SQ_VSHUF

SUFFIX=""
[ "$SQ_LIMIT" -gt 0 ] && SUFFIX="-lim${SQ_LIMIT}"
GL_TAG="_gl${LAYERS//,/-}"
LB="${REPO}/LongBench"

echo "========================================================="
echo "  SWEEP GAMMA (beta=0, luat budget)"
echo "  seeds   : $SEEDS"
echo "  gammas  : 0 (moc, khong gate)  +  $GAMMAS (chi layer $LAYERS)"
echo "  muc nen : $PCTS"
echo "  tap     : $DATASETS"
echo "  dung chung cum: $DUNG_CHUNG_CUM   xoa cum sau seed: $XOA_CUM"
[ "$SQ_LIMIT" -gt 0 ] && echo "  ⚡ CHAY THU $SQ_LIMIT mau - KHONG dung de bao cao"
echo "========================================================="

thieu_cua_seed () {   # in danh sach file ket qua con thieu cua 1 seed
    local S=$1 G d p f
    for G in 0 $GAMMAS; do
        local TEN="pred_E1_b0_g${G}_s${S}${SUFFIX}_bgt"
        [ "$G" != "0" ] && TEN="${TEN}${GL_TAG}"
        for d in $DATASETS; do
            for p in $PCTS; do
                f="${LB}/${TEN}/${MODEL_NAME}_PC${PERC_CLUSTERS}_PERC${p}/${d}.jsonl"
                [ -s "$f" ] || echo "$f"
            done
        done
    done
}

for S in $SEEDS; do
    echo ""
    echo "#########################################################"
    echo "#  SEED $S"
    echo "#########################################################"
    C0="${REPO}/Clusters-E1-b0-g0-s${S}${SUFFIX}"

    echo ">>> [seed $S] MOC gamma=0 (khong gate)"
    ( unset SQ_GAMMA_LAYERS; SQ_SEED=$S BETA=0 GAMMA=0 bash "${SCRIPTS}/run_joint_kvcluster.sh" )

    for G in $GAMMAS; do
        CG="${REPO}/Clusters-E1-b0-g${G}-s${S}${SUFFIX}"
        if [ "$DUNG_CHUNG_CUM" = "1" ] && [ -d "$C0" ] && [ ! -e "$CG" ]; then
            ln -s "$C0" "$CG"
            echo "    [LINK] $(basename "$CG") -> $(basename "$C0")  (dung lai cum gamma=0)"
        fi
        echo ""
        echo ">>> [seed $S] gamma=$G, chi boost layer $LAYERS"
        SQ_GAMMA_LAYERS="$LAYERS" SQ_SEED=$S BETA=0 GAMMA=$G \
            bash "${SCRIPTS}/run_joint_kvcluster.sh"
    done

    if [ "$XOA_CUM" = "1" ]; then
        THIEU="$(thieu_cua_seed "$S")"
        if [ -z "$THIEU" ]; then
            echo "    [RM] seed $S du ket qua -> xoa cluster"
            for G in $GAMMAS; do
                CG="${REPO}/Clusters-E1-b0-g${G}-s${S}${SUFFIX}"
                if [ -L "$CG" ]; then rm -f "$CG"; elif [ -d "$CG" ]; then rm -rf "$CG"; fi
            done
            rm -rf "$C0"
        else
            echo "    [RM] BO QUA seed $S - con thieu $(echo "$THIEU" | wc -l) file, vd:"
            echo "$THIEU" | head -3 | sed 's/^/        /'
        fi
    fi
done

echo ""
echo "========================================================="
echo "  XONG PHAN CHAY. Con thieu:"
TONG=0
for S in $SEEDS; do
    n=$(thieu_cua_seed "$S" | grep -c . || true)
    echo "    seed $S: $n file"
    TONG=$((TONG + n))
done
echo "========================================================="

# ==============================================================================
# TU DONG: tach MFQA -> chon gamma (val) hoac bao cao (test) -> ve hinh
# Tat bang TU_DONG=0. Chi chay khi KHONG con thieu file va khong phai chay thu.
# ==============================================================================
TU_DONG="${TU_DONG:-1}"
PY="${PY:-python}"
OUT_DIR="${OUT_DIR:-${SCRIPTS}/ket_qua_gamma}"
LANG_HINH="${LANG_HINH:-en}"
TACH_MFQA="${TACH_MFQA:-0}"
MFQA_N_DEV="${MFQA_N_DEV:-50}"
MFQA_SEED="${MFQA_SEED:-2024}"
MUC_NEN="$(for p in $PCTS; do printf '%d ' "$(awk "BEGIN{print int($p*100+0.5)}")"; done)"
LAYERS_TAG="${LAYERS//,/-}"
CHUNG=(--root "$LB" --gammas "$GAMMAS" --layers "$LAYERS_TAG" --muc_nen "$MUC_NEN" --seeds "$SEEDS")

if [ "$TU_DONG" != "1" ]; then
    echo "TU_DONG=0 -> dung o day."; exit 0
fi
if [ "$SQ_LIMIT" -gt 0 ]; then
    echo "⚡ Chay thu -> bo qua tong hop va ve hinh."; exit 0
fi
if [ "$TONG" -gt 0 ]; then
    echo "!! Con thieu $TONG file -> chua tong hop. Chay lai cung lenh de chay tiep."; exit 1
fi
mkdir -p "$OUT_DIR"
cd "$SCRIPTS"

# 1. MFQA: tach val / test theo file chia CO SAN (chi khi co multifieldqa_en)
#    TACH_MFQA=1 (mac dinh): goi tach_mfqa.py. No DUNG LAI LongBench/data_val/multifieldqa_en_split.json
#      neu file da co (cung 50 dev / 100 test nhu cac ket qua cu) -> khong chia lai.
#      MFQA_N_DEV, MFQA_SEED chi dung khi CHUA co file chia.
#    TACH_MFQA=0: bo qua (khi da tach bang tay).
if [[ " $DATASETS " == *" multifieldqa_en "* ]]; then
    SPLIT="${LB}/data_val/multifieldqa_en_split.json"
    if [ "$TACH_MFQA" = "1" ]; then
        if [ -f "$SPLIT" ]; then echo ">>> tach_mfqa.py (dung lai $SPLIT)"
        else echo ">>> tach_mfqa.py (CHUA co file chia -> tao moi: ${MFQA_N_DEV} dev, seed ${MFQA_SEED})"; fi
        $PY tach_mfqa.py --pred_root "$LB" --n_dev "$MFQA_N_DEV" --seed "$MFQA_SEED" || echo "!! tach_mfqa.py loi"
    else
        echo ">>> TACH_MFQA=0 -> bo qua tach_mfqa.py (can san multifieldqa_en_val/_test.jsonl)"
    fi
fi

# 2. Val hay test? Co tap *_val -> CHON gamma; khong -> BAO CAO test cho gamma trong GAMMAS
if [[ "$DATASETS" == *_val* ]]; then
    echo ">>> [VAL] chon gamma -> ${OUT_DIR}/chon_gamma_val.txt"
    $PY kiem_tra_gamma_layer.py "${CHUNG[@]}" | tee "${OUT_DIR}/chon_gamma_val.txt" || echo "!! kiem_tra loi"
    G_CHON=$(grep -oP '>>> CHON g = \K[0-9.]+' "${OUT_DIR}/chon_gamma_val.txt" || true)
    [ -n "$G_CHON" ] && echo "$G_CHON" > "${OUT_DIR}/gamma_chon.txt"
    echo ">>> ve hinh val -> ${OUT_DIR}/figs"
    $PY ve_hinh_longbench.py "${CHUNG[@]}" --lang "$LANG_HINH" --out "${OUT_DIR}/figs" || echo "!! ve hinh loi"
    if [ -n "$G_CHON" ]; then
        echo ""
        echo "  gamma chon tren val = $G_CHON  (luu o ${OUT_DIR}/gamma_chon.txt)"
        echo "  Buoc B (test):"
        echo "    DATASETS=\"qasper narrativeqa\" GAMMAS=$G_CHON SEEDS=\"$SEEDS\" bash run_repeat_gamma.sh"
    fi
else
    for G in $GAMMAS; do
        echo ">>> [TEST] bao cao gamma=$G -> ${OUT_DIR}/bao_cao_test_g${G}.txt"
        $PY kiem_tra_gamma_layer.py "${CHUNG[@]}" --bao_cao_test "$G" | tee "${OUT_DIR}/bao_cao_test_g${G}.txt" \
            || echo "!! kiem_tra loi"
        $PY ve_hinh_longbench.py "${CHUNG[@]}" --test "$G" --chi_test --lang "$LANG_HINH" --out "${OUT_DIR}/figs" \
            || echo "!! ve hinh loi"
    done
fi

# 3. Hinh co che (neu co file vong 2): VONG2_JSONL=/duong/dan/ket_qua_vong2.jsonl
if [ -n "${VONG2_JSONL:-}" ] && [ -f "$VONG2_JSONL" ]; then
    echo ">>> ve hinh co che tu $VONG2_JSONL"
    $PY ve_hinh_vong2.py "$VONG2_JSONL" --out "${OUT_DIR}/figs" --lang "$LANG_HINH" || echo "!! ve hinh vong 2 loi"
fi
echo ""
echo "========================================================="
echo "  Tat ca ket qua & hinh: $OUT_DIR"
ls -1 "$OUT_DIR" "$OUT_DIR/figs" 2>/dev/null | sed 's/^/    /'
echo "========================================================="
