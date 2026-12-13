#!/bin/bash
# ==============================================================================
# run_repeat_vb.sh — CHAY LAP NHIEU SEED cho Value-variance Boosting theo layer
#                    (mau: run_repeat.sh) — MOT FILE lam het:
#   1. Kiem tra con thieu gi (moc SQ goc + moi seed x gamma x tap x muc nen)
#   2. Chay phan con thieu (run_joint_kvcluster.sh; moc SQ goc neu thieu)
#   3. Xoa thu muc cluster NGAY sau moi (seed, gamma) — CHI khi ket qua da DU
#   4. Dung truoc khi chay neu o dia con it (MIN_GB)
#   5. Tong hop: tach MFQA, bang F1 / hieu theo cap so voi SQ goc, dem cau loi
# ==============================================================================
# CACH DUNG (thu muc scripts/):
#   bash run_repeat_vb.sh --kiem_tra        # CHI xem con thieu gi + dung luong, khong chay
#   bash run_repeat_vb.sh                   # chay phan thieu -> xoa cum -> tong hop
#   bash run_repeat_vb.sh --tong_hop        # chi tong hop (khong chay mo hinh)
#   FULL_KV=pred_baseline bash run_repeat_vb.sh --tong_hop   # them "do gan Full KV"
#   SEEDS="1 2" bash run_repeat_vb.sh       # chi seed 1, 2
#   GAMMAS="2 4 8" bash run_repeat_vb.sh
#   SQ_SELECT_MODE=budget bash run_repeat_vb.sh    # ClusterKV (luat budget)
#   SQ_LIMIT=2 SEEDS=0 bash run_repeat_vb.sh       # chay thu 2 mau
# Ablation / doi chung cho bai FJCAI (moi lenh tu dat OUT rieng):
#   GAMMA_LAYERS= bash run_repeat_vb.sh            # boost MOI layer (khong gate)
#   CONTROL=dense bash run_repeat_vb.sh            # L0-1 doc toan bo (Full KV), cac layer khac SQ
#   CONTROL=shuf  bash run_repeat_vb.sh            # boost L0-1 bang sigma bi hoan vi (gia duoc)
#   GAMMAS="2 8" DATASETS="qasper_val narrativeqa_val multifieldqa_en" bash run_repeat_vb.sh  # quet gamma tren val
# Chay lai cung lenh neu bi ngat: phan da xong tu [SKIP].
# ==============================================================================
set -o pipefail

# ---------------- duong dan (giong run_repeat.sh) ----------------
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VA_PROJECT="${VA_PROJECT:-$(dirname "$SCRIPTS")}"
REPO="${REPO:-$(dirname "$VA_PROJECT")/SqueezedAttention-main}"
AWQ_MODEL_PATH="${AWQ_MODEL_PATH:-$HOME/models/LLaMA-2-7B-32K-AWQ}"
export REPO VA_PROJECT AWQ_MODEL_PATH
LB="${REPO}/LongBench"
PY="${PY:-python3}"

# ---------------- cau hinh ----------------
SEEDS="${SEEDS:-0 1 2}"
PCTS="${PCTS:-0.7 0.8 0.9}"                     # MOI seed chay du 3 muc nen
DATASETS="${DATASETS:-qasper_val narrativeqa_val multifieldqa_en qasper narrativeqa}"
BETA=0                                          # bai FJCAI: chi boosting, beta = 0 co dinh
GAMMAS="${GAMMAS:-4}"
GAMMA_LAYERS="${GAMMA_LAYERS-0,1}"              # chi boost o cac layer nay (GAMMA_LAYERS= -> moi layer)
CONTROL="${CONTROL:-}"                          # "" | dense (L0-1 Full KV) | shuf (sigma hoan vi)
export SQ_SELECT_MODE="${SQ_SELECT_MODE:-threshold}"   # threshold = SQ goc | budget = ClusterKV
export SQ_BOOST_NORM="${SQ_BOOST_NORM:-1}"     # 1 = duoi -bn (giong cac luot dang chay)
export SQ_LIMIT="${SQ_LIMIT:-0}"
export SQ_DEBUG="${SQ_DEBUG:-0}"
CHAY_MOC="${CHAY_MOC:-1}"                       # 1 = tu chay SQ goc (gamma=0) neu moc con thieu
XOA_CUM="${XOA_CUM:-1}"                         # 1 = xoa cluster sau moi (seed, gamma) khi DU
MIN_GB="${MIN_GB:-40}"                          # dung neu o dia trong < MIN_GB GB
OUT_MAC="${SCRIPTS}/ket_qua_vb"
[ "$SQ_SELECT_MODE" = "budget" ] && OUT_MAC="${OUT_MAC}_budget"
[ -z "$GAMMA_LAYERS" ] && OUT_MAC="${OUT_MAC}_nogate"
[ -n "$CONTROL" ] && OUT_MAC="${OUT_MAC}_${CONTROL}"
OUT="${OUT:-$OUT_MAC}"
FULL_KV="${FULL_KV:-pred_baseline}"             # thu muc Full KV trong LongBench/ ("" = bo qua so voi Full KV)
MODEL_NAME="LLaMA-2-7B-32K"; PERC_CLUSTERS=5   # phai khop run_joint_kvcluster.sh
unset SQ_VBLEND SQ_VMODE SQ_VSHUF SQ_PLACEBO SQ_VAR_SRC SQ_SIGMA_SHUF SQ_DENSE_LAYERS
CTRL_ENV=(); CTRL_TAG=""
case "$CONTROL" in
    "") ;;
    shuf)  CTRL_ENV=(SQ_SIGMA_SHUF=1); CTRL_TAG="_sshuf" ;;
    dense) [ -z "$GAMMA_LAYERS" ] && { echo "!! CONTROL=dense can GAMMA_LAYERS (vd 0,1)"; exit 1; }
           CTRL_ENV=(SQ_DENSE_LAYERS="$GAMMA_LAYERS"); CTRL_TAG="_dense${GAMMA_LAYERS//,/-}" ;;
    *) echo "!! CONTROL phai la '', dense hoac shuf"; exit 1 ;;
esac

CHE_DO="chay"
for x in "$@"; do
    case "$x" in --kiem_tra) CHE_DO="kiem_tra" ;; --tong_hop) CHE_DO="tong_hop" ;; esac
done

# ---------------- ten thu muc (giong het run_joint_kvcluster.sh) ----------------
case "$SQ_SELECT_MODE" in threshold) MODE_TAG="_thr" ;; budget) MODE_TAG="_bgt" ;; adaptive) MODE_TAG="_adp" ;; *) MODE_TAG="" ;; esac
LIMSUF=""; [ "$SQ_LIMIT" -gt 0 ] && LIMSUF="-lim${SQ_LIMIT}"
SUFFIX="$LIMSUF"; [ "$SQ_BOOST_NORM" = "1" ] && SUFFIX="${SUFFIX}-bn"
GL_TAG=""; [ -n "$GAMMA_LAYERS" ] && GL_TAG="_gl${GAMMA_LAYERS//,/-}"
ten_pred ()  { echo "pred_E1_b${BETA}_g${1}_s${2}${SUFFIX}${MODE_TAG}${GL_TAG}${CTRL_TAG}"; }     # gamma seed
ten_cum ()   { echo "Clusters-E1-b${BETA}-g${1}-s${2}${SUFFIX}"; }
ten_moc ()   { echo "pred_s${1}${LIMSUF}${MODE_TAG}"; }                                 # SQ goc
so_cau () {
    local n
    case "$1" in multifieldqa_en) n=150 ;; *) n=200 ;; esac
    [ "$SQ_LIMIT" -gt 0 ] && [ "$SQ_LIMIT" -lt "$n" ] && n=$SQ_LIMIT
    echo "$n"
}
thieu_trong () {   # $1 = ten thu muc pred -> in tung file con thieu
    local d p t f n can
    for p in $PCTS; do
        for t in $DATASETS; do
            f="${LB}/$1/${MODEL_NAME}_PC${PERC_CLUSTERS}_PERC${p}/${t}.jsonl"
            can=$(so_cau "$t"); n=0; [ -f "$f" ] && n=$(wc -l < "$f")
            [ "$n" -lt "$can" ] && echo "$1 PERC${p} ${t} (${n}/${can})"
        done
    done
}
o_trong_gb () { df -BG --output=avail "$REPO" | tail -1 | tr -dc '0-9'; }

# ---------------- 1. kiem tra ----------------
bao_cao_trang_thai () {
    echo ""
    echo "================ TRANG THAI ($(date '+%F %T')) ================"
    printf "  %-48s %s\n" "thu muc" "con thieu"
    local S G n tong=0
    for S in $SEEDS; do
        n=$(thieu_trong "$(ten_moc "$S")" | grep -c .)
        printf "  %-48s %s\n" "$(ten_moc "$S")  [moc SQ goc]" "$n file"; tong=$((tong + n))
        for G in $GAMMAS; do
            n=$(thieu_trong "$(ten_pred "$G" "$S")" | grep -c .)
            printf "  %-48s %s\n" "$(ten_pred "$G" "$S")" "$n file"; tong=$((tong + n))
        done
    done
    echo "  -> TONG con thieu: $tong file"
    echo "  Thu muc cluster dang chiem cho:"
    ( cd "$REPO" && du -sh Clusters-* 2>/dev/null | sort -h | sed 's/^/      /' ) || true
    echo "  O dia trong: $(o_trong_gb) GB  (dung neu < ${MIN_GB} GB)"
    echo "==============================================================="
    THIEU_TONG=$tong
}

xoa_cum_neu_du () {   # $1 gamma  $2 seed
    local C="${REPO}/$(ten_cum "$1" "$2")" n
    [ -d "$C" ] || return 0
    n=$(thieu_trong "$(ten_pred "$1" "$2")" | grep -c .)
    if [ "$n" -eq 0 ]; then
        echo "    [RM] $(basename "$C"): ket qua da du -> xoa ($(du -sh "$C" | cut -f1))"
        rm -rf "$C"
    else
        echo "    [RM] GIU $(basename "$C"): con thieu $n file, vd: $(thieu_trong "$(ten_pred "$1" "$2")" | head -1)"
    fi
}

echo "========================================================="
echo "  VALUE-VARIANCE BOOSTING THEO LAYER — chay lap nhieu seed"
echo "  che do      : $CHE_DO"
echo "  seeds       : $SEEDS   | muc nen: $PCTS"
echo "  datasets    : $DATASETS"
echo "  chon cum    : $SQ_SELECT_MODE ($MODE_TAG)   beta = $BETA"
echo "  gammas      : $GAMMAS   | chi boost layer: ${GAMMA_LAYERS:-moi layer}"
echo "  doi chung   : ${CONTROL:-khong}   | ket qua -> $OUT"
[ "$CONTROL" = "dense" ] && echo "    (dense: layer ${GAMMA_LAYERS} doc toan bo, boost o do vo hieu; cot 'g=G' = ban dense)"
echo "  boost_norm  : $SQ_BOOST_NORM   | ten pred: $(ten_pred '<g>' '<s>')"
echo "  moc         : $(ten_moc '<s>')  (SQ goc, gamma = 0)   tu chay neu thieu: $CHAY_MOC"
echo "  xoa cluster : $XOA_CUM (chi khi du)   | dung neu o trong < ${MIN_GB} GB"
[ "$SQ_LIMIT" -gt 0 ] && echo "  ⚡ CHAY THU $SQ_LIMIT mau - KHONG dung de bao cao"
echo "========================================================="

# ---- doi chung (CONTROL): tu va code 1 lan neu chua co (giu ban .bak_truoc_doi_chung) ----
va_doi_chung () {
    local ML="${REPO}/transformers/src/transformers/models/llama/modeling_llama.py"
    local RJ="${SCRIPTS}/run_joint_kvcluster.sh"
    if ! grep -q SQ_DENSE_LAYERS "$ML"; then
        cp "$ML" "${ML}.bak_truoc_doi_chung"
        $PY - "$ML" <<'PYEOF' || { echo "!! va modeling_llama.py that bai (ban goc o .bak_truoc_doi_chung)"; exit 1; }
import sys
f = sys.argv[1]; s = open(f, encoding="utf-8").read()
a = """        # key_centroids: (1, H, K, D)
        centroids = key_centroids.to(query_states.dtype)
"""
b = a + """
        # DOI CHUNG "L0-1 dense": SQ_DENSE_LAYERS="0,1" -> cac layer nay doc TOAN BO prefix.
        import os as _os_d
        _dl = _os_d.environ.get("SQ_DENSE_LAYERS", "").strip()
        if _dl and getattr(self, "layer_idx", -1) in {int(x) for x in _dl.split(",") if x.strip()}:
            _full = torch.ones(query_states.shape[0], centroid_labels.shape[1],
                               centroid_labels.shape[-1] + self.obs_window,
                               dtype=torch.bool, device=query_states.device)
            if _os_d.environ.get("SQ_DEBUG") == "1":
                print(f"[SQDBG] {_os_d.environ.get('SQ_TAG','')} L{self.layer_idx} mode=dense "
                      f"target=1.000 kept=1.0000 (100.0%) N={_full.shape[-1]}", flush=True)
            return _full
"""
c = """                gamma = 0.0
            avg_score = avg_score * (1.0 + gamma * normalized_variance)
"""
d = """                gamma = 0.0
            _nv = normalized_variance
            if os.environ.get("SQ_SIGMA_SHUF") == "1":
                # DOI CHUNG "sigma ngau nhien": hoan vi sigma~ giua cac cum (co dinh theo layer).
                _gs = torch.Generator(device="cpu").manual_seed(4321 + int(_me))
                _ps = torch.randperm(_nv.shape[-1], generator=_gs).to(_nv.device)
                _nv = _nv[..., _ps]
            avg_score = avg_score * (1.0 + gamma * _nv)
"""
assert s.count(a) == 1, "khong thay doan key_centroids"
assert s.count(c) == 1, "khong thay doan boost co SQ_GAMMA_LAYERS"
s = s.replace(a, b).replace(c, d)
open(f, "w", encoding="utf-8").write(s)
print("    [VA] modeling_llama.py: them SQ_DENSE_LAYERS, SQ_SIGMA_SHUF")
PYEOF
    fi
    if ! grep -q SQ_DENSE_LAYERS "$RJ"; then
        cp "$RJ" "${RJ}.bak_truoc_doi_chung"
        $PY - "$RJ" <<'PYEOF' || { echo "!! va run_joint_kvcluster.sh that bai"; exit 1; }
import sys
f = sys.argv[1]; s = open(f, encoding="utf-8").read()
a = 'export SQ_GAMMA_LAYERS="${SQ_GAMMA_LAYERS:-}"\n'
b = a + """if [ "${SQ_SIGMA_SHUF:-0}" = "1" ]; then VB_TAG="${VB_TAG}_sshuf"; fi
if [ -n "${SQ_DENSE_LAYERS:-}" ]; then VB_TAG="${VB_TAG}_dense${SQ_DENSE_LAYERS//,/-}"; fi
export SQ_SIGMA_SHUF="${SQ_SIGMA_SHUF:-0}" SQ_DENSE_LAYERS="${SQ_DENSE_LAYERS:-}"
"""
assert s.count(a) == 1, "khong thay dong export SQ_GAMMA_LAYERS"
open(f, "w", encoding="utf-8").write(s.replace(a, b))
print("    [VA] run_joint_kvcluster.sh: them duoi _sshuf, _dense")
PYEOF
    fi
}
[ -n "$CONTROL" ] && [ "$CHE_DO" = "chay" ] && va_doi_chung
if [ "$GAMMA_LAYERS" != "" ] && ! grep -q 'SQ_GAMMA_LAYERS' "${SCRIPTS}/run_joint_kvcluster.sh"; then
    echo "!! run_joint_kvcluster.sh chua ho tro SQ_GAMMA_LAYERS -> dung."; exit 1
fi
if [ "$GAMMA_LAYERS" != "" ] && ! grep -q 'SQ_GAMMA_LAYERS' "${REPO}/transformers/src/transformers/models/llama/modeling_llama.py"; then
    echo "!! modeling_llama.py chua co SQ_GAMMA_LAYERS -> gamma se ap dung MOI layer. Dung."; exit 1
fi

bao_cao_trang_thai
[ "$CHE_DO" = "kiem_tra" ] && exit 0

# ---------------- 2 + 3 + 4. chay phan thieu, xoa cum ----------------
if [ "$CHE_DO" = "chay" ]; then
    for S in $SEEDS; do
        echo ""
        echo "#########################################################"
        echo "#  SEED $S"
        echo "#########################################################"
        # moc SQ goc
        n=$(thieu_trong "$(ten_moc "$S")" | grep -c .)
        if [ "$n" -gt 0 ] && [ "$CHAY_MOC" = "1" ]; then
            [ "$(o_trong_gb)" -lt "$MIN_GB" ] && { echo "!! O dia chi con $(o_trong_gb) GB < ${MIN_GB} GB -> dung."; exit 1; }
            echo ">>> [seed $S] moc SQ goc (con thieu $n file)"
            ( unset SQ_GAMMA_LAYERS; SQ_SEED=$S SQ_PERCENTILES="$PCTS" SQ_DATASETS="$DATASETS" \
                bash "${REPO}/run_offline_clustering.sh" ) || echo "!! moc seed $S loi - chay tiep"
        elif [ "$n" -gt 0 ]; then
            echo "    [moc] seed $S con thieu $n file (CHAY_MOC=0 -> bo qua)"
        else
            echo "    [SKIP] moc SQ goc seed $S da du"
        fi
        # gamma > 0, chi layer GAMMA_LAYERS
        for G in $GAMMAS; do
            n=$(thieu_trong "$(ten_pred "$G" "$S")" | grep -c .)
            if [ "$n" -eq 0 ]; then
                echo "    [SKIP] $(ten_pred "$G" "$S") da du"
            else
                [ "$(o_trong_gb)" -lt "$MIN_GB" ] && { echo "!! O dia chi con $(o_trong_gb) GB < ${MIN_GB} GB -> dung (xoa bot cluster roi chay lai)."; exit 1; }
                echo ""
                echo ">>> [seed $S] gamma=$G, chi boost layer ${GAMMA_LAYERS:-moi layer} (con thieu $n file)"
                env "${CTRL_ENV[@]}" SQ_GAMMA_LAYERS="$GAMMA_LAYERS" SQ_SEED=$S SQ_PERCENTILES="$PCTS" SQ_DATASETS="$DATASETS" \
                    BETA=$BETA GAMMA=$G bash "${SCRIPTS}/run_joint_kvcluster.sh" \
                    || echo "!! seed $S gamma $G loi - chay tiep"
            fi
            [ "$XOA_CUM" = "1" ] && xoa_cum_neu_du "$G" "$S"
        done
    done
    bao_cao_trang_thai
fi

# ---------------- 5. tong hop ----------------
if [ "$SQ_LIMIT" -gt 0 ]; then
    echo "⚡ Chay thu -> bo qua tong hop. Xoa ket qua thu:"
    echo "   rm -rf ${REPO}/Clusters-*-lim${SQ_LIMIT}* ${LB}/pred_*-lim${SQ_LIMIT}*"
    exit 0
fi
if [ "${THIEU_TONG:-1}" -gt 0 ]; then
    echo "!! Con thieu ${THIEU_TONG} file -> tong hop tren phan da co (o thieu se bao '--')."
fi
mkdir -p "$OUT"
cd "$SCRIPTS"
if [[ " $DATASETS " == *" multifieldqa_en "* ]] && [ -f tach_mfqa.py ]; then
    echo ">>> tach MFQA (dung lai file chia co san)"
    $PY tach_mfqa.py --pred_root "$LB" || echo "!! tach_mfqa loi"
fi
export MAU_MOC="pred_s{seed}${MODE_TAG}"
export MAU_CH="pred_E1_b${BETA}_g{gamma}_s{seed}${SUFFIX}${MODE_TAG}_gl{layers}${CTRL_TAG}"
L="${GAMMA_LAYERS//,/-}"
MUC=$(for p in $PCTS; do printf '%d ' "$(awk "BEGIN{print int($p*100+0.5)}")"; done)
CHUNG=(--root "$LB" --gammas "$GAMMAS" --layers "$L" --muc_nen "$MUC" --seeds "$SEEDS")
if [ -n "$FULL_KV" ] && [ -d "${LB}/${FULL_KV}" ]; then
    CHUNG+=(--full_kv "${LB}/${FULL_KV}")
    echo ">>> so voi Full KV: ${LB}/${FULL_KV}"
elif [ -n "$FULL_KV" ]; then
    echo "!! khong thay thu muc Full KV ${LB}/${FULL_KV} -> bo qua phan 'gan Full KV' (dat FULL_KV=<ten thu muc>)"
fi
if [ -f kiem_tra_gamma_layer.py ]; then
    echo ">>> VAL  -> $OUT/val.txt"
    $PY kiem_tra_gamma_layer.py "${CHUNG[@]}" | tee "$OUT/val.txt"
    for G in $GAMMAS; do
        echo ">>> TEST gamma=$G -> $OUT/test_g${G}.txt"
        $PY kiem_tra_gamma_layer.py "${CHUNG[@]}" --gammas "$G" --bao_cao_test "$G" | tee "$OUT/test_g${G}.txt"
    done
fi
if [ -f dem_cau_loi.py ]; then
    $PY dem_cau_loi.py --root "$LB" --full_kv "$FULL_KV" --gammas "$GAMMAS" --layers "$L" --p "$PCTS" --seeds "$SEEDS" \
        | tee "$OUT/dem_loi_val.txt"
    $PY dem_cau_loi.py --root "$LB" --full_kv "$FULL_KV" --ds "qasper narrativeqa multifieldqa_en_test" --gammas "$GAMMAS" \
        --layers "$L" --p "$PCTS" --seeds "$SEEDS" | tee "$OUT/dem_loi_test.txt"
fi
if [ -f xem_mau_cau.py ]; then
    $PY xem_mau_cau.py --root "$LB" --gammas "$GAMMAS" --layers "$L" --p "$PCTS" --seed "${SEEDS%% *}" \
        --out "$OUT/mau_cau_val.md" || true
fi
echo ""
echo "========================================================="
echo "  XONG. Ket qua: $OUT"
ls -1 "$OUT" 2>/dev/null | sed 's/^/    /'
echo "========================================================="
