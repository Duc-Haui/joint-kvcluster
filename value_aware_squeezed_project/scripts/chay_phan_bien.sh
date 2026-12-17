#!/bin/bash
# ==============================================================================
# chay_phan_bien.sh - cac lan chay con thieu cho ban sua WCCCT2027 (WT1014)
#
#   C1 (R2): Joint KVCluster beta=0.3 + luat BUDGET tren TEST, 3 seed, nen 70/80/90
#            -> so voi ClusterKV (pred_E1_b0_g0_s*_bgt, da co) o CUNG muc thua.
#   C2 (R4): kept% (ty le token thuc su doc) o p=0.9, luat threshold, 40 cau, seed 0,
#            cho Squeezed (beta=0) va Joint KVCluster (beta=0.3) -> bo chu "where measured".
#   P95 (R1-O3, cho luan van): nen manh p = 0.95 (va 0.97 neu muon) tren TEST, 3 seed,
#            ClusterKV + Squeezed + Joint KVCluster (beta=0.3, gamma=0). Khong chay lai 70/80/90.
#
# CACH DUNG (trong thu muc scripts/ tren may GPU):
#   bash chay_phan_bien.sh thu       # 2 cau/lenh: kiem tra duong ong + do thoi gian
#   bash chay_phan_bien.sh C1        # chay that (nen dung nohup, xem duoi)
#   bash chay_phan_bien.sh C2
#   bash chay_phan_bien.sh bang      # CPU: tach MFQA + kept% + in Table IV
#
#   --- p >= 95% (chay theo thu tu) ---
#   bash chay_phan_bien.sh kiem95    # kiem tra file nguong cu co muc 0.95/0.97 chua
#   bash chay_phan_bien.sh thu95     # 2 cau qasper o p=0.95, ca 3 phuong phap: do thoi gian
#   bash chay_phan_bien.sh P95       # chay that (~1.4 h / luot; 9 luot cho moi muc p)
#   bash chay_phan_bien.sh bang95    # CPU: bang F1 o p=95 (97)
#
#   --- vi sao mat loi the o p = 95% ---
#   bash chay_phan_bien.sh FID       # co che: sai so attention (Key/Value), seed 0, 30 cau/tap,
#                                    # p = 70/80/90/95, 4 phuong phap (~5 h)
#   bash chay_phan_bien.sh B95       # F1 cung do thua o p = 95%: Joint vs ClusterKV (budget),
#                                    # 3 seed, tap test (~8-9 h)
#   bash chay_phan_bien.sh betatask  # CPU: beta rieng cho tung tap (khong chay GPU)
#   Muon them 0.97:  P_MOI="0.95 0.97" bash chay_phan_bien.sh P95   (va kiem95, bang95)
#
#   nohup bash chay_phan_bien.sh C1 > chay_C1.log 2>&1 &
#   Moi lenh co [SKIP] (theo run_repeat.sh) nen bi ngat thi chay lai lenh cu.
# ==============================================================================
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
REPO=${REPO:-$(cd ../../SqueezedAttention-main && pwd)}
ROOT=${ROOT:-$REPO/LongBench}
export REPO ROOT
BETA_CHON=0.3
TEST_DS="qasper narrativeqa multifieldqa_en"
P_MOI=${P_MOI:-0.95}          # muc nen moi, cach nhau dau cach

# File ket qua $1 (tap $2) da du so cau chua (file bi ngat giua chung -> chua du).
du_file() { [ "$(python3 kiem_tra_du.py file --root "$ROOT" --f "$1" --tap "$2")" = du ]; }

# Mot luot (1 phuong phap, 1 seed) o cac muc P_MOI tren 3 tap test.
#   $1 = sq_thr | sq_bgt | jkv     $2 = seed     $3 = so cau (0 = day du)
P95_1() {
  case "$1" in
    sq_thr) SQ_SELECT_MODE=threshold ONLY=sq BETAS=0 ;;
    sq_bgt) SQ_SELECT_MODE=budget    ONLY=sq BETAS=0 ;;
    jkv)    SQ_SELECT_MODE=threshold ONLY=e1 BETAS=$BETA_CHON ;;
    jkv_bgt) SQ_SELECT_MODE=budget   ONLY=e1 BETAS=$BETA_CHON ;;
  esac
  # SQ_DEBUG=1: ghi [SQDBG] kept% (layer SQ_DEBUG_LAYER, mac dinh 0) vao log; tat: SQ_DEBUG=0
  SQ_DEBUG="${SQ_DEBUG:-1}" SQ_DEBUG_LAYER="${SQ_DEBUG_LAYER:-0}" \
  SQ_SELECT_MODE=$SQ_SELECT_MODE SQ_LIMIT="$3" SEEDS="$2" FULL_PCTS="$P_MOI" REPEAT_PCT="$P_MOI" \
  ONLY=$ONLY DATASETS="$TEST_DS" BETAS="$BETAS" GAMMAS="0" bash run_repeat.sh
}

# File global_threshold_*.pt cu (gom cum truoc khi them 0.95/0.97) thieu khoa moi
# -> pred.py se KeyError. Ham nay chi doc, khong xoa gi.
kiem95() {
  P_MOI="$P_MOI" REPO="$REPO" TEST_DS="$TEST_DS" BETA_CHON="$BETA_CHON" python3 - <<'PY'
import glob, os, torch
repo = os.environ["REPO"]; ps = [float(x) for x in os.environ["P_MOI"].split()]
thu_muc = [f"Clusters-GPU-s{s}" for s in (0, 1, 2)] + \
          [f"Clusters-E1-b{os.environ['BETA_CHON']}-g0-s{s}" for s in (0, 1, 2)]
can_doi = []
for d in thu_muc:
    for ds in os.environ["TEST_DS"].split():
        fs = sorted(glob.glob(os.path.join(repo, d, ds, "global_threshold_*.pt")))
        if not fs:
            print(f"  {d}/{ds}: chua co cum -> se gom cum moi (OK)"); continue
        thieu = [p for p in ps if p not in torch.load(fs[0])]
        print(f"  {d}/{ds}: {len(fs)} file, " + ("THIEU nguong " + str(thieu) if thieu else "du nguong (OK)"))
        if thieu: can_doi.append(d)
if can_doi:
    print("\n!! Can doi ten (KHONG can xoa) cac thu muc sau de gom cum lai voi nguong moi:")
    for d in sorted(set(can_doi)):
        print(f"   mv {os.path.join(repo, d)} {os.path.join(repo, d)}_p90")
    print("   Kiem tra dung luong o dia truoc: df -h " + repo)
else:
    print("\n=> Co the chay P95.")
PY
}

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
  kiem95) kiem95 ;;
  thu95)
    # cum -lim2 cu (tu lan chay thu truoc) khong co nguong 0.95 -> bo de gom lai
    rm -rf "$REPO"/Clusters-*-lim2 "$ROOT"/pred_*-lim2_*
    for m in sq_thr sq_bgt jkv; do
      t0=$(date +%s)
      DATASETS_GOC="$TEST_DS"; TEST_DS="qasper"
      P_MOI="${P_MOI%% *}" P95_1 $m 0 2
      TEST_DS="$DATASETS_GOC"
      echo "== $m: 2 cau qasper, p=${P_MOI%% *}: $(( $(date +%s) - t0 )) s =="
    done
    echo "Xoa ban thu: rm -rf $REPO/Clusters-*-lim2 $ROOT/pred_*-lim2_*"
    ;;
  P95)
    for s in 0 1 2; do
      for m in sq_thr sq_bgt jkv; do
        echo "######## P95: $m  seed $s  p=$P_MOI ########"
        # Bo qua ca luot neu da du file ket qua: tranh gom cum lai (run_repeat.sh
        # chi [SKIP] o buoc pred, buoc gom cum van chay neu thu muc cum da bi xoa).
        case $m in sq_thr) d=pred_s${s}_thr ;; sq_bgt) d=pred_s${s}_bgt ;; jkv) d=pred_E1_b${BETA_CHON}_g0_s${s}_thr ;; esac
        n=0; can=0
        for p in $P_MOI; do for ds in $TEST_DS; do
          can=$((can+1)); du_file "$ROOT/$d/LLaMA-2-7B-32K_PC5_PERC$p/$ds.jsonl" "$ds" && n=$((n+1))
        done; done
        if [ $n -eq $can ]; then echo "    [SKIP] $d: du $n/$can file"; continue; fi
        P95_1 $m $s 0
        # Cum Squeezed (Clusters-GPU-s$s) dung chung cho sq_thr va sq_bgt va KHONG duoc
        # run_repeat.sh tu xoa -> xoa sau sq_bgt neu du 3 file ket qua cho ca thr va bgt.
        if [ "$m" = "sq_bgt" ]; then
          n=0
          for p in $P_MOI; do for r in thr bgt; do for ds in $TEST_DS; do
            du_file "$ROOT/pred_s${s}_${r}/LLaMA-2-7B-32K_PC5_PERC$p/$ds.jsonl" "$ds" && n=$((n+1))
          done; done; done
          can=$(( $(echo $P_MOI | wc -w) * 2 * $(echo $TEST_DS | wc -w) ))
          if [ $n -eq $can ]; then
            echo "    [RM] du $n/$can file -> xoa $REPO/Clusters-GPU-s$s"; rm -rf "$REPO/Clusters-GPU-s$s"
          else
            echo "    [RM] BO QUA Clusters-GPU-s$s (moi co $n/$can file ket qua)"
          fi
        fi
      done
    done
    ;;
  betatask)   # beta rieng cho tung tap, chi doc file pred co san (CPU, vai phut)
    python3 tach_mfqa.py --pred_root "$ROOT"
    python3 bang_beta_task.py --root "$ROOT" | tee ket_qua_beta_task.txt
    echo; echo "Gui lai file: ket_qua_beta_task.txt"
    ;;
  FID)
    N=${N_FID:-30}
    export SQ_FID=1
    for m in sq_thr sq_bgt jkv jkv_bgt; do
      echo "######## FID: $m  seed 0  $N cau/tap ########"
      SQ_DEBUG=0 P_MOI="0.7 0.8 0.9 0.95" P95_1 $m 0 $N
    done
    unset SQ_FID
    rm -rf "$REPO/Clusters-GPU-s0-lim$N"
    python3 phan_tich_fid.py --root "$ROOT" --beta $BETA_CHON --lim $N | tee ket_qua_fid.txt
    echo; echo "Gui lai file: ket_qua_fid.txt"
    ;;
  B95)
    for s in 0 1 2; do
      echo "######## B95: seed $s  beta 0 va $BETA_CHON  budget  p=0.95 ########"
      SQ_SELECT_MODE=budget SQ_DEBUG=1 SEEDS="$s" FULL_PCTS="0.95" REPEAT_PCT="0.95" \
      ONLY=e1 DATASETS="$TEST_DS" BETAS="0 $BETA_CHON" GAMMAS="0" bash run_repeat.sh
    done
    python3 tach_mfqa.py --pred_root "$ROOT"
    python3 bang_iso_budget.py --root "$ROOT" --beta $BETA_CHON --muc_nen "95" | tee ket_qua_b95.txt
    echo; echo "Gui lai file: ket_qua_b95.txt"
    ;;
  bang95)
    python3 tach_mfqa.py --pred_root "$ROOT"
    MN=$(for p in $P_MOI; do python3 -c "print(round($p*100))"; done | tr '\n' ' ')
    python3 bang_chinh.py --root "$ROOT" --beta $BETA_CHON --muc_nen "$MN" --chi_test | tee ket_qua_p95.txt
    echo; echo "===== kept% (layer 0) o p>=95 ====="
    for p in $P_MOI; do
      for f in "$ROOT"/logs_SQ/*_s?_{thr,bgt}_PERC$p.log "$ROOT"/logs_E1/*_b${BETA_CHON}_g0_s?_thr_PERC$p.log; do
        [ -f "$f" ] || continue
        grep -o "kept=[0-9.]*" "$f" | cut -d= -f2 | \
          awk -v n="$(basename "$f")" '{s+=$1; c++} END {if (c) printf "  %-48s kept TB %.1f%%  (%d buoc)\n", n, 100*s/c, c}'
      done
    done | tee -a ket_qua_p95.txt
    echo; echo "Gui lai file: ket_qua_p95.txt"
    ;;
  C2) C2 40 ;;
  bang)
    python3 tach_mfqa.py --pred_root "$ROOT"
    echo; echo "===== Table IV (test) ====="
    python3 bang_iso_budget.py --root "$ROOT" --beta $BETA_CHON --tap test | tee ket_qua_bang4_test.txt
    echo; echo "===== kept% (C2) ====="
    # C2 chi sinh log -lim40, kept_pc.py mac dinh bo qua -lim -> phai co --ca_lim
    { echo "##### Squeezed Attention"; python3 kept_pc.py --logs "$ROOT/logs_SQ" --ca_lim --out kept_pc_SQ
      echo "##### Joint KVCluster";    python3 kept_pc.py --logs "$ROOT/logs_E1" --ca_lim --out kept_pc_E1
    } | tee ket_qua_kept_p09.txt
    echo; echo "Gui lai 2 file: ket_qua_bang4_test.txt  ket_qua_kept_p09.txt"
    ;;
  *) sed -n 3,30p "$0" ;;
esac
