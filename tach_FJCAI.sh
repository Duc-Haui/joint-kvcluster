#!/bin/bash
# ==============================================================================
# tach_FJCAI.sh - tach moi file/thu muc lien quan gamma/FJCAI ra khoi project WCCC tren server.
#
# Mac dinh CHI LIET KE. Chuyen/xoa phai ghi ro:
#   bash tach_FJCAI.sh            # liet ke, khong dong vao gi
#   bash tach_FJCAI.sh chuyen     # chuyen sang ~/Desktop/DucDang/FJCAI_tach (giu cau truc thu muc)
#   bash tach_FJCAI.sh xoa        # xoa han (khong lay lai duoc)
#
# Giu lai: moi thu muc _g0_ / -g0- (bai WCCC), pred_s*, pred_baseline, logs_SQ, logs_E1, code WCCC.
# Dat file nay o goc repo: ~/Desktop/DucDang/SqueezedAttention-main/
# ==============================================================================
set -u
CHE_DO="${1:-liet_ke}"
GOC="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DICH="${DICH:-$(dirname "$GOC")/FJCAI_tach}"
S="value_aware_squeezed_project/scripts"
R="SqueezedAttention-main"
LB="$R/LongBench"
cd "$GOC" || exit 1

# 1. Danh sach co dinh
DS=(
  FJCAI_2027_Dang_Hong_Duc_en.pdf FJCAI_2027_DANG_HONG_DUC_en.txt
  FJCAI_2027_Dang_Hong_Duc_vi.pdf FJCAI_2027_DANG_HONG_DUC_vi.txt
  ket_qua_thu_nghiem
  $S/ket_qua_gamma $S/ket_qua_vb $S/ket_qua_vb_budget $S/logs_P0
  $S/ket_qua_kept_lim.txt $S/ket_qua_kept_p09.txt $S/ket_qua_P0.txt
  $S/chay_sigmaK_s0.log $S/chay_lien_tuc.log $S/chay_threshold.log
  $S/run_repeat_gamma.sh $S/run_repeat_vb.sh $S/kiem_tra_gamma_layer.py
  $S/kiem_tra_cau_hinh_gamma.py $S/kiem_tra_cau_hinh_chung_gamma.py $S/xu_huong_gamma.py
  $S/chay_threshold.sh $S/chay_P0_kept.sh $S/chay_sigmaK_val.sh $S/chay_co_che_l01.sh
  $S/chay_lien_tuc.sh $S/do_tuong_quan_boost.py $S/do_do_tuong_quan_boost.py
  $S/do_do_tuong_quan_boot.py $S/cham_lai_cat_cau.py $S/xem_mau_cau.py $S/so_voi_fullkv.py
  $S/so_beta_fullkv_loi.py $S/dem_cau_loi.py $S/ve_hinh_longbench.py $S/ve_hinh_vong2.py
  $S/lay_tensor_buoc1.py
  $R/lay_tensor_buoc1.py $R/lay_tensor_vong2.py $R/vong2_phan_tich.py $R/vong2.txt
  $R/ket_qua_buoc1.jsonl $R/ket_qua_vong2.jsonl $R/ket_qua_co_che_l01
  $LB/logs_fjcai
)

# 2. Thu muc du doan / cum co gamma != 0 hoac bien the boost
gamma_khac_0() {   # $1 = ten thu muc; in ra neu gamma != 0 hoac la bien the boost
  local ten="$1" g
  case "$ten" in *-bn*|*-vk*|*_gl*|*placebo*|*CUM_THAT*) echo "$ten"; return;; esac
  g=$(echo "$ten" | sed -nE 's/.*[_-]g([0-9.]+)[_-].*/\1/p')
  [ -n "$g" ] && awk -v g="$g" 'BEGIN{exit !(g+0 != 0)}' && echo "$ten"
}
shopt -s nullglob
for d in "$LB"/pred_*/ "$R"/Clusters-E1-*/; do
  ten="${d%/}"
  t=$(gamma_khac_0 "$(basename "$ten")") && [ -n "$t" ] && DS+=("$ten")
done
shopt -u nullglob

# 3. Thuc hien
n=0; dung=0
for r in "${DS[@]}"; do
  [ -e "$r" ] || continue
  n=$((n + 1)); dung=$((dung + $(du -sk "$r" | cut -f1)))
  case "$CHE_DO" in
    chuyen) mkdir -p "$DICH/$(dirname "$r")" && mv "$r" "$DICH/$r" && echo "[da chuyen] $r" ;;
    xoa)    rm -rf -- "$r" && echo "[da xoa]    $r" ;;
    *)      echo "[se tach]   $r" ;;
  esac
done
echo
case "$CHE_DO" in
  chuyen) echo "Da chuyen $n muc (~$((dung / 1024)) MB) sang $DICH" ;;
  xoa)    echo "Da xoa $n muc (~$((dung / 1024)) MB)" ;;
  *)      echo "$n muc (~$((dung / 1024)) MB) se duoc tach. Chua dong vao gi."
          echo "Chay: bash $(basename "$0") chuyen   (an toan)   hoac   bash $(basename "$0") xoa" ;;
esac
echo "Kiem tra git: git status --short | head   (repo public da sach, khong can commit them)"
