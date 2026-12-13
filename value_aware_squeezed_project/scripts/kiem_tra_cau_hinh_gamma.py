#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kiem_tra_cau_hinh_gamma.py — Bang xlsx cho moi cau hinh gamma (che do budget), VAL va TEST.

Cau hinh (dong):  Full KV | SQ | ClusterKV | γ=2,4,8,16,32 (σ_V, layer 0-1) | γ=4 σ_K (neu co)
Khoi (cot):       VAL  = qasper_val, narrativeqa_val, multifieldqa_en_val
                  TEST = qasper, narrativeqa, multifieldqa_en_test      (× nen 70/80/90)
Moi o: MEAN va STD qua cac seed co du file (qa_f1 × 100, nhu xuat_ket_qua.py).

Sheet:
  F1_chuan     F1 LongBench chuan (khong cat)              -> bang chinh cua bai
  F1_sau_cat   F1 sau khi cat phan bia them (bo_bia)        -> phan tich phu
  giong_FullKV_goc  F1 giua NGUYEN VAN cau tra loi va cua Full KV -> do sat Full KV (khong cat)
  giong_FullKV F1 nhu tren, ca hai da cat phan bia              -> phan tich phu
  so_voi_SQ           Δ TB 9 o so voi SQ (threshold, bai bao goc), ghep cap theo cau, CI 95%
  so_voi_ClusterKV    Δ TB 9 o so voi ClusterKV (budget, cung ngan sach), ghep cap theo cau, CI 95%
  chi_tiet     diem tung seed;  bo_qua  o thieu file;  ghi_chu
Hang xam = SQ (moc). O mean: xanh = cao hon SQ, do = thap hon. TB / Δ / thang = cong thuc Excel.

Can xuat_ket_qua.py va cham_lai_cat_cau.py CUNG thu muc.
CACH DUNG:  python3 kiem_tra_cau_hinh_gamma.py --root $ROOT
"""
import argparse
import os
import statistics as st
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xuat_ket_qua import qa_f1                                  # ham cham cua du an
from cham_lai_cat_cau import cat, doc

KHOI = {"VAL": ["qasper_val", "narrativeqa_val", "multifieldqa_en_val"],
        "TEST": ["qasper", "narrativeqa", "multifieldqa_en_test"]}
TEN_DS = {"qasper": "Qasper", "narrativeqa": "NarrQA", "multifieldqa_en_test": "MFQA",
          "qasper_val": "Qasper", "narrativeqa_val": "NarrQA", "multifieldqa_en_val": "MFQA"}
# (nhan, mau thu muc; {s} = seed). Full KV khong co seed.
CAU_HINH = [
    ("Full KV", "pred_baseline/{model}_baseline"),
    ("SQ", "pred_s{s}_thr"),        # Squeezed Attention goc (bai bao), nguong T
    ("ClusterKV", "pred_E1_b0_g0_s{s}_bgt"),  # cung cum SQ, giu dung (1-nen) token/head
    ("γ=2 σ_V", "pred_E1_b0_g2_s{s}_bgt_gl0-1"),   # γ: deu la ClusterKV + boost (budget)
    ("γ=4 σ_V", "pred_E1_b0_g4_s{s}_bgt_gl0-1"),
    ("γ=8 σ_V", "pred_E1_b0_g8_s{s}_bgt_gl0-1"),
    ("γ=16 σ_V", "pred_E1_b0_g16_s{s}_bgt_gl0-1"),
    ("γ=32 σ_V", "pred_E1_b0_g32_s{s}_bgt_gl0-1"),
    ("γ=4 σ_K", "pred_E1_b0_g4_s{s}-vk_bgt_gl0-1"),
    ("γ=4 σ_V thr", "pred_E1_b0_g4_s{s}-bn_thr_gl0-1"),   # SQ (threshold) + boost chuan hoa
]
MOC, MOC_THR, FULL = "ClusterKV", "SQ", "Full KV"
DO = [("F1_chuan", "f1"), ("giong_FullKV_goc", "giong_goc"),
      ("F1_sau_cat", "cat"), ("giong_FullKV", "giong")]
GIONG = ("giong", "giong_goc")   # thuoc do so voi Full KV -> khong co dong Full KV


def f1_cap(a, b):
    if not a.split() and not b.split():
        return 100.0
    return 100 * qa_f1(a, [b])


def thu_thap(a):
    """D[(nhan, khoi, ds, p)] = {seed: {'f1': [..], 'cat': [..], 'giong': [..]}} (diem tung cau)."""
    D, bo_qua, F = {}, [], {}
    for khoi, dss in KHOI.items():
        for ds in dss:
            ff = os.path.join(a.root, CAU_HINH[0][1].format(model=a.model), f"{ds}.jsonl")
            if os.path.exists(ff):
                F[ds] = doc(ff)
            else:
                bo_qua.append((FULL, khoi, ds, "-", "-", ff))
    for nhan, mau in CAU_HINH:
        for khoi, dss in KHOI.items():
            for ds in dss:
                if ds not in F:
                    continue
                Fd = F[ds]
                for p in a.muc_nen:
                    seeds = ["-"] if nhan == FULL else a.seeds
                    for s in seeds:
                        if nhan == FULL:
                            path, R = None, Fd
                        else:
                            path = os.path.join(a.root, mau.format(s=s),
                                                f"{a.model}_PC{a.pc}_PERC{p / 100:g}", f"{ds}.jsonl")
                            if not os.path.exists(path):
                                bo_qua.append((nhan, khoi, ds, p, s, path)); continue
                            R = doc(path)
                            if len(R) != len(Fd) or any(x["answers"] != z["answers"] for x, z in zip(R, Fd)):
                                bo_qua.append((nhan, khoi, ds, p, s, "khac thu tu/so cau voi Full KV")); continue
                        cz = [cat(z["pred"], "bo_bia") for z in Fd]
                        D.setdefault((nhan, khoi, ds, p), {})[s] = {
                            "f1": [100 * qa_f1(x["pred"], x["answers"]) for x in R],
                            "cat": [100 * qa_f1(cat(x["pred"], "bo_bia"), x["answers"]) for x in R],
                            "giong": [f1_cap(cat(x["pred"], "bo_bia"), c) for x, c in zip(R, cz)],
                            "giong_goc": [f1_cap(x["pred"], z["pred"]) for x, z in zip(R, Fd)],
                        }
    return D, bo_qua


def tom_tat(D, key, m):
    """(mean, std, n_seed) qua seed cua diem TB cau."""
    if key not in D:
        return None
    v = [sum(d[m]) / len(d[m]) for d in D[key].values()]
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0), len(v)


def so_voi_moc(a, D, nhan, khoi, m, rng, moc=MOC):
    """Δ TB 9 o (nhan - moc), ghep cap theo cau tren seed chung; CI 95% bootstrap cum theo o."""
    o = []
    for ds in KHOI[khoi]:
        for p in a.muc_nen:
            A, B = D.get((nhan, khoi, ds, p)), D.get((moc, khoi, ds, p))
            if not A or not B:
                return None
            chung = sorted(set(A) & set(B))
            if not chung:
                return None
            h = np.mean([np.array(A[s][m]) - np.array(B[s][m]) for s in chung], axis=0)
            o.append(h)
    m_ = float(np.mean([x.mean() for x in o]))
    bs = np.mean([x[rng.integers(0, len(x), (a.n_boot, len(x)))].mean(1) for x in o], axis=0)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    n_s = min(len(set(D[(nhan, khoi, ds, p)]) & set(D[(moc, khoi, ds, p)]))
              for ds in KHOI[khoi] for p in a.muc_nen)
    return m_, float(lo), float(hi), n_s


def so_voi_sheet(a, D, wb, nhans, ten_sh, moc, tieu_de, FN, XANH, L, Font, FormulaRule):
    rng = np.random.default_rng(0)
    ws = wb.create_sheet(ten_sh)
    cot = ["Cấu hình", "Khối", "Thước đo", f"Δ TB 9 ô (vs {moc})", "CI 95% thấp", "CI 95% cao",
           "Có ý nghĩa?", "Số seed ghép cặp"]
    for j, t in enumerate(cot, 1):
        tieu_de(ws.cell(1, j), t)
    r = 2
    for n in nhans:
        if n == moc:
            continue
        for khoi in KHOI:
            for ten, m in DO:
                if n == FULL and m in GIONG:
                    continue
                x = so_voi_moc(a, D, n, khoi, m, rng, moc) if n != FULL else None
                if n == FULL:
                    A = [tom_tat(D, (FULL, khoi, ds, p), m) for ds in KHOI[khoi] for p in a.muc_nen]
                    B = [tom_tat(D, (moc, khoi, ds, p), m) for ds in KHOI[khoi] for p in a.muc_nen]
                    if all(A) and all(B):
                        x = (st.mean(u[0] for u in A) - st.mean(v[0] for v in B), None, None, "-")
                if not x:
                    continue
                ws.cell(r, 1, n); ws.cell(r, 2, khoi); ws.cell(r, 3, ten)
                ws.cell(r, 4, round(x[0], 4)).number_format = "+0.00;-0.00;0.00"
                if x[1] is not None:
                    ws.cell(r, 5, round(x[1], 4)).number_format = "+0.00;-0.00;0.00"
                    ws.cell(r, 6, round(x[2], 4)).number_format = "+0.00;-0.00;0.00"
                    ws.cell(r, 7, f'=IF(E{r}>0,"có, tốt hơn",IF(F{r}<0,"có, kém hơn","không"))')
                ws.cell(r, 8, x[3])
                for j in range(1, 9):
                    ws.cell(r, j).font = Font(name=FN)
                r += 1
    for j, w in enumerate([13, 7, 14, 16, 12, 12, 14, 16], 1):
        ws.column_dimensions[L(j)].width = w
    ws.freeze_panes = "A2"
    ws.conditional_formatting.add(f"G2:G{max(r, 2)}", FormulaRule(
        formula=['LEFT(G2,6)="có, t"'], font=Font(name=FN, color="2E7D32", bold=True), fill=XANH))
    ws.conditional_formatting.add(f"G2:G{max(r, 2)}", FormulaRule(
        formula=['LEFT(G2,6)="có, k"'], font=Font(name=FN, color="C62828", bold=True)))



def ghi(a, D, bo_qua):
    from openpyxl import Workbook
    from openpyxl.formatting.rule import FormulaRule
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter as L

    FN = "Arial"
    HDR, XAM, XANH = (PatternFill("solid", fgColor=c) for c in ("1F3864", "F2F2F2", "E2EFDA"))
    wb = Workbook()
    wb.remove(wb.active)
    nhans = [n for n, _ in CAU_HINH if any(k[0] == n for k in D)]

    def tieu_de(c, t):
        c.value, c.fill = t, HDR
        c.font = Font(name=FN, bold=True, color="FFFFFF")
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    for ten, m in DO:
        ws = wb.create_sheet(ten)
        tieu_de(ws.cell(1, 1), "Cấu hình"); tieu_de(ws.cell(2, 1), None)
        ws.merge_cells(start_row=1, start_column=1, end_row=2, end_column=1)
        dong = [n for n in nhans if not (m in GIONG and n == FULL)]
        r_moc = 3 + dong.index(MOC)
        c = 2
        khoi_cot = {}
        for khoi in KHOI:
            cot_mean = []
            for ds in KHOI[khoi]:
                for p in a.muc_nen:
                    tieu_de(ws.cell(1, c), f"{khoi} {TEN_DS[ds]} {p}%"); tieu_de(ws.cell(1, c + 1), None)
                    ws.merge_cells(start_row=1, start_column=c, end_row=1, end_column=c + 1)
                    tieu_de(ws.cell(2, c), "mean"); tieu_de(ws.cell(2, c + 1), "std")
                    cot_mean.append(c); c += 2
            for t in (f"{khoi} TB", f"{khoi} Δ TB vs SQ", f"{khoi} thắng SQ"):
                tieu_de(ws.cell(1, c), t); tieu_de(ws.cell(2, c), None)
                ws.merge_cells(start_row=1, start_column=c, end_row=2, end_column=c)
                c += 1
            khoi_cot[khoi] = (cot_mean, c - 3)
        tieu_de(ws.cell(1, c), "seed"); tieu_de(ws.cell(2, c), None)
        ws.merge_cells(start_row=1, start_column=c, end_row=2, end_column=c)
        c_seed = c
        for i, n in enumerate(dong):
            r = 3 + i
            ws.cell(r, 1, n).font = Font(name=FN, bold=(n == MOC))
            ns = set()
            for khoi, (cm, c_tb) in khoi_cot.items():
                j = 0
                for ds in KHOI[khoi]:
                    for p in a.muc_nen:
                        x = tom_tat(D, (n, khoi, ds, p), m)
                        if x:
                            ws.cell(r, cm[j], round(x[0], 4)).number_format = "0.00"
                            s = ws.cell(r, cm[j] + 1, round(x[1], 4))
                            s.number_format = "0.00"; s.font = Font(name=FN, color="808080", size=9)
                            ns.add(x[2])
                        j += 1
                rg = ",".join(f"{L(k)}{r}" for k in cm)
                rg_moc = [f"{L(k)}{r_moc}" for k in cm]
                ws.cell(r, c_tb, f'=IFERROR(AVERAGE({rg}),"")').number_format = "0.00"
                ws.cell(r, c_tb + 1, f'=IFERROR({L(c_tb)}{r}-{L(c_tb)}{r_moc},"")').number_format = "+0.00;-0.00;0.00"
                dem = "+".join(f'IF(AND(ISNUMBER({L(k)}{r}),ISNUMBER({mk})),IF({L(k)}{r}>{mk},1,0),0)'
                               for k, mk in zip(cm, rg_moc))
                ws.cell(r, c_tb + 2, f'=({dem})&"/{len(cm)}"')
            ws.cell(r, c_seed, "-" if n == FULL else "/".join(str(v) for v in sorted(ns)) or "-")
            for j in range(1, c_seed + 1):
                cc = ws.cell(r, j)
                if cc.font is None or cc.font.name != FN:
                    cc.font = Font(name=FN, bold=(n == MOC), color=cc.font.color if cc.font else None)
                if n == MOC:
                    cc.fill = XAM
        last = 2 + len(dong)
        for khoi, (cm, c_tb) in khoi_cot.items():
            for k in cm:
                col = L(k)
                rg = f"{col}3:{col}{last}"
                ws.conditional_formatting.add(rg, FormulaRule(
                    formula=[f"AND(ISNUMBER({col}3),ROW({col}3)<>{r_moc},{col}3>{col}${r_moc})"],
                    font=Font(name=FN, color="2E7D32", bold=True), fill=XANH))
                ws.conditional_formatting.add(rg, FormulaRule(
                    formula=[f"AND(ISNUMBER({col}3),ROW({col}3)<>{r_moc},{col}3<{col}${r_moc})"],
                    font=Font(name=FN, color="C62828")))
                ws.column_dimensions[col].width = 8; ws.column_dimensions[L(k + 1)].width = 6
            for k in range(c_tb, c_tb + 3):
                ws.column_dimensions[L(k)].width = 10
        ws.column_dimensions["A"].width = 13
        ws.row_dimensions[1].height = 32
        ws.freeze_panes = "B3"

    for ten_sh, moc in (("so_voi_ClusterKV", MOC), ("so_voi_SQ", MOC_THR)):
        if not any(k[0] == moc for k in D):
            continue
        so_voi_sheet(a, D, wb, nhans, ten_sh, moc, tieu_de, FN, XANH, L, Font, FormulaRule)

    # ---- chi_tiet
    ws = wb.create_sheet("chi_tiet")
    cot = ["Cấu hình", "Khối", "Dataset", "Nén %", "Seed", "Số câu", "F1 chuẩn", "Giống Full KV (không cắt)",
           "F1 sau cắt", "Giống Full KV (cắt)"]
    for j, t in enumerate(cot, 1):
        tieu_de(ws.cell(1, j), t)
    for (n, khoi, ds, p), S in sorted(D.items(), key=lambda kv: ([x for x, _ in CAU_HINH].index(kv[0][0]),) + kv[0][1:]):
        for s, d in sorted(S.items()):
            row = [n, khoi, ds, p, s, len(d["f1"])] + [round(sum(d[m]) / len(d[m]), 4) for _, m in DO]
            ws.append(row)
            for j in range(1, 11):
                ws.cell(ws.max_row, j).font = Font(name=FN)
                if j >= 7:
                    ws.cell(ws.max_row, j).number_format = "0.00"
    for j, w in enumerate([13, 7, 22, 7, 6, 8, 10, 14, 11, 13], 1):
        ws.column_dimensions[L(j)].width = w
    ws.freeze_panes = "A2"

    # ---- bo_qua
    ws = wb.create_sheet("bo_qua")
    for j, t in enumerate(["Cấu hình", "Khối", "Dataset", "Nén %", "Seed", "Lý do / file thiếu"], 1):
        tieu_de(ws.cell(1, j), t)
    for b in bo_qua:
        ws.append(list(b))
        for j in range(1, 7):
            ws.cell(ws.max_row, j).font = Font(name=FN)
    for j, w in enumerate([13, 7, 22, 7, 6, 90], 1):
        ws.column_dimensions[L(j)].width = w

    # ---- ghi_chu
    ws = wb.create_sheet("ghi_chu")
    ghi_chu = [
        "SQ = Squeezed Attention goc (bai bao): giu token co diem > nguong T hieu chuan offline; "
        "so token giu lai KHONG co dinh (xem kept% bang kept_pc.py).",
        "ClusterKV = cung cum SQ nhung moi head giu dung (1 - muc nen) token (kieu ClusterKV). "
        "Moi cau hinh γ deu chay che do budget -> so voi ClusterKV la cung ngan sach (cong bang nhat).",
        "Mau o mean (cac sheet F1_*): xanh/do = cao/thap hon ClusterKV.",
        "σ_V: boost theo phuong sai value; σ_K: theo phuong sai key (SQ_VAR_SRC=key). Ca hai chi boost layer 0-1.",
        "γ=4 σ_V thr: che do THRESHOLD nhu SQ (nguong T chung), he so boost chuan hoa TB=1 moi head "
        "(SQ_BOOST_NORM=1) -> so voi SQ la cung che do. So token giu lai KHONG co dinh: xem kept_pc.py.",
        f"Root: {a.root}",
        f"Seed yeu cau: {' '.join(a.seeds)}. Cot 'seed' = so seed co du file cho cau hinh do.",
        "F1_chuan: qa_f1 ×100 nhu xuat_ket_qua.py, KHONG cat -> bang chinh, so duoc voi bai bao khac.",
        "F1_sau_cat: cat cau tra loi tai cho mo hinh tu bia tiep ('Question:', 'Answer:', 2 dong trong). "
        "Chi de phan tich, KHONG so voi bai bao khac.",
        "giong_FullKV_goc: F1 giua NGUYEN VAN cau tra loi va NGUYEN VAN cau tra loi Full KV, KHONG xu ly gi. "
        "100 = giong het Full KV. Thuoc do sach nhat cho muc tieu 'giu gan Full KV'.",
        "giong_FullKV: nhu tren nhung ca hai da cat phan bia (bo_bia) -> phan tich phu.",
        "so_voi_ClusterKV / so_voi_SQ: Δ ghep cap theo cau tren cac seed chung voi SQ; CI 95% bootstrap theo cau trong tung o, "
        f"{a.n_boot} lan; 'co y nghia' = CI khong chua 0.",
        "Dong Full KV o so_voi_*: chi la hieu TB (Full KV - SQ), khong co CI.",
        "Mau o mean: xanh = cao hon SQ cung o, do = thap hon SQ. TB, Δ, thang SQ la cong thuc Excel.",
    ]
    for i, t in enumerate(ghi_chu, 1):
        ws.cell(i, 1, t).font = Font(name=FN)
    ws.column_dimensions["A"].width = 130
    for k, t in enumerate(("so_voi_ClusterKV", "so_voi_SQ")):
        if t in wb.sheetnames:
            wb.move_sheet(t, offset=-wb.sheetnames.index(t))
    wb.save(a.out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROOT", "../../SqueezedAttention-main/LongBench"))
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--muc_nen", default="70 80 90")
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", default="5")
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--out", default="ket_qua_gamma/kiem_tra_cau_hinh_gamma.xlsx")
    a = ap.parse_args()
    a.seeds = a.seeds.split()
    a.muc_nen = [int(x) for x in a.muc_nen.split()]
    D, bo_qua = thu_thap(a)
    co_dl = {k[0] for k in D}
    gon = [b for b in bo_qua if b[0] in co_dl or b[0] == FULL]
    for n, _ in CAU_HINH:
        if n not in co_dl and n != FULL:
            gon.append((n, "-", "-", "-", "-", "chua co ket qua nao (chua chay cau hinh nay)"))
    bo_qua = gon
    if not D:
        sys.exit("!! khong doc duoc ket qua nao; kiem tra --root")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    ghi(a, D, bo_qua)
    co = sorted({k[0] for k in D}, key=[x for x, _ in CAU_HINH].index)
    print(f"[ok] {len(D)} o, cau hinh: {', '.join(co)}; {len(bo_qua)} muc bo qua\n-> {a.out}")


if __name__ == "__main__":
    main()
