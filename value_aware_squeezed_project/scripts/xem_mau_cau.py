#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xem_mau_cau.py - Vi du cau tra loi cho MOI gamma: moc gamma=0 vs cac gamma (chi layer 0-1), cung seed.

Voi moi (tap, muc nen):
  - Bang tom tat: F1 TB moi gamma, so cau tra loi khac moc, so cau tot hon / kem hon / hoa.
  - Cac cau ma cau tra loi KHAC NHAU giua cac gamma, in canh nhau (moc + moi gamma) kem F1:
      * n cau duoc loi nhieu nhat (theo gamma tot nhat cua cau do)
      * n cau bi thiet nhieu nhat (theo gamma te nhat)

Dat CUNG thu muc voi xuat_ket_qua.py (scripts/).
  python3 xem_mau_cau.py                                   # 3 tap val x 3 muc nen, gamma 2 4 8, seed 0
  python3 xem_mau_cau.py --ds qasper_val --p 0.9 --n 5
  python3 xem_mau_cau.py --gammas "2 4 8" --seed 1 --out ket_qua_gamma/mau_cau_s1.md
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xuat_ket_qua as X  # noqa: E402
import kiem_tra_gamma_layer as K  # noqa: E402

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../SqueezedAttention-main/LongBench")
TAP_VAL = "qasper_val narrativeqa_val multifieldqa_en_val"


def doc(f):
    with open(f, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def f1(pred, answers, goc):
    if goc in X.CAT_DONG_DAU:
        pred = pred.lstrip("\n").split("\n")[0]
    return 100.0 * X.qa_f1(pred, answers)


_CACHE_MFQA = {}


def cau_hoi(root, ds):
    p = os.path.join(root, "data_val", f"{ds}.jsonl")
    if os.path.exists(p):
        return [r.get("input", "") for r in doc(p)]
    if ds.startswith("multifieldqa_en"):
        try:
            if "full" not in _CACHE_MFQA:
                from datasets import load_dataset
                _CACHE_MFQA["full"] = [r["input"] for r in
                                       load_dataset("THUDM/LongBench", "multifieldqa_en", split="test")]
            full = _CACHE_MFQA["full"]
            sp = json.load(open(os.path.join(root, "data_val", "multifieldqa_en_split.json")))
            if ds.endswith("_val"):
                return [full[i] for i in sp["dev"]]
            if ds.endswith("_test"):
                return [full[i] for i in sp["test"]]
            return full
        except Exception:
            return None
    return None


def ngan(s, k=300):
    s = " ".join(str(s).split())
    return s if len(s) <= k else s[:k] + " ..."


def mot_o(a, root, ds, p, P):
    cfg = f"{a.model}_PC5_PERC{p}"
    files = {"0": os.path.join(root, K.ten_thu_muc("0", a.seed, a.layers), cfg, f"{ds}.jsonl")}
    for g in a.gammas:
        files[g] = os.path.join(root, K.ten_thu_muc(g, a.seed, a.layers), cfg, f"{ds}.jsonl")
    thieu = [f for f in files.values() if not os.path.exists(f)]
    P(f"\n# {ds} — nén {int(round(float(p) * 100))}% — seed {a.seed}\n")
    if thieu:
        P(f"_Thiếu file: {', '.join(thieu)}_\n")
        return
    D = {g: doc(f) for g, f in files.items()}
    n = len(D["0"])
    if any(len(v) != n for v in D.values()):
        P(f"_Số câu khác nhau giữa các file: { {g: len(v) for g, v in D.items()} }_\n")
        return
    goc = ds.replace("_val", "").replace("_test", "")
    Q = cau_hoi(root, ds)
    S = {g: [f1(r["pred"], r["answers"], goc) for r in D[g]] for g in D}
    keys = ["0"] + a.gammas

    # --- bang tom tat ---
    P("| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |")
    P("|---|---|---|---|---|---|---|")
    P(f"| γ=0 (mốc) | {sum(S['0']) / n:.2f} | | | | | |")
    for g in a.gammas:
        khac = [i for i in range(n) if D[g][i]["pred"].strip() != D["0"][i]["pred"].strip()]
        tot = sum(S[g][i] > S["0"][i] for i in khac)
        kem = sum(S[g][i] < S["0"][i] for i in khac)
        P(f"| γ={g} | {sum(S[g]) / n:.2f} | {(sum(S[g]) - sum(S['0'])) / n:+.2f} | "
          f"{len(khac)}/{n} ({100 * len(khac) / n:.0f}%) | {tot} | {kem} | {len(khac) - tot - kem} |")
    P("")

    # --- cau khac nhau giua bat ky cau hinh nao ---
    khac_any = [i for i in range(n) if len({D[g][i]["pred"].strip() for g in keys}) > 1]
    loi = sorted(khac_any, key=lambda i: -(max(S[g][i] for g in a.gammas) - S["0"][i]))
    loi = [i for i in loi if max(S[g][i] for g in a.gammas) > S["0"][i]][: a.n]
    thiet = sorted(khac_any, key=lambda i: (min(S[g][i] for g in a.gammas) - S["0"][i]))
    thiet = [i for i in thiet if min(S[g][i] for g in a.gammas) < S["0"][i]][: a.n]

    def khoi(tieu_de, idx):
        P(f"## {tieu_de}\n")
        if not idx:
            P("_(không có)_\n")
        for i in idx:
            P(f"### Câu #{i} — F1: " + ", ".join(f"γ={g}: {S[g][i]:.0f}" for g in keys))
            if Q and i < len(Q) and Q[i]:
                P(f"- **Câu hỏi:** {ngan(Q[i])}")
            P(f"- **Đáp án:** {' | '.join(ngan(x, 150) for x in D['0'][i]['answers'][:3])}")
            for g in keys:
                nhan = "γ=0 (mốc)" if g == "0" else f"γ={g}"
                P(f"- **{nhan}:** {ngan(D[g][i]['pred'])}")
            P("")

    khoi("Được lợi nhiều nhất (γ tốt nhất so với mốc)", loi)
    khoi("Bị thiệt nhiều nhất (γ tệ nhất so với mốc)", thiet)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROOT", _ROOT))
    ap.add_argument("--ds", default=TAP_VAL, help="mot hoac nhieu tap, cach nhau boi dau cach")
    ap.add_argument("--p", default="0.7 0.8 0.9", help="muc nen dang 0.7 0.8 0.9")
    ap.add_argument("--gammas", default="2 4 8")
    ap.add_argument("--layers", default="0-1")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--n", type=int, default=3, help="so cau moi chieu (loi / thiet) cho moi o")
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--out", default="ket_qua_gamma/mau_cau.md")
    a = ap.parse_args()
    a.gammas = a.gammas.split()
    root = os.path.abspath(a.root)
    out = []
    out.append(f"# Câu trả lời mẫu: γ=0 so với γ ∈ {{{', '.join(a.gammas)}}} (chỉ layer {a.layers}), seed {a.seed}\n")
    out.append("F1 tính bằng qa_f1 ×100 như xuat_ket_qua.py. Chỉ liệt kê câu có câu trả lời khác nhau.\n")
    for ds in a.ds.split():
        for p in a.p.split():
            mot_o(a, root, ds, p, out.append)
    txt = "\n".join(out)
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        open(a.out, "w", encoding="utf-8").write(txt + "\n")
        print(f"Da ghi {a.out}")
    else:
        print(txt)


if __name__ == "__main__":
    main()
