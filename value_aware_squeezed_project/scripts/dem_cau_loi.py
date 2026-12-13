#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
dem_cau_loi.py - Bien nhan xet "cau tra loi cua gamma>0 on hon gamma=0" thanh con so kiem dinh duoc.

Voi moi cau, gan nhan LOI neu cau tra loi roi vao it nhat mot loai:
  rong      : rong hoac chi dau cau
  lap       : ty le 3-gram lap lai > 0.3 (cau bi lap tu / lap cum)
  qua_dai   : dai hon 3 lan dap an dai nhat va > 40 tu
  lac_de    : F1 = 0 va khong chua tu nao cua dap an (sau chuan hoa)
So sanh THEO CAP cung cau, cung seed: moc gamma=0 vs moi gamma (chi layer 0-1).
Kiem dinh McNemar chinh xac (nhi thuc) tren cac cau chi MOT ben bi loi.

Dat CUNG thu muc voi xuat_ket_qua.py.
  python3 dem_cau_loi.py                       # 3 tap val x 3 muc nen x 3 seed, gamma 2 4 8
  python3 dem_cau_loi.py --ds "qasper narrativeqa multifieldqa_en_test" --gammas 4    # test
"""
import argparse
import json
import math
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xuat_ket_qua as X  # noqa: E402
import kiem_tra_gamma_layer as K  # noqa: E402

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../SqueezedAttention-main/LongBench")
LOAI = ("rong", "lap", "qua_dai", "lac_de")


def tu(s):
    return re.findall(r"\w+", s.lower())


def loi_cua(pred, answers, goc):
    if goc in X.CAT_DONG_DAU:
        pred = pred.lstrip("\n").split("\n")[0]
    w = tu(pred)
    nhan = set()
    if not w:
        nhan.add("rong")
        return nhan
    if len(w) >= 6:
        g3 = [tuple(w[i:i + 3]) for i in range(len(w) - 2)]
        if 1 - len(set(g3)) / len(g3) > 0.3:
            nhan.add("lap")
    dmax = max((len(tu(a)) for a in answers), default=1)
    if len(w) > 40 and len(w) > 3 * dmax:
        nhan.add("qua_dai")
    if X.qa_f1(pred, answers) == 0:
        tu_da = set().union(*[set(tu(a)) for a in answers]) if answers else set()
        if not (set(w) & tu_da):
            nhan.add("lac_de")
    return nhan


def mcnemar(b, c):
    """p hai phia, nhi thuc chinh xac. b = chi moc loi, c = chi gamma loi."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def doc(f):
    with open(f, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROOT", _ROOT))
    ap.add_argument("--ds", default="qasper_val narrativeqa_val multifieldqa_en_val")
    ap.add_argument("--p", default="0.7 0.8 0.9")
    ap.add_argument("--gammas", default="2 4 8")
    ap.add_argument("--layers", default="0-1")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--full_kv", default=os.environ.get("FULL_KV", ""),
                    help="thu muc Full KV (trong --root hoac tuyet doi): them cot ty le loi cua Full KV")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    gammas = a.gammas.split()

    tong = {g: Counter() for g in ["0"] + gammas}
    full = Counter()
    n_full = 0
    if a.full_kv and not os.path.isabs(a.full_kv):
        a.full_kv = os.path.join(root, a.full_kv)
    if a.full_kv and not os.path.isdir(a.full_kv):
        print(f"!! khong thay Full KV {a.full_kv} -> bo cot Full")
        a.full_kv = ""
    cap = {g: [0, 0] for g in gammas}            # [chi moc loi, chi gamma loi]
    capk = {g: {k: [0, 0] for k in LOAI} for g in gammas}
    n_cau = 0
    thieu = []
    for ds in a.ds.split():
        goc = ds.replace("_val", "").replace("_test", "")
        for p in a.p.split():
            for s in a.seeds.split():
                cfg = f"{a.model}_PC5_PERC{p}"
                f0 = os.path.join(root, K.ten_thu_muc("0", s, a.layers), cfg, f"{ds}.jsonl")
                fs = {g: os.path.join(root, K.ten_thu_muc(g, s, a.layers), cfg, f"{ds}.jsonl")
                      for g in gammas}
                if not os.path.exists(f0) or any(not os.path.exists(f) for f in fs.values()):
                    thieu.append(f"{ds} {p} s{s}")
                    continue
                A = doc(f0)
                L0 = [loi_cua(r["pred"], r["answers"], goc) for r in A]
                ff = K._tim_full(a.full_kv, ds) if a.full_kv else None
                if ff:
                    F = doc(ff)
                    if len(F) == len(A):
                        n_full += len(F)
                        for r in F:
                            x = loi_cua(r["pred"], r["answers"], goc)
                            full["bat_ky"] += bool(x)
                            for k in x:
                                full[k] += 1
                n_cau += len(A)
                for x in L0:
                    tong["0"]["bat_ky"] += bool(x)
                    for k in x:
                        tong["0"][k] += 1
                for g, f in fs.items():
                    B = doc(f)
                    if len(B) != len(A):
                        thieu.append(f"{ds} {p} s{s} g{g} (so cau lech)")
                        continue
                    for x0, r in zip(L0, B):
                        x = loi_cua(r["pred"], r["answers"], goc)
                        tong[g]["bat_ky"] += bool(x)
                        for k in x:
                            tong[g][k] += 1
                        if x0 and not x:
                            cap[g][0] += 1
                        elif x and not x0:
                            cap[g][1] += 1
                        for k in LOAI:
                            if k in x0 and k not in x:
                                capk[g][k][0] += 1
                            elif k in x and k not in x0:
                                capk[g][k][1] += 1
    if not n_cau:
        sys.exit("!! khong co du lieu")
    print(f"[root] {root}\n[tap] {a.ds}  [nen] {a.p}  [seed] {a.seeds}  -> {n_cau} cau (tinh ca seed)")
    if thieu:
        print(f"[thieu] {len(thieu)} o, vd: {thieu[:3]}")
    cot_full = n_full == n_cau
    print(f"\n{'ty le cau loi (%)':<20}" + "".join(f"{'g=' + g:>10}" for g in ["0"] + gammas)
          + (f"{'Full KV':>10}" if cot_full else ""))
    for k in ("bat_ky",) + LOAI:
        print(f"{k:<20}" + "".join(f"{100 * tong[g][k] / n_cau:>10.2f}" for g in ["0"] + gammas)
              + (f"{100 * full[k] / n_full:>10.2f}" if cot_full else ""))
    if a.full_kv and not cot_full:
        print(f"  (Full KV chi khop {n_full}/{n_cau} cau -> bo cot Full KV)")
    print("\nSo theo cap cung cau (McNemar): chi moc loi / chi gamma loi / p")
    for g in gammas:
        b, c = cap[g]
        print(f"  g={g:<4} {b:>6} / {c:<6}  p = {mcnemar(b, c):.4f}"
              f"   ({'gamma it loi hon' if b > c else 'gamma nhieu loi hon' if c > b else 'bang nhau'})")
    print("\nTheo tung loai loi (McNemar): chi moc / chi gamma / p")
    print(f"{'':<10}" + "".join(f"{'g=' + g:>26}" for g in gammas))
    for k in LOAI:
        print(f"{k:<10}" + "".join(f"{capk[g][k][0]:>8} /{capk[g][k][1]:>5}  p={mcnemar(*capk[g][k]):.3f}" for g in gammas))
    print("\nLuu y: quy tac gan nhan la heuristic; doc vai cau trong mau_cau.md de kiem tra nhan co dung khong.")


if __name__ == "__main__":
    main()
