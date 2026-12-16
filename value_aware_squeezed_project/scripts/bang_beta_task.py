#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bang_beta_task.py - beta rieng cho tung tap (per-task beta), KHONG can chay GPU.

1) Chon beta cho tung tap tren VALIDATION: beta co hieu (JKV - SQ) TB qua 3 muc nen lon nhat.
2) Tren TEST: moi tap dung beta da chon, so voi Squeezed Attention (cung seed).
3) Gop 500 cau (bootstrap) va so voi beta chung (--beta_chung, mac dinh 0.3).

Can cac thu muc pred_E1_b<beta>_g0_s<seed>_thr cho moi beta trong --betas (val + test).
Truoc khi chay: python3 tach_mfqa.py

  python3 bang_beta_task.py | tee ket_qua_beta_task.txt
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bang_chinh as BC  # noqa: E402
import thong_ke as T  # noqa: E402

CAP = [("qasper_val", "qasper"), ("narrativeqa_val", "narrativeqa"),
       ("multifieldqa_en_val", "multifieldqa_en_test")]


def tb_theo_p(a, beta, ds):
    """Danh sach hieu theo cau, moi cau TB qua seed va qua muc nen."""
    theo_p = [BC.hieu_theo_cau(a, beta, p, ds) for p in a.muc_nen]
    return [sum(v) / len(v) for v in zip(*theo_p)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("ROOT", T.ROOT_MAC_DINH))
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", type=int, default=5)
    ap.add_argument("--betas", default="0.05 0.3 1.2")
    ap.add_argument("--beta_chung", default="0.3")
    ap.add_argument("--muc_nen", default="70 80 90")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args()
    a.muc_nen = [int(x) for x in a.muc_nen.split()]
    a.seeds = a.seeds.split()
    betas = a.betas.split()

    print("== 1) Chon beta tren VALIDATION (hieu F1 so voi Squeezed Attention, TB qua 3 muc nen)")
    chon = {}
    for val, test in CAP:
        dong = []
        for b in betas:
            try:
                v = tb_theo_p(a, b, val)
                dong.append((sum(v) / len(v), b))
            except FileNotFoundError as e:
                print(f"   {val} beta={b}: THIEU ({e})")
        tot = max(dong)
        chon[test] = tot[1]
        print(f"   {val:22s} " + "  ".join(f"b={b}: {m:+.2f}" for m, b in dong) + f"   -> chon beta={tot[1]}")

    print("\n== 2) TEST: Joint KVCluster (beta theo tap) - Squeezed Attention")
    print(f"   {'tap':22s} {'p':>4s} {'beta':>5s}   {'SQ':>12s}   {'JKV':>12s}   {'hieu':>6s}")
    gop_task, gop_chung = [], []
    for _, ds in CAP:
        b = chon[ds]
        for p in a.muc_nen:
            sq = [BC.diem(a, f"pred_s{s}_thr", p, ds) for s in a.seeds]
            jk = [BC.diem(a, f"pred_E1_b{b}_g0_s{s}_thr", p, ds) for s in a.seeds]
            msq = BC.ms([sum(x) / len(x) for x in sq])
            mjk = BC.ms([sum(x) / len(x) for x in jk])
            print(f"   {ds:22s} {p:3d}% {b:>5s}   {msq[0]:6.2f}±{msq[1]:4.2f}   {mjk[0]:6.2f}±{mjk[1]:4.2f}   {mjk[0] - msq[0]:+6.2f}")
        gop_task += tb_theo_p(a, b, ds)
        gop_chung += tb_theo_p(a, a.beta_chung, ds)

    m, lo, hi = T.boot_gop(gop_task, B=a.B)
    m2, lo2, hi2 = T.boot_gop(gop_chung, B=a.B)
    print(f"\n== 3) GOP {len(gop_task)} cau TEST (TB qua 3 muc nen, bootstrap)")
    print(f"   beta theo tap {chon}: {m:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")
    print(f"   beta chung = {a.beta_chung}:              {m2:+.2f}  95% CI [{lo2:+.2f}, {hi2:+.2f}]")
    d = [x - y for x, y in zip(gop_task, gop_chung)]
    m3, lo3, hi3 = T.boot_gop(d, B=a.B)
    print(f"   hieu (theo tap - chung):     {m3:+.2f}  95% CI [{lo3:+.2f}, {hi3:+.2f}]")


if __name__ == "__main__":
    main()
