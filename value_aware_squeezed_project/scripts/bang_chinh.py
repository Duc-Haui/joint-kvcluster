#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bang_chinh.py - Table I, Table III va muc tang gop cua bai bao, tinh lai tu file pred.

  All-KV           : pred_baseline/LLaMA-2-7B-32K_baseline
  ClusterKV        : pred_s<seed>_bgt
  Squeezed Attn    : pred_s<seed>_thr
  Joint KVCluster  : pred_E1_b<beta>_g0_s<seed>_thr      (gamma = 0)

Table III: voi moi beta, hieu F1 so voi Squeezed Attention (cung seed) tren VALIDATION,
trung binh qua 3 muc nen cho tung tap; All = TB 9 o; wins = so o > 0.
Gop (pooled): moi cau lay TB hieu qua seed va qua 3 muc nen, bootstrap tren tat ca cau.

Truoc khi chay: python3 tach_mfqa.py  (tach multifieldqa_en -> _val / _test).

CACH DUNG (thu muc scripts/):
  python3 bang_chinh.py                       # beta chon = 0.3, luoi beta = 0.05 0.3 1.2
  python3 bang_chinh.py --betas "0.05 0.3 1.2" --beta 0.3
"""
import argparse
import glob
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thong_ke as T  # noqa: E402

TEST = ["qasper", "narrativeqa", "multifieldqa_en_test"]
VAL = ["qasper_val", "narrativeqa_val", "multifieldqa_en_val"]


def tim(a, thu_muc, p, ds):
    if p is None:
        f = os.path.join(a.root, thu_muc, f"{a.model}_baseline", f"{ds}.jsonl")
        return f if os.path.exists(f) else None
    f = os.path.join(a.root, thu_muc, f"{a.model}_PC{a.pc}_PERC{p / 100:g}", f"{ds}.jsonl")
    return f if os.path.exists(f) else None


def diem(a, thu_muc, p, ds):
    f = tim(a, thu_muc, p, ds)
    if not f:
        raise FileNotFoundError(f"thieu {thu_muc} p={p} {ds}")
    return T.diem_tung_cau(f, ds, a.root)


def ms(xs):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
    return m, sd


def hieu_theo_cau(a, beta, p, ds):
    """Hieu (JKV - SQ) cua tung cau, trung binh qua seed."""
    tong = None
    for s in a.seeds:
        sq = diem(a, f"pred_s{s}_thr", p, ds)
        jk = diem(a, f"pred_E1_b{beta}_g0_s{s}_thr", p, ds)
        d = [y - x for x, y in zip(sq, jk)]
        tong = d if tong is None else [u + v for u, v in zip(tong, d)]
    return [x / len(a.seeds) for x in tong]


def gop(a, beta, tap):
    vals = []
    for ds in tap:
        theo_p = [hieu_theo_cau(a, beta, p, ds) for p in a.muc_nen]
        vals += [sum(v) / len(v) for v in zip(*theo_p)]
    return T.boot_gop(vals, B=a.B), len(vals)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("ROOT", T.ROOT_MAC_DINH))
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", type=int, default=5)
    ap.add_argument("--beta", default="0.3", help="beta bao cao trong Table I")
    ap.add_argument("--betas", default="0.05 0.3 1.2", help="luoi beta cua Table III")
    ap.add_argument("--muc_nen", default="70 80 90")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--B", type=int, default=10000)
    ap.add_argument("--chi_test", action="store_true", help="chi in Table I (vd muc nen 95 97)")
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)
    a.muc_nen = [int(x) for x in a.muc_nen.split()]
    a.seeds = a.seeds.split()
    print(f"[root] {a.root}\n[seeds] {a.seeds}  [muc nen] {a.muc_nen}  [beta] {a.beta}  [luoi] {a.betas}")

    # ---------------- Table I (test) ----------------
    print("\n===== Table I: QA F1 tren TEST (TB +- std qua seed) =====")
    print("All-KV: " + "  ".join(f"{ds}={sum(x) / len(x):.2f}"
                                  for ds in TEST for x in [diem(a, "pred_baseline", None, ds)]))
    hang = [("ClusterKV", "pred_s{s}_bgt"), ("Squeezed Attn", "pred_s{s}_thr"),
            ("Joint KVCluster", f"pred_E1_b{a.beta}_g0_s{{s}}_thr")]
    for p in a.muc_nen:
        for ten, mau in hang:
            o = []
            for ds in TEST:
                v = [sum(x) / len(x) for s in a.seeds for x in [diem(a, mau.format(s=s), p, ds)]]
                o.append("%.2f+-%.2f" % ms(v))
            print(f"  {ten:<16} {p}%  " + "  ".join(o))
    print("\n----- Joint KVCluster - Squeezed Attention (test) -----")
    d_o = []
    for ds in TEST:
        for p in a.muc_nen:
            d = hieu_theo_cau(a, a.beta, p, ds)
            m = sum(d) / len(d)
            d_o.append(m)
            print(f"  {ds:<22} {p}%  {m:+.2f}")
    print(f"  thang {sum(x > 0 for x in d_o)}/{len(d_o)}, TB {sum(d_o) / len(d_o):+.2f}, "
          f"tu {min(d_o):+.2f} den {max(d_o):+.2f}")
    (m, lo, hi), n = gop(a, a.beta, TEST)
    print(f"  GOP {n} cau test: {m:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")

    if a.chi_test:
        return

    # ---------------- Table III (validation) ----------------
    print("\n===== Table III: chon beta tren VALIDATION (hieu so voi Squeezed Attention) =====")
    print(f"  {'beta':<6}{'Qasper':>9}{'MF':>9}{'NQA':>9}{'All':>9}{'wins':>7}")
    for b in a.betas.split():
        try:
            o = {(ds, p): (lambda d: sum(d) / len(d))(hieu_theo_cau(a, b, p, ds)) for ds in VAL for p in a.muc_nen}
        except FileNotFoundError as e:
            print(f"  {b:<6} THIEU: {e}")
            continue
        per = {ds: sum(o[(ds, p)] for p in a.muc_nen) / len(a.muc_nen) for ds in VAL}
        tat_ca = sum(o.values()) / len(o)
        print(f"  {b:<6}{per['qasper_val']:>+9.2f}{per['multifieldqa_en_val']:>+9.2f}"
              f"{per['narrativeqa_val']:>+9.2f}{tat_ca:>+9.2f}{sum(v > 0 for v in o.values()):>5}/9")
    (m, lo, hi), n = gop(a, a.beta, VAL)
    print(f"  GOP {n} cau validation, beta={a.beta}: {m:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")


if __name__ == "__main__":
    main()
