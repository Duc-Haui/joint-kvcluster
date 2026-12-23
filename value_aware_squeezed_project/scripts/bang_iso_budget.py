#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bang_iso_budget.py - Table II cho phan bien WCCCT (R2): ClusterKV vs Joint KVCluster
o CUNG muc thua (luat budget), co paired bootstrap 95% CI.

  moc     : pred_E1_b0_g0_s<seed>_bgt      (= ClusterKV, cluster tren Key)
  cau hinh: pred_E1_b<beta>_g0_s<seed>_bgt (Joint KVCluster + luat budget)

Hieu theo cap: cung seed, cung cau hoi -> trung binh qua seed -> bootstrap theo cau.
Gop (pooled): moi cau hoi lay trung binh hieu qua 3 muc nen, bootstrap tren tat ca cau
(giong cach tinh +0.56 [+0.05,+1.08] cua Table I).

Truoc khi chay: python3 tach_mfqa.py  (tach multifieldqa_en -> _val / _test).

CACH DUNG (thu muc scripts/):
  python3 bang_iso_budget.py                 # test, beta 0.3
  python3 bang_iso_budget.py --tap val       # validation
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import thong_ke as K  # noqa: E402
import xuat_ket_qua as X  # noqa: E402

TAP = {"test": ["qasper", "narrativeqa", "multifieldqa_en_test"],
       "val": ["qasper_val", "narrativeqa_val", "multifieldqa_en_val"]}
TEN = {"qasper": "Qasper", "narrativeqa": "NarrativeQA", "multifieldqa_en": "MultiFieldQA-en"}


def tim(a, beta, seed, p, ds):
    import glob
    for d in glob.glob(os.path.join(a.root, f"pred_E1_b{beta}_g0_s{seed}_bgt", f"{a.model}_PC{a.pc}_PERC*")):
        if X._pct(d) == p:
            f = os.path.join(d, f"{ds}.jsonl")
            if os.path.exists(f):
                return f
    return None


def o(a, ds, p):
    """-> (f1 moc theo seed, f1 cau hinh theo seed, hieu theo cau TB seed) hoac loi."""
    fm, fc, tong = [], [], None
    for s in a.seeds:
        pb, pc_ = tim(a, "0", s, p, ds), tim(a, a.beta, s, p, ds)
        if not pb or not pc_:
            return None, f"thieu {'moc' if not pb else 'beta=' + a.beta} seed {s} ({ds} {p}%)"
        b, c = K.diem_tung_cau(pb, ds, a.root), K.diem_tung_cau(pc_, ds, a.root)
        if len(b) != len(c) or not b:
            return None, f"so cau lech seed {s} ({ds} {p}%): {len(b)} vs {len(c)}"
        fm.append(sum(b) / len(b))
        fc.append(sum(c) / len(c))
        d = [y - x for x, y in zip(b, c)]
        tong = d if tong is None else [u + v for u, v in zip(tong, d)]
    return (fm, fc, [x / len(a.seeds) for x in tong]), None


def ms(xs):
    m = sum(xs) / len(xs)
    sd = (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0
    return m, sd


def boot_pool(vals, B, seed=0):
    rng = random.Random(seed)
    n = len(vals)
    m = sum(vals) / n
    bs = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return m, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("ROOT", K.ROOT_MAC_DINH))
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", type=int, default=5)
    ap.add_argument("--beta", default="0.3")
    ap.add_argument("--tap", choices=["test", "val"], default="test")
    ap.add_argument("--muc_nen", default="70 80 90")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--B", type=int, default=10000)
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)
    a.muc_nen = [int(x) for x in a.muc_nen.split()]
    a.seeds = a.seeds.split()
    print(f"[root] {a.root}\n[tap] {a.tap}  [beta] {a.beta}  [seeds] {a.seeds}  [muc nen] {a.muc_nen}")

    kq, loi = {}, []
    for ds in TAP[a.tap]:
        for p in a.muc_nen:
            r, e = o(a, ds, p)
            if r is None:
                loi.append(e)
            else:
                kq[(ds, p)] = r
    for e in loi:
        print("  THIEU:", e)
    if not kq:
        sys.exit("!! Chua co o nao du du lieu.")

    print(f"\n{'o':<28}{'ClusterKV':>16}{'JKV budget':>16}{'hieu':>8}{'95% CI':>20}{'p':>7}")
    dong, ps = [], []
    for (ds, p), (fm, fc, d) in kq.items():
        m, se, lo, hi, pv = K.bootstrap([d], B=a.B)
        ps.append(pv)
        dong.append((ds, p, ms(fm), ms(fc), m, lo, hi))
        print(f"{ds + ' ' + str(p) + '%':<28}{'%.2f±%.2f' % ms(fm):>16}{'%.2f±%.2f' % ms(fc):>16}"
              f"{m:>+8.2f}   [{lo:+6.2f}, {hi:+6.2f}]{pv:>7.3f}")
    print("p Holm:", " ".join(f"{x:.3f}" for x in K.holm(ps)))

    # gop: moi cau = TB hieu qua cac muc nen (chi cac (ds) du ca 3 muc)
    gop = []
    for ds in TAP[a.tap]:
        ds_o = [kq.get((ds, p)) for p in a.muc_nen]
        if all(ds_o):
            gop += [sum(v) / len(v) for v in zip(*(x[2] for x in ds_o))]
    if gop:
        gm, glo, ghi = boot_pool(gop, a.B)
        print(f"\nGOP {len(gop)} cau, TB qua {len(a.muc_nen)} muc nen: {gm:+.2f}  95% CI [{glo:+.2f}, {ghi:+.2f}]")
        thang = sum(1 for x in dong if x[4] > 0)
        print(f"So o Joint KVCluster > ClusterKV: {thang}/{len(dong)}")

    print("\n% ---- dong LaTeX cho Table II (dan vao tabular) ----")
    truoc = None
    for ds, p, (m0, s0), (m1, s1), d, lo, hi in dong:
        goc = ds.replace("_test", "").replace("_val", "")
        if truoc and truoc != goc:
            print("\\midrule")
        truoc = goc
        print(f"{TEN.get(goc, goc)} & {p}\\% & ${m0:.2f}{{\\pm}}{s0:.2f}$ & ${m1:.2f}{{\\pm}}{s1:.2f}$ "
              f"& ${d:+.2f}$ $[{lo:+.2f},{hi:+.2f}]$ \\\\")
    if gop:
        print("\\midrule")
        print(f"\\multicolumn{{4}}{{@{{}}l}}{{Pooled ({len(gop)} questions)}} & ${gm:+.2f}$ $[{glo:+.2f},{ghi:+.2f}]$ \\\\")


if __name__ == "__main__":
    main()
