#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xu_huong_gamma.py - Tra loi: "gamma tang len co THAT SU tot hon khong?"

Cho moi khoi (val, test):
  1. Do doc xu huong: hoi quy dF1 (so voi gamma=0) theo log2(gamma), bootstrap 95% CI.
     CI > 0  -> gamma cang lon cang tot (trong khoang da do).
  2. So tung cap gamma ke nhau (vd 8 vs 4): hieu F1 theo cap cung cau, cung seed, 95% CI.
     Cho biet tang gamma tu a len b con loi them hay khong (diem bao hoa).
Bootstrap phan tang theo o (tap x muc nen); MOT bo chi so lay lai dung chung cho moi gamma
-> so sanh giua cac gamma la theo cap.

Dat CUNG thu muc voi kiem_tra_gamma_layer.py.
  python3 xu_huong_gamma.py --gammas "2 4 8 16 32" --gammas_test "2 4 8"
"""
import argparse
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kiem_tra_gamma_layer as K  # noqa: E402


def lay(a, gammas, khoi):
    """-> {gamma: [list hieu theo cau cho tung o]}, chi giu o co du MOI gamma."""
    o = []
    for ds in khoi:
        for p in a.muc_nen:
            row = {}
            for g in gammas:
                d, e = K.hieu_theo_cau(a, g, a.layers, ds, p)
                if d is None:
                    row = None
                    break
                row[g] = d
            if row:
                o.append(row)
    return o


def doc_xu_huong(o, gammas, B, seed=0):
    xs = [math.log2(float(g)) for g in gammas]
    xm = sum(xs) / len(xs)
    sxx = sum((x - xm) ** 2 for x in xs)

    def slope(means):
        ym = sum(means) / len(means)
        return sum((x - xm) * (y - ym) for x, y in zip(xs, means)) / sxx

    def means(idx_list):
        return [sum(sum(cell[g][i] for i in idx) / len(idx) for cell, idx in zip(o, idx_list)) / len(o)
                for g in gammas]

    goc_idx = [list(range(len(cell[gammas[0]]))) for cell in o]
    m0 = means(goc_idx)
    s0 = slope(m0)
    rng = random.Random(seed)
    bs, pairs = [], {(gammas[k], gammas[k + 1]): [] for k in range(len(gammas) - 1)}
    for _ in range(B):
        idx = [[rng.randrange(len(c[gammas[0]])) for _ in range(len(c[gammas[0]]))] for c in o]
        m = means(idx)
        bs.append(slope(m))
        for k in range(len(gammas) - 1):
            pairs[(gammas[k], gammas[k + 1])].append(m[k + 1] - m[k])
    bs.sort()
    ci = (bs[int(0.025 * B)], bs[int(0.975 * B) - 1])
    p = 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / B
    kq_cap = {}
    for (ga, gb), v in pairs.items():
        v.sort()
        kq_cap[(ga, gb)] = (m0[gammas.index(gb)] - m0[gammas.index(ga)], v[int(0.025 * B)], v[int(0.975 * B) - 1],
                            min(1.0, 2 * min(sum(x <= 0 for x in v), sum(x >= 0 for x in v)) / B))
    return m0, s0, ci, min(p, 1.0), kq_cap


def in_khoi(a, ten, khoi, gammas):
    print(f"\n===== {ten}: gamma = {' '.join(gammas)} (chi layer {a.layers}) =====")
    o = lay(a, gammas, khoi)
    if not o:
        print("  (chua du du lieu cho moi gamma)")
        return
    if len(gammas) < 2:
        cells = [c[gammas[0]] for c in o]
        m, se, lo, hi, pv = K.bootstrap(cells, B=a.B)
        print(f"  chi 1 gamma -> khong tinh xu huong. dF1 TB g={gammas[0]}: {m:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]")
        return
    m0, s, ci, p, cap = doc_xu_huong(o, gammas, a.B)
    print(f"  so o du du lieu: {len(o)}")
    print("  dF1 TB so voi g=0: " + "  ".join(f"g={g}: {m:+.2f}" for g, m in zip(gammas, m0)))
    print(f"  DO DOC theo log2(gamma): {s:+.3f} diem F1 moi lan nhan doi gamma, 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}], p={p:.3f}")
    if ci[0] > 0:
        print("   -> gamma tang thi F1 tang (co y nghia trong khoang da do)")
    elif ci[1] < 0:
        print("   -> gamma tang thi F1 GIAM")
    else:
        print("   -> CHUA thay xu huong ro (CI chua 0)")
    print("  Tang gamma tung buoc (theo cap):")
    for (ga, gb), (d, lo, hi, pp) in cap.items():
        nhan = "con loi them" if lo > 0 else ("kem di" if hi < 0 else "khong khac ro")
        print(f"    g={ga} -> g={gb}: {d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p={pp:.3f}  ({nhan})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROOT", K._ROOT))
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", type=int, default=5)
    ap.add_argument("--gammas", default="2 4 8")
    ap.add_argument("--gammas_test", default="")
    ap.add_argument("--layers", default="0-1")
    ap.add_argument("--muc_nen", default="70 80 90")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--B", type=int, default=5000)
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)
    a.muc_nen = [int(x) for x in a.muc_nen.split()]
    a.seeds = a.seeds.split()
    srt = lambda s: sorted(s.split(), key=float)
    in_khoi(a, "VAL", K.VAL, srt(a.gammas))
    if a.gammas_test.strip():
        in_khoi(a, "TEST", K.TEST, srt(a.gammas_test))


if __name__ == "__main__":
    main()
