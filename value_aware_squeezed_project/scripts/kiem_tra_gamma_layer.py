#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
kiem_tra_gamma_layer.py - Chon gamma cho boost theo layer (beta = 0) va bao cao tren test.

Khac kiem_tra_cau_hinh_chung.py o 3 diem:
  1. Doc duoc thu muc co duoi _gl<layers> (vd pred_E1_b0_g4_s0_bgt_gl0-1).
  2. Moc la CUNG duong ong, gamma = 0 (pred_E1_b0_g0_s<seed>_bgt) -> so sanh THEO CAP
     (cung seed = cung phan cum, cung cau hoi), khong so voi mean cua thu muc khac.
  3. Chon gamma tren VAL bang quy tac 1-SE: trong cac gamma co hieu TB nam trong 1 SE
     cua gamma tot nhat, chon gamma NHO nhat. Test chi bao cao gamma da chon,
     kem paired bootstrap 95% CI va p-value hieu chinh Holm.

Diem: qa_f1 x 100 (dung lai ham cua xuat_ket_qua.py - dat file nay CUNG thu muc).

CACH DUNG (thu muc scripts/):
  python3 kiem_tra_gamma_layer.py                         # chon gamma tren val
  python3 kiem_tra_gamma_layer.py --bao_cao_test 4        # bao cao test cho gamma = 4
Tuy chon: --gammas "2 4 8" --layers 0-1 --muc_nen "70 80 90" --seeds "0 1 2"
"""
import argparse
import glob
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xuat_ket_qua as X  # noqa: E402

_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../SqueezedAttention-main/LongBench")
VAL = ["qasper_val", "narrativeqa_val", "multifieldqa_en_val"]
# Mau ten thu muc (doi qua bien moi truong, cac script khac dung chung):
#   MAU_MOC : thu muc moc gamma = 0      vd pred_s{seed}_thr  (SQ goc, luat threshold)
#   MAU_CH  : thu muc cau hinh gamma > 0 vd pred_E1_b0_g{gamma}_s{seed}-bn_thr_gl{layers}
# Mac dinh: luat budget nhu truoc.
MAU_MOC = os.environ.get("MAU_MOC", "pred_E1_b0_g0_s{seed}_bgt")
MAU_CH = os.environ.get("MAU_CH", "pred_E1_b0_g{gamma}_s{seed}_bgt_gl{layers}")


def ten_thu_muc(gamma, seed, layers):
    if str(gamma) == "0":
        return MAU_MOC.format(seed=seed, gamma=gamma, layers=layers)
    if not layers:
        return MAU_CH.replace("_gl{layers}", "").format(seed=seed, gamma=gamma, layers=layers)
    return MAU_CH.format(seed=seed, gamma=gamma, layers=layers)
TEST = ["qasper", "narrativeqa", "multifieldqa_en_test"]


def diem_tung_cau(path, ds, root):
    """-> list diem (x100) theo thu tu cau trong file."""
    goc = ds
    for d in ("_val", "_test"):
        if goc.endswith(d):
            goc = goc[: -len(d)]
    fn = None if goc in X.QA else X._metric_longbench(root, goc)
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            pred = r["pred"]
            if goc in X.CAT_DONG_DAU:
                pred = pred.lstrip("\n").split("\n")[0]
            if goc in X.QA:
                out.append(100.0 * X.qa_f1(pred, r["answers"]))
            else:
                out.append(100.0 * max(fn(pred, gt, all_classes=r.get("all_classes")) for gt in r["answers"]))
    return out


def tim_file(root, model, pc, gamma, seed, layers, p, ds):
    ten = ten_thu_muc(gamma, seed, layers)
    for d in glob.glob(os.path.join(root, ten, f"{model}_PC{pc}_PERC*")):
        if X._pct(d) == p:
            f = os.path.join(d, f"{ds}.jsonl")
            if os.path.exists(f):
                return f
    return None


def hieu_theo_cau(a, gamma, layers, ds, p):
    """Hieu (cau hinh - moc gamma 0) cua tung cau, trung binh qua seed. None neu thieu."""
    tong = None
    for s in a.seeds:
        fb = tim_file(a.root, a.model, a.pc, "0", s, "", p, ds)
        fc = tim_file(a.root, a.model, a.pc, gamma, s, layers, p, ds)
        if not fb or not fc:
            return None, f"thieu seed {s}: {'moc' if not fb else 'cau hinh'} ({ds} {p}%)"
        b, c = diem_tung_cau(fb, ds, a.root), diem_tung_cau(fc, ds, a.root)
        if len(b) != len(c) or not b:
            return None, f"so cau khac nhau seed {s} ({ds} {p}%): {len(b)} vs {len(c)}"
        d = [ci - bi for bi, ci in zip(b, c)]
        tong = d if tong is None else [x + y for x, y in zip(tong, d)]
    return [x / len(a.seeds) for x in tong], None


def bootstrap(cells, B=10000, seed=0):
    """cells: list cac list hieu theo cau. Bootstrap phan tang (lay lai cau trong tung o),
    thong ke = trung binh cac o (moi o trong so bang nhau). -> mean, se, lo, hi, p hai phia."""
    rng = random.Random(seed)
    m = sum(sum(c) / len(c) for c in cells) / len(cells)
    bs = []
    for _ in range(B):
        t = 0.0
        for c in cells:
            n = len(c)
            t += sum(c[rng.randrange(n)] for _ in range(n)) / n
        bs.append(t / len(cells))
    bs.sort()
    se = (sum((x - m) ** 2 for x in bs) / (B - 1)) ** 0.5
    lo, hi = bs[int(0.025 * B)], bs[int(0.975 * B) - 1]
    p = 2 * min(sum(x <= 0 for x in bs), sum(x >= 0 for x in bs)) / B
    return m, se, lo, hi, min(p, 1.0)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def f1_tb(a, gamma, layers, ds, p):
    """F1 tuyet doi (x100) trung binh qua cau va qua seed. None neu thieu."""
    vals = []
    for sd in a.seeds:
        f = tim_file(a.root, a.model, a.pc, gamma, sd, layers, p, ds)
        if not f:
            return None
        d = diem_tung_cau(f, ds, a.root)
        if not d:
            return None
        vals.append(sum(d) / len(d))
    return sum(vals) / len(vals)


def bang_f1(a, gammas, khoi, tieu_de):
    """Bang F1 TUYET DOI: moi dong = (tap, muc nen), moi cot = cau hinh; * = cao nhat dong."""
    cot = [("0", "")] + [(g, a.layers) for g in gammas]
    ten = ["g=0 (moc)"] + [f"g={g}" for g in gammas]
    print(f"\n----- F1 tuyet doi ({tieu_de}), TB {len(a.seeds)} seed -----")
    print(f"{'tap':<22}{'nen':>5}" + "".join(f"{t:>13}" for t in ten))
    tong = [[] for _ in cot]
    for ds in khoi:
        for p in a.muc_nen:
            v = [f1_tb(a, g, L, ds, p) for g, L in cot]
            ok = [x for x in v if x is not None]
            best = max(ok) if ok else None
            o = []
            for j, x in enumerate(v):
                if x is None:
                    o.append(f"{'--':>13}")
                else:
                    tong[j].append(x)
                    o.append(f"{x:>12.2f}{'*' if best is not None and abs(x - best) < 1e-9 else ' '}")
            print(f"{ds.replace('multifieldqa_en', 'mfqa'):<22}{p:>4}%" + "".join(o))
    n = min(len(t) for t in tong)
    if n:
        print(f"{'TB moi o':<27}" + "".join(f"{sum(t[:n]) / n:>12.2f} " for t in tong))
    print("(* = cao nhat dong; TB moi o chi tinh khi cot nao cung du)")


# ---------------- so voi Full KV ----------------
def _tim_full(root_full, ds):
    """Tim <ds>.jsonl dau tien trong thu muc Full KV (de quy)."""
    for dp, _, fs in os.walk(root_full):
        if f"{ds}.jsonl" in fs:
            return os.path.join(dp, f"{ds}.jsonl")
    return None


def _doc_pred(f):
    with open(f, encoding="utf-8") as fh:
        return [json.loads(l) for l in fh if l.strip()]


def _goc(ds):
    for d in ("_val", "_test"):
        if ds.endswith(d):
            return ds[: -len(d)]
    return ds


def _pred_sach(pred, goc):
    return pred.lstrip("\n").split("\n")[0] if goc in X.CAT_DONG_DAU else pred


def bang_fullkv(a, gammas, khoi, tieu_de):
    """(1) F1 voi dap an + ty le thu hep khoang cach toi Full KV;
       (2) DO GAN Full KV: F1 giua cau tra loi cua phuong phap va cau tra loi cua Full KV."""
    print(f"\n----- So voi Full KV ({tieu_de}) -----")
    print("  F1 dap an: Full / SQ(g=0) / g -> thu hep = (g - SQ) / (Full - SQ)")
    print("  Do gan Full KV = F1(cau tra loi, cau tra loi Full KV) x100, TB seed; hieu theo cap + 95% CI")
    print(f"  {'tap':<22}{'nen':>5}{'F1 Full':>9}{'F1 SQ':>8}" + "".join(f"{'F1 g=' + g:>9}{'thu hep':>9}" for g in gammas)
          + f"{'gan SQ':>9}" + "".join(f"{'gan g=' + g:>9}{'hieu [95% CI]':>22}" for g in gammas))
    o_gan = {g: [] for g in gammas}
    for ds in khoi:
        ff = _tim_full(a.full_kv, ds)
        if not ff:
            print(f"  {ds:<22}  (khong thay {ds}.jsonl trong {a.full_kv})")
            continue
        goc = _goc(ds)
        F = _doc_pred(ff)
        f1_full = sum(100 * X.qa_f1(_pred_sach(r["pred"], goc), r["answers"]) for r in F) / len(F)
        ref = [_pred_sach(r["pred"], goc) for r in F]
        for p in a.muc_nen:
            def gan_cau(g):
                tong = None
                for sd in a.seeds:
                    f = tim_file(a.root, a.model, a.pc, g, sd, a.layers if g != "0" else "", p, ds)
                    if not f:
                        return None
                    R = _doc_pred(f)
                    if len(R) != len(ref):
                        return None
                    v = [100 * X.qa_f1(_pred_sach(r["pred"], goc), [rf]) if rf.strip() else 0.0
                         for r, rf in zip(R, ref)]
                    tong = v if tong is None else [x + y for x, y in zip(tong, v)]
                return [x / len(a.seeds) for x in tong]
            g0 = gan_cau("0")
            f1_sq = f1_tb(a, "0", "", ds, p)
            if g0 is None or f1_sq is None:
                print(f"  {ds:<22}{p:>4}%  (thieu file)")
                continue
            dong = f"  {ds.replace('multifieldqa_en', 'mfqa'):<22}{p:>4}%{f1_full:>9.2f}{f1_sq:>8.2f}"
            gan_txt = f"{sum(g0) / len(g0):>9.2f}"
            for g in gammas:
                fg = f1_tb(a, g, a.layers, ds, p)
                gg = gan_cau(g)
                if fg is None or gg is None:
                    dong += f"{'--':>9}{'--':>9}"
                    gan_txt += f"{'--':>9}{'--':>22}"
                    continue
                khoang = f1_full - f1_sq
                th = 100 * (fg - f1_sq) / khoang if abs(khoang) > 1e-9 else float("nan")
                dong += f"{fg:>9.2f}{th:>8.0f}%"
                d = [y - x for x, y in zip(g0, gg)]
                o_gan[g].append(d)
                m, se, lo, hi, pv = bootstrap([d], B=a.B)
                gan_txt += f"{sum(gg) / len(gg):>9.2f}{f'{m:+.2f} [{lo:+.2f},{hi:+.2f}]':>22}"
            print(dong + gan_txt)
    for g in gammas:
        if o_gan[g]:
            m, se, lo, hi, pv = bootstrap(o_gan[g], B=a.B)
            print(f"  >>> Do gan Full KV, g={g} so voi SQ, TB moi o: {m:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p={pv:.3f}"
                  f"  ({'GAN Full KV hon' if lo > 0 else 'XA Full KV hon' if hi < 0 else 'chua khac ro'})")


def bang(a, gammas, khoi, B):
    """Bang hieu F1 (cau hinh - g=0, theo cap cung seed): dong = (tap, muc nen), cot = gamma."""
    o = {}
    loi = {}
    for g in gammas:
        for ds in khoi:
            for p in a.muc_nen:
                d, e = hieu_theo_cau(a, g, a.layers, ds, p)
                if d is None:
                    loi.setdefault(g, []).append(e)
                else:
                    o[(g, ds, p)] = d
    print(f"{'tap':<22}{'nen':>5}" + "".join(f"{'g=' + g:>10}" for g in gammas))
    for ds in khoi:
        for p in a.muc_nen:
            cells = [o.get((g, ds, p)) for g in gammas]
            print(f"{ds.replace('multifieldqa_en', 'mfqa'):<22}{p:>4}%"
                  + "".join(f"{sum(c) / len(c):>+10.2f}" if c else f"{'--':>10}" for c in cells))
    kq = {}
    for g in gammas:
        if g in loi:
            continue
        cells = [o[(g, ds, p)] for ds in khoi for p in a.muc_nen]
        kq[g] = (*bootstrap(cells, B=B), cells)
    print(f"{'TB moi o':<27}" + "".join(f"{kq[g][0]:>+10.2f}" if g in kq else f"{'--':>10}" for g in gammas))
    print(f"{'SE':<27}" + "".join(f"{kq[g][1]:>10.2f}" if g in kq else f"{'--':>10}" for g in gammas))
    print(f"{'95% CI':<27}" + "".join(f"{f'[{kq[g][2]:+.1f},{kq[g][3]:+.1f}]':>14}" if g in kq else f"{'--':>10}" for g in gammas))
    for g, es in loi.items():
        print(f"  g={g} THIEU: " + "; ".join(es[:2]))
    return kq


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=os.environ.get("ROOT", _ROOT))
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", type=int, default=5)
    ap.add_argument("--gammas", default="2 4 8")
    ap.add_argument("--layers", default="0-1", help="duoi _gl (vd 0-1); '' = boost moi layer")
    ap.add_argument("--muc_nen", default="70 80 90")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--B", type=int, default=10000, help="so lan bootstrap")
    ap.add_argument("--bao_cao_test", default=None, help="gamma da chon tren val -> bao cao test")
    ap.add_argument("--full_kv", default=os.environ.get("FULL_KV", ""),
                    help="thu muc ket qua Full KV (tim <tap>.jsonl de quy); trong = bo qua")
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)
    if a.full_kv and not os.path.isabs(a.full_kv):
        a.full_kv = os.path.join(a.root, a.full_kv)
    a.muc_nen = [int(x) for x in a.muc_nen.split()]
    a.seeds = a.seeds.split()
    gammas = a.gammas.split()
    print(f"[moc] {MAU_MOC}   [cau hinh] {MAU_CH}")
    print(f"[root] {a.root}\n[layers] {a.layers or 'moi layer'}  [seeds] {a.seeds}  [muc nen] {a.muc_nen}")
    print("O = hieu F1 (x100) cua cau hinh tru moc gamma=0, cung seed, trung binh 3 seed. Duong = tot hon.")

    if a.bao_cao_test is None:
        print("\n===== VAL (dung de CHON gamma) =====")
        bang_f1(a, gammas, VAL, "val")
        if a.full_kv:
            bang_fullkv(a, gammas, VAL, "val")
        print("\n----- Hieu F1 so voi g=0 (theo cap cung seed) -----")
        kq = bang(a, gammas, VAL, a.B)
        if not kq:
            sys.exit("!! Chua du du lieu val cho gamma nao.")
        tot = max(kq, key=lambda g: kq[g][0])
        nguong = kq[tot][0] - kq[tot][1]
        ung = [g for g in kq if kq[g][0] >= nguong]
        chon = min(ung, key=float)
        print(f"\nTot nhat: g={tot} (TB {kq[tot][0]:+.2f}, SE {kq[tot][1]:.2f}). "
              f"Quy tac 1-SE: cac g >= {nguong:+.2f}: {ung}")
        print(f">>> CHON g = {chon}   (95% CI hieu TB tren val: [{kq[chon][2]:+.2f}, {kq[chon][3]:+.2f}])")
        print(f">>> Buoc tiep: python3 kiem_tra_gamma_layer.py --bao_cao_test {chon}")
    else:
        g = a.bao_cao_test
        print(f"\n===== TEST (bao cao, g = {g} da chon tren val) =====")
        bang_f1(a, [g], TEST, "test")
        if a.full_kv:
            bang_fullkv(a, [g], TEST, "test")
        print("\n----- Hieu F1 so voi g=0 (theo cap cung seed) -----")
        o_ten, o_kq = [], []
        for ds in TEST:
            for p in a.muc_nen:
                d, e = hieu_theo_cau(a, g, a.layers, ds, p)
                if d is None:
                    print(f"  THIEU: {e}")
                    continue
                o_ten.append(f"{ds} {p}%")
                o_kq.append(bootstrap([d], B=a.B))
        if not o_kq:
            sys.exit("!! Chua du du lieu test.")
        padj = holm([r[4] for r in o_kq])
        print(f"  {'o':<28}{'hieu':>8}{'95% CI':>20}{'p':>8}{'p Holm':>9}")
        for t, r, pa in zip(o_ten, o_kq, padj):
            print(f"  {t:<28}{r[0]:>+8.2f}   [{r[2]:+6.2f}, {r[3]:+6.2f}]{r[4]:>8.3f}{pa:>9.3f}")
        cells = []
        for ds in TEST:
            for p in a.muc_nen:
                d, _ = hieu_theo_cau(a, g, a.layers, ds, p)
                if d is not None:
                    cells.append(d)
        m, se, lo, hi, pv = bootstrap(cells, B=a.B)
        print(f"\n  TB moi o: {m:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p={pv:.3f}")
        print("  Cach doc: CI chua 0 -> chi ket luan 'khong lam giam' neu canh duoi CI gan 0 (vd > -1).")


if __name__ == "__main__":
    main()
