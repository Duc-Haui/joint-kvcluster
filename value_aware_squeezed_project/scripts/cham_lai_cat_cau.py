"""cham_lai_cat_cau.py — cham lai F1 sau khi CAT cau tra loi (phan tich phu, CPU).

Muc dich: tach "gamma lay dung noi dung" ra khoi "gamma lam cau tra loi dai/lap".
Bang chinh van giu dung chuan LongBench (cach 'goc'); cac cach cat chi de phan tich.

Cach cat:
  goc      : khong cat (phai khop bao_cao_test_g*.txt -> kiem tra script dung)
  dong_dau : chi giu dong dau tien khong rong
  bo_bia   : cat tai cho mo hinh tu bia tiep "Question:", "Answer:", "Q:", "\\n\\n"

So sanh ghep cap: cung tap, cung muc nen, cung seed, cung cau (theo thu tu dong).
CI 95%: bootstrap theo CAU (moi cau = trung binh qua cac seed).

Chay (tren server, thu muc chua script nay):
  python3 cham_lai_cat_cau.py                    # test, gamma 2 4 8
  python3 cham_lai_cat_cau.py --tap val
"""
import argparse
import glob
import json
import os
import random
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xuat_ket_qua import qa_f1  # dung DUNG ham cham cua du an

TAP = {"test": ["qasper", "narrativeqa", "multifieldqa_en_test"],
       "val": ["qasper_val", "narrativeqa_val", "multifieldqa_en_val"]}
MOC_UNG_VIEN = ["pred_E1_b0_g0_s{s}_bgt_gl0-1", "pred_E1_b0_g0_s{s}_bgt", "pred_s{s}_bgt"]
MAU_GAMMA = "pred_E1_b0_g{g}_s{s}_bgt_gl0-1"
BIA = re.compile(r"\n\s*\n|(?:^|\n|\s)(?:Question|Answer|Q|A)\s*:", re.I)


def cat(pred, cach):
    if cach == "goc":
        return pred
    s = pred.lstrip()
    if cach == "dong_dau":
        return s.split("\n")[0]
    m = BIA.search(s, 1)                       # bo qua "Answer:" ngay dau cau
    return s[: m.start()] if m else s


def doc(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def tim_moc(root, s, a):
    for mau in ([a.mau_moc] if a.mau_moc else MOC_UNG_VIEN):
        d = os.path.join(root, mau.format(s=s))
        if os.path.isdir(d):
            return d
    return None


def boot(per_cau, n=5000, rng=None):
    """per_cau: list hieu theo cau -> (TB, lo, hi)."""
    m = sum(per_cau) / len(per_cau)
    bs = sorted(sum(rng.choice(per_cau) for _ in per_cau) / len(per_cau) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROOT", "../../SqueezedAttention-main/LongBench"))
    ap.add_argument("--tap", default="test", choices=["test", "val"])
    ap.add_argument("--gamma", default="2 4 8")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--muc_nen", default="0.7 0.8 0.9")
    ap.add_argument("--model", default="LLaMA-2-7B-32K_PC5")
    ap.add_argument("--mau_moc", default="", help="vd pred_s{s}_bgt; rong = tu do")
    ap.add_argument("--out", default="ket_qua_gamma/cham_lai_cat_cau_{tap}.txt")
    a = ap.parse_args()
    rng = random.Random(0)
    seeds, gammas, mucs = a.seeds.split(), a.gamma.split(), a.muc_nen.split()
    out = []
    p = lambda *x: (print(*x), out.append(" ".join(str(y) for y in x)))

    moc_dir = {s: tim_moc(a.root, s, a) for s in seeds}
    p(f"[root] {a.root}\n[tap] {a.tap}  [seeds] {seeds}  [muc nen] {mucs}")
    for s, d in moc_dir.items():
        p(f"[moc gamma=0, seed {s}] {d}")
    if None in moc_dir.values():
        sys.exit("!! khong tim thay thu muc moc; dat --mau_moc")

    for cach in ["goc", "dong_dau", "bo_bia"]:
        p(f"\n===== cach cat: {cach} =====")
        p(f"{'o':28s}" + "".join(f"{'g=' + g:>24s}" for g in gammas))
        tong = {g: [] for g in gammas}                         # cac o cua moi gamma
        dai = {g: [0, 0] for g in ["0"] + gammas}              # so tu, so cau
        for ds in TAP[a.tap]:
            for muc in mucs:
                dong = f"{ds[:18]} {int(float(muc)*100)}%"
                cot = []
                for g in gammas:
                    per_cau = None
                    for s in seeds:
                        sub = f"{a.model}_PERC{muc}/{ds}.jsonl"
                        fm = os.path.join(moc_dir[s], sub)
                        fg = os.path.join(a.root, MAU_GAMMA.format(g=g, s=s), sub)
                        if not (os.path.exists(fm) and os.path.exists(fg)):
                            per_cau = None; break
                        M, G = doc(fm), doc(fg)
                        if len(M) != len(G) or any(x["answers"] != y["answers"] for x, y in zip(M, G)):
                            sys.exit(f"!! hai file khong cung thu tu cau: {fm} | {fg}")
                        h = [100 * (qa_f1(cat(y["pred"], cach), y["answers"])
                                    - qa_f1(cat(x["pred"], cach), x["answers"])) for x, y in zip(M, G)]
                        per_cau = h if per_cau is None else [u + v for u, v in zip(per_cau, h)]
                        for k, src in (("0", M), (g, G)):
                            if k == "0" and g != gammas[0]:
                                continue
                            dai[k][0] += sum(len(cat(z["pred"], cach).split()) for z in src)
                            dai[k][1] += len(src)
                    if per_cau is None:
                        cot.append(f"{'--':>24s}"); continue
                    per_cau = [v / len(seeds) for v in per_cau]
                    m, lo, hi = boot(per_cau, rng=rng)
                    tong[g].append(per_cau)
                    cot.append(f"{m:+7.2f} [{lo:+6.2f},{hi:+6.2f}]")
                p(f"{dong:28s}" + "".join(f"{c:>24s}" for c in cot))
        # TB moi o: bootstrap cau trong tung o, roi lay TB cac o
        dong = f"{'TB moi o':28s}"
        for g in gammas:
            o = tong[g]
            if not o:
                dong += f"{'--':>24s}"; continue
            m = sum(sum(x) / len(x) for x in o) / len(o)
            bs = sorted(sum(sum(rng.choice(x) for _ in x) / len(x) for x in o) / len(o) for _ in range(2000))
            dong += f"{m:+7.2f} [{bs[50]:+6.2f},{bs[1949]:+6.2f}]"
        p(dong)
        p("do dai TB (tu/cau): " + "  ".join(f"g={k}: {v[0]/max(v[1],1):.1f}" for k, v in dai.items()))

    p("\nCach doc: hieu F1 x100 so voi gamma=0 (SQ), duong = gamma tot hon; [CI 95% bootstrap theo cau].")
    p("'goc' phai gan bang bao_cao_test_g*.txt. Neu gamma chi thang o 'dong_dau'/'bo_bia' ->")
    p("gamma lay dung noi dung hon nhung bi F1 phat vi cau tra loi dai.")
    f = a.out.format(tap=a.tap)
    os.makedirs(os.path.dirname(f) or ".", exist_ok=True)
    open(f, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print(f"\n-> {f}")


if __name__ == "__main__":
    main()
