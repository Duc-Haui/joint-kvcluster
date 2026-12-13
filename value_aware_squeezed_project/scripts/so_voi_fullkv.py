"""so_voi_fullkv.py — dat gamma canh Full KV (CPU, dung lai file du doan da co).

Xuat 1 file markdown gom 3 phan:
  1. Bang chinh (F1 chuan LongBench, KHONG cat): Full KV | SQ (g=0) | gamma,
     khoang cach toi Full KV va ty le giu lai (% F1 cua Full KV). TB qua cac seed.
  2. Do giong Full KV: F1 giua cau tra loi cua phuong phap va cau tra loi cua Full KV,
     ca hai cat phan bia (bo_bia). So ghep cap gamma vs SQ, CI 95% bootstrap theo cau.
  3. Danh sach cau tao ra muc tang 'bo_bia' (gamma - SQ, TB qua seed): N cau duong nhat
     va N cau am nhat, kem dap an, Full KV, SQ, gamma (seed dau tien) da cat.

Chay (tren server, cung thu muc voi xuat_ket_qua.py va cham_lai_cat_cau.py):
  python3 so_voi_fullkv.py --root $ROOT --tap test
  python3 so_voi_fullkv.py --root $ROOT --tap val
"""
import argparse
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xuat_ket_qua import qa_f1                          # ham cham cua du an
from cham_lai_cat_cau import TAP, MAU_GAMMA, cat, doc, tim_moc, boot


def f1_cap(a, b):
    """F1 giua hai cau tra loi (b dong vai dap an). Ca hai rong -> 100."""
    if not a.split() and not b.split():
        return 100.0
    return 100 * qa_f1(a, [b])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROOT", "../../SqueezedAttention-main/LongBench"))
    ap.add_argument("--tap", default="test", choices=["test", "val"])
    ap.add_argument("--gamma", default="4")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--muc_nen", default="0.7 0.8 0.9")
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", default="5")
    ap.add_argument("--mau_moc", default="")
    ap.add_argument("--full", default="pred_baseline/{model}_baseline")
    ap.add_argument("--mau_gamma", default=MAU_GAMMA,
                    help="thu muc phuong phap can so, vd pred_E1_b0_g{g}_s{s}-vk_bgt_gl0-1")
    ap.add_argument("--ten", default="", help="nhan in trong bang thay cho 'γ=<g>'")
    ap.add_argument("--n_cau", type=int, default=20)
    ap.add_argument("--out", default="ket_qua_gamma/so_voi_fullkv_{tap}_g{g}{ten}.md")
    a = ap.parse_args()
    rng = random.Random(0)
    seeds, mucs, g = a.seeds.split(), a.muc_nen.split(), a.gamma
    L = []
    w = lambda s="": (print(s), L.append(s))

    moc = {s: tim_moc(a.root, s, a) for s in seeds}
    full_dir = os.path.join(a.root, a.full.format(model=a.model))
    w(f"# So với Full KV — tập {a.tap}, γ = {g}, seed {' '.join(seeds)}\n")
    w(f"- Full KV: `{full_dir}`")
    for s in seeds:
        w(f"- SQ (γ=0) seed {s}: `{moc[s]}`")
    w(f"- γ={g}: `{os.path.join(a.root, a.mau_gamma.format(g=g, s='<seed>'))}`\n")
    if None in moc.values():
        sys.exit("!! khong tim thay thu muc SQ; dat --mau_moc")

    bang, giong, cau = [], [], []
    tong_giong = []
    for ds in TAP[a.tap]:
        ff = os.path.join(full_dir, f"{ds}.jsonl")
        if not os.path.exists(ff):
            w(f"!! thieu Full KV: `{ff}` -> bo qua {ds}"); continue
        F = doc(ff)
        f_full = sum(qa_f1(x["pred"], x["answers"]) for x in F) / len(F) * 100
        for muc in mucs:
            sub = f"{a.model}_PC{a.pc}_PERC{muc}/{ds}.jsonl"
            fsq, fg, h_bb, h_gi, mau = [], [], None, None, None
            for s in seeds:
                pm = os.path.join(moc[s], sub)
                pg = os.path.join(a.root, a.mau_gamma.format(g=g, s=s), sub)
                if not (os.path.exists(pm) and os.path.exists(pg)):
                    w(f"!! thieu file seed {s}: {pm} | {pg}"); h_bb = None; break
                M, G = doc(pm), doc(pg)
                if not (len(M) == len(G) == len(F)) or any(
                        x["answers"] != y["answers"] or x["answers"] != z["answers"]
                        for x, y, z in zip(M, G, F)):
                    sys.exit(f"!! Full KV / SQ / gamma khong cung thu tu cau: {ds} {muc} seed {s}")
                fsq.append(sum(qa_f1(x["pred"], x["answers"]) for x in M) / len(M) * 100)
                fg.append(sum(qa_f1(y["pred"], y["answers"]) for y in G) / len(G) * 100)
                bb = [100 * (qa_f1(cat(y["pred"], "bo_bia"), y["answers"])
                             - qa_f1(cat(x["pred"], "bo_bia"), x["answers"])) for x, y in zip(M, G)]
                gi = [f1_cap(cat(y["pred"], "bo_bia"), cat(z["pred"], "bo_bia"))
                      - f1_cap(cat(x["pred"], "bo_bia"), cat(z["pred"], "bo_bia"))
                      for x, y, z in zip(M, G, F)]
                gs = [f1_cap(cat(x["pred"], "bo_bia"), cat(z["pred"], "bo_bia")) for x, z in zip(M, F)]
                gg = [f1_cap(cat(y["pred"], "bo_bia"), cat(z["pred"], "bo_bia")) for y, z in zip(G, F)]
                if h_bb is None:
                    h_bb, h_gi, mau, gsq, ggm = bb, gi, (M, G), gs, gg
                else:
                    h_bb = [u + v for u, v in zip(h_bb, bb)]
                    h_gi = [u + v for u, v in zip(h_gi, gi)]
                    gsq = [u + v for u, v in zip(gsq, gs)]
                    ggm = [u + v for u, v in zip(ggm, gg)]
            if h_bb is None:
                continue
            k = len(seeds)
            h_bb = [v / k for v in h_bb]; h_gi = [v / k for v in h_gi]
            sq, gm = sum(fsq) / k, sum(fg) / k
            bang.append((ds, muc, f_full, sq, gm))
            m, lo, hi = boot(h_gi, rng=rng)
            giong.append((ds, muc, sum(gsq) / k / len(gsq), sum(ggm) / k / len(ggm), m, lo, hi))
            tong_giong.append(h_gi)
            for i, d in enumerate(h_bb):
                cau.append((d, ds, muc, i, F[i], mau[0][i], mau[1][i]))

    # ---- 1. bang chinh
    w("## 1. F1 chuẩn LongBench (không cắt), TB các seed\n")
    w(f"| Tập | Nén | Full KV | SQ | γ={g} | SQ − Full | γ − Full | SQ giữ | γ giữ |")
    w("|---|---|---|---|---|---|---|---|---|")
    for ds, muc, f, sq, gm in bang:
        w(f"| {ds} | {int(float(muc)*100)}% | {f:.2f} | {sq:.2f} | {gm:.2f} | {sq-f:+.2f} | {gm-f:+.2f} "
          f"| {100*sq/f:.0f}% | {100*gm/f:.0f}% |")
    if bang:
        n = len(bang)
        F_, S_, G_ = (sum(r[j] for r in bang) / n for j in (2, 3, 4))
        w(f"| **TB {n} ô** | | {F_:.2f} | {S_:.2f} | {G_:.2f} | {S_-F_:+.2f} | {G_-F_:+.2f} "
          f"| {100*S_/F_:.0f}% | {100*G_/F_:.0f}% |")

    # ---- 2. do giong Full KV
    w("\n## 2. Độ giống Full KV (F1 với câu trả lời Full KV, cả hai cắt `bo_bia`)\n")
    w(f"| Tập | Nén | SQ giống Full | γ={g} giống Full | Δ (γ − SQ) | CI 95% |")
    w("|---|---|---|---|---|---|")
    for ds, muc, s1, s2, m, lo, hi in giong:
        w(f"| {ds} | {int(float(muc)*100)}% | {s1:.1f} | {s2:.1f} | {m:+.2f} | [{lo:+.2f}; {hi:+.2f}] |")
    if tong_giong:
        o = tong_giong
        m = sum(sum(x) / len(x) for x in o) / len(o)
        bs = sorted(sum(sum(rng.choice(x) for _ in x) / len(x) for x in o) / len(o) for _ in range(2000))
        w(f"| **TB {len(o)} ô** | | | | **{m:+.2f}** | [{bs[50]:+.2f}; {bs[1949]:+.2f}] |")
    w("\nDương = câu trả lời của γ giống câu trả lời của Full KV hơn SQ.")

    # ---- 3. cau tao ra muc tang bo_bia
    cau.sort(key=lambda r: r[0], reverse=True)
    sd = seeds[0]

    def in_cau(r):
        d, ds, muc, i, z, x, y = r
        sc = lambda e: qa_f1(cat(e["pred"], "bo_bia"), e["answers"]) * 100
        rut = lambda t: (t[:220] + " …") if len(t) > 220 else t
        w(f"### {ds} {int(float(muc)*100)}% — câu #{i} — Δ bo_bia TB {len(seeds)} seed: {d:+.1f}")
        w(f"- **Đáp án:** {rut(' | '.join(z['answers']))}")
        w(f"- **Full KV** ({sc(z):.0f}): {rut(cat(z['pred'], 'bo_bia'))}")
        w(f"- **SQ, seed {sd}** ({sc(x):.0f}): {rut(cat(x['pred'], 'bo_bia'))}")
        w(f"- **γ={g}, seed {sd}** ({sc(y):.0f}): {rut(cat(y['pred'], 'bo_bia'))}\n")

    duong = sum(1 for r in cau if r[0] > 0); am = sum(1 for r in cau if r[0] < 0)
    w(f"\n## 3. Các câu tạo ra mức chênh `bo_bia` (γ − SQ)\n")
    w(f"Tổng {len(cau)} câu-ô: {duong} câu γ tốt hơn, {am} câu γ kém hơn, "
      f"{len(cau)-duong-am} câu bằng nhau. Câu trả lời in ra là seed {sd} (đã cắt); Δ là TB các seed.\n")
    w(f"### γ tốt hơn nhiều nhất ({a.n_cau} câu)\n")
    for r in cau[: a.n_cau]:
        in_cau(r)
    w(f"### γ kém hơn nhiều nhất ({a.n_cau // 2} câu)\n")
    for r in cau[::-1][: a.n_cau // 2]:
        in_cau(r)

    f = a.out.format(tap=a.tap, g=g, ten=('_' + a.ten) if a.ten else '')
    os.makedirs(os.path.dirname(f) or ".", exist_ok=True)
    open(f, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print(f"\n-> {f}")


if __name__ == "__main__":
    main()
