#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ve_hinh_vong2.py - Ve 3 hinh co che tu ket_qua_vong2.jsonl (khong can torch).

  fig_layer_delta_e.pdf   Sai so dau ra tuong doi theo tung layer (boost moi layer), 2 muc ngan sach
  fig_gating.pdf          Boost moi layer vs chi layer 0-1, theo gamma, kem moc dense L0-1 cung ngan sach
  fig_mechanism.pdf       Tuong quan: sigma_V voi 2 thanh phan chi phi cat, va voi khoang cach Jensen

python3 ve_hinh_vong2.py ket_qua_vong2.jsonl --out figs/ [--chuan mm] [--lang en|vi]
"""
import argparse
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# bang mau tham chieu (light): xanh, cam, aqua; xam trung tinh cho moc
C1, C2, C3 = "#2a78d6", "#eb6834", "#1baf7a"
XAM, CHU, CHU2, LUOI = "#8a8985", "#0b0b0b", "#52514e", "#e4e3df"

T = {
    "en": dict(layer="Layer", rel="Relative change in output error (%)", keep="keep {k}% of tokens",
               allL="boost all layers", gl="boost layers 0–1 only", dense="dense layers 0–1 (same total budget)",
               gamma="γ", avg="Δ output error (% of SQ)\nmean over 32 layers",
               mech_y="Spearman\n(boundary clusters)",
               m1="σ_V vs. SQ mass\nunderestimation", m2="σ_V vs. value part\nof pruning cost",
               m3="Jensen gap vs. SQ mass\nunderestimation", m4="σ_V vs. mass underest.\n| Jensen gap",
               g01="layers 0–1", g2="layers 2–31", better="↓ better"),
    "vi": dict(layer="Layer", rel="Thay đổi sai số đầu ra tương đối (%)", keep="giữ {k}% token",
               allL="boost mọi layer", gl="chỉ boost layer 0–1", dense="đọc toàn bộ layer 0–1 (cùng ngân sách)",
               gamma="γ", avg="Δ sai số đầu ra (% so với SQ)\nTB 32 layer",
               mech_y="Spearman\n(cụm ranh giới)",
               m1="σ_V ~ phần SQ\nchấm thiếu khối lượng", m2="σ_V ~ phần Value\ncủa chi phí cắt",
               m3="Jensen ~ phần SQ\nchấm thiếu khối lượng", m4="σ_V ~ chấm thiếu\n| Jensen",
               g01="layer 0–1", g2="layer 2–31", better="↓ tốt hơn"),
}


def kieu_truc(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(XAM)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=CHU2, labelsize=8, width=0.8, color=XAM)
    ax.grid(axis="y", color=LUOI, linewidth=0.6)
    ax.set_axisbelow(True)


def doc(path):
    chinh, goc = [], []
    for l in open(path, encoding="utf-8"):
        if l.strip():
            r = json.loads(l)
            (chinh if "A" in r else goc).append(r)
    return chinh, goc


def tb(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("--out", default="figs")
    ap.add_argument("--chuan", default="mm", help="mm | rank | lr")
    ap.add_argument("--gamma_layer", default="4", help="gamma cho hinh theo layer")
    ap.add_argument("--lang", default="en")
    a = ap.parse_args()
    L = T[a.lang]
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.titlesize": 9})
    chinh, goc = doc(a.jsonl)
    nl = 1 + max(r["meta"]["layer"] for r in chinh)
    keeps = sorted({r["meta"]["keep"] for r in chinh}, reverse=True)
    gammas = ["1", "2", "4", "8"]

    # ---------- Hinh 1: theo layer ----------
    fig, axs = plt.subplots(1, len(keeps), figsize=(7.0, 2.4), sharey=False)
    for ax, k in zip(axs, keeps):
        R = [r for r in chinh if r["meta"]["keep"] == k]
        e0 = defaultdict(list)
        de = defaultdict(lambda: defaultdict(list))
        for r in R:
            e0[r["meta"]["layer"]].append(r["C"]["e0"])
            for g in ("1", a.gamma_layer):
                de[g][r["meta"]["layer"]].append(r["C"][f"{a.chuan}_g={g}"]["de"])
        xs = list(range(nl))
        for g, c in (("1", C1), (a.gamma_layer, C2)):
            ys = [100 * tb(de[g][i]) / 1e3 / tb(e0[i]) for i in xs]
            ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=3, label=f"γ = {g}")
        ax.axhline(0, color=XAM, linewidth=0.8)
        ax.axvspan(-0.5, 1.5, color=C3, alpha=0.10, linewidth=0)
        ax.set_title(L["keep"].format(k=int(round(100 * k))), color=CHU)
        ax.set_xlabel(L["layer"], color=CHU2)
        ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
        kieu_truc(ax)
    axs[0].set_ylabel(L["rel"], color=CHU2)
    axs[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_layer_delta_e.{ext}"), dpi=200)
    plt.close(fig)

    # ---------- Hinh 2: gate ----------
    fig, axs = plt.subplots(1, len(keeps), figsize=(7.0, 2.4))
    for ax, k in zip(axs, keeps):
        R = [r for r in chinh if r["meta"]["keep"] == k]
        e_sq = tb([r["C"]["e0"] for r in R])
        vals = {"all": [], "gl": []}
        for g in gammas:
            ten = f"{a.chuan}_g={g}"
            tat = tb([r["C"][ten]["de"] for r in R]) / 1e3
            gl = tb([r["C"][ten]["de"] if r["meta"]["layer"] <= 1 else 0.0 for r in R]) / 1e3
            vals["all"].append(100 * tat / e_sq)
            vals["gl"].append(100 * gl / e_sq)
        x = list(range(len(gammas)))
        w = 0.36
        ax.bar([i - w / 2 - 0.01 for i in x], vals["all"], w, color=C1, label=L["allL"])
        ax.bar([i + w / 2 + 0.01 for i in x], vals["gl"], w, color=C2, label=L["gl"])
        kd = (k * nl - 2) / (nl - 2)
        G = [r for r in goc if abs(r["meta"]["keep"] - kd) < 5e-3]
        if G:
            e_dense = tb([r["C"]["e0"] for r in G]) * (nl - 2) / nl
            d = 100 * (e_dense - e_sq) / e_sq
            lo, hi = ax.get_ylim()
            if lo - 0.5 <= d <= hi + 0.5:
                ax.axhline(d, color=XAM, linestyle="--", linewidth=1.2, label=L["dense"])
            else:
                ax.annotate(f"{L['dense']}:\n{d:+.0f}% (ngoài trục)" if a.lang == "vi" else f"{L['dense']}:\n{d:+.0f}% (off scale)",
                            xy=(0.02, 0.98), xycoords="axes fraction",
                            ha="left", va="top", fontsize=7, color=CHU2)
        ax.axhline(0, color=XAM, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels([f"γ={g}" for g in gammas])
        ax.set_title(L["keep"].format(k=int(round(100 * k))), color=CHU)
        kieu_truc(ax)
    axs[0].set_ylabel(L["avg"], color=CHU2)
    h, l = axs[0].get_legend_handles_labels()
    h2, l2 = axs[-1].get_legend_handles_labels()
    for hh, ll in zip(h2, l2):
        if ll not in l:
            h.append(hh)
            l.append(ll)
    fig.legend(h, l, frameon=False, fontsize=7, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_gating.{ext}"), dpi=200)
    plt.close(fig)

    # ---------- Hinh 3: co che ----------
    keys = [("r_m~nvar", L["m1"]), ("r_v~nvar", L["m2"]), ("r_m~J_full", L["m3"]), ("r_m~nvar|J_full", L["m4"])]
    fig, ax = plt.subplots(figsize=(7.0, 2.4))
    x = list(range(len(keys)))
    w = 0.36
    for j, (nhan, f, c) in enumerate(((L["g01"], lambda Lr: Lr <= 1, C1), (L["g2"], lambda Lr: Lr >= 2, C2))):
        R = [r for r in chinh if f(r["meta"]["layer"])]
        ys = [tb([r["A"].get(kk) for r in R]) for kk, _ in keys]
        xs = [i + (j - 0.5) * (w + 0.02) for i in x]
        ax.bar(xs, ys, w, color=c, label=nhan)
        for xi, yi in zip(xs, ys):
            ax.text(xi, yi + (0.02 if yi >= 0 else -0.02), f"{yi:+.2f}", ha="center",
                    va="bottom" if yi >= 0 else "top", fontsize=7, color=CHU2)
    ax.axhline(0, color=XAM, linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([t for _, t in keys], fontsize=7)
    ax.set_ylabel(L["mech_y"], color=CHU2)
    ax.set_ylim(-0.35, 1.08)
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    kieu_truc(ax)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_mechanism.{ext}"), dpi=200)
    plt.close(fig)
    print("Da ghi:", ", ".join(f"{a.out}/fig_{n}.pdf" for n in ("layer_delta_e", "gating", "mechanism")))


if __name__ == "__main__":
    main()
