#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ve_hinh_longbench.py - Ve ket qua LongBench cua boost theo layer (beta = 0, luat budget).

  fig_val_sweep.pdf   VAL : hieu F1 so voi gamma = 0 theo gamma (cung seed, TB seed), 95% CI
  fig_test.pdf        TEST: hieu F1 cua gamma da chon theo tung tap x muc nen, 95% CI

Dat CUNG thu muc voi kiem_tra_gamma_layer.py va xuat_ket_qua.py.
  python3 ve_hinh_longbench.py                      # chi hinh val
  python3 ve_hinh_longbench.py --test 4             # them hinh test cho gamma = 4
  --gammas "2 4 8" --layers 0-1 --muc_nen "70 80 90" --seeds "0 1 2" --lang vi|en --out figs
"""
import argparse
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kiem_tra_gamma_layer as K  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a"]
XAM, CHU, CHU2, LUOI = "#8a8985", "#0b0b0b", "#52514e", "#e4e3df"
TEN = {"qasper_val": "Qasper", "narrativeqa_val": "NarrativeQA", "multifieldqa_en_val": "MFQA-en",
       "qasper": "Qasper", "narrativeqa": "NarrativeQA", "multifieldqa_en_test": "MFQA-en"}
T = {"en": dict(keep="compression {p}%", dy="ΔF1 vs. γ = 0 (points)", g="γ (layers 0–1 only)",
                test="Test: γ = {g}, layers 0–1 only", mean="mean"),
     "vi": dict(keep="nén {p}%", dy="ΔF1 so với γ = 0 (điểm)", g="γ (chỉ layer 0–1)",
                test="Test: γ = {g}, chỉ layer 0–1", mean="TB")}


def truc(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(XAM)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=CHU2, labelsize=8, width=0.8, color=XAM)
    ax.grid(axis="y", color=LUOI, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.axhline(0, color=XAM, linewidth=0.8)


def o(a, g, ds, p):
    d, e = K.hieu_theo_cau(a, g, a.layers, ds, p)
    if d is None:
        print("  bo qua:", e)
        return None
    m, se, lo, hi, pv = K.bootstrap([d], B=a.B)
    return m, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ROOT", K._ROOT))
    ap.add_argument("--model", default="LLaMA-2-7B-32K")
    ap.add_argument("--pc", type=int, default=5)
    ap.add_argument("--gammas", default="2 4 8")
    ap.add_argument("--layers", default="0-1")
    ap.add_argument("--muc_nen", default="70 80 90")
    ap.add_argument("--seeds", default="0 1 2")
    ap.add_argument("--B", type=int, default=2000)
    ap.add_argument("--test", default=None)
    ap.add_argument("--chi_test", action="store_true", help="khong ve lai hinh val (de khong ghi de)")
    ap.add_argument("--lang", default="vi")
    ap.add_argument("--out", default="figs")
    a = ap.parse_args()
    a.root = os.path.abspath(a.root)
    a.muc_nen = [int(x) for x in a.muc_nen.split()]
    a.seeds = a.seeds.split()
    L = T[a.lang]
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.titlesize": 9})
    gammas = a.gammas.split()

    # ---------- VAL ----------
    if a.chi_test:
        pass
    else:
        ve_val(a, L, gammas)
    ve_test(a, L)


def ve_val(a, L, gammas):
    fig, axs = plt.subplots(1, len(a.muc_nen), figsize=(7.0, 2.4), sharey=True)
    axs = axs if len(a.muc_nen) > 1 else [axs]
    for ax, p in zip(axs, a.muc_nen):
        for j, ds in enumerate(K.VAL):
            xs, ys, lo, hi = [0.0], [0.0], [0.0], [0.0]
            for g in gammas:
                r = o(a, g, ds, p)
                if r:
                    xs.append(float(g)); ys.append(r[0]); lo.append(r[0] - r[1]); hi.append(r[2] - r[0])
            if len(xs) > 1:
                off = (j - 1) * 0.06 * max(float(g) for g in gammas)
                ax.errorbar([x + off for x in xs], ys, yerr=[lo, hi], color=C[j], linewidth=2, marker="o",
                            markersize=4, capsize=2, elinewidth=0.8, label=TEN[ds])
        ax.set_title(L["keep"].format(p=p), color=CHU)
        ax.set_xticks([0.0] + [float(g) for g in gammas])
        ax.set_xticklabels(["0"] + gammas)
        ax.set_xlabel(L["g"], color=CHU2)
        truc(ax)
    axs[0].set_ylabel(L["dy"], color=CHU2)
    axs[0].legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(a.out, f"fig_val_sweep.{ext}"), dpi=200)
    plt.close(fig)
    print(f"Da ghi {a.out}/fig_val_sweep.pdf")


def ve_test(a, L):
    if a.test:
        fig, ax = plt.subplots(figsize=(7.0, 2.4))
        w = 0.8 / len(a.muc_nen)
        for j, p in enumerate(a.muc_nen):
            for i, ds in enumerate(K.TEST):
                r = o(a, a.test, ds, p)
                if not r:
                    continue
                x = i + (j - (len(a.muc_nen) - 1) / 2) * (w + 0.01)
                ax.bar(x, r[0], w, color=C[j % 3], label=L["keep"].format(p=p) if i == 0 else None)
                ax.errorbar(x, r[0], yerr=[[r[0] - r[1]], [r[2] - r[0]]], color=CHU2, capsize=2, linewidth=0.8)
        ax.set_xticks(range(len(K.TEST)))
        ax.set_xticklabels([TEN[d] for d in K.TEST])
        ax.set_ylabel(L["dy"], color=CHU2)
        ax.set_title(L["test"].format(g=a.test), color=CHU)
        ax.legend(frameon=False, fontsize=7, loc="best")
        truc(ax)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(a.out, f"fig_test.{ext}"), dpi=200)
        plt.close(fig)
        print(f"Da ghi {a.out}/fig_test.pdf")


if __name__ == "__main__":
    main()
