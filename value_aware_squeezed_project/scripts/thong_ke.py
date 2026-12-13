#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
thong_ke.py - ham dung chung cho bang_chinh.py va bang_iso_budget.py.

  diem_tung_cau(path, ds, root) -> diem QA F1 (x100) cua tung cau, theo thu tu trong file
  bootstrap(cells, B, seed)     -> paired bootstrap phan tang theo o (mean, se, lo, hi, p)
  boot_gop(vals, B, seed)       -> bootstrap tren mot danh sach gia tri theo cau (mean, lo, hi)
  holm(ps)                      -> p-value hieu chinh Holm
"""
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xuat_ket_qua as X  # noqa: E402

ROOT_MAC_DINH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "../../SqueezedAttention-main/LongBench")


def diem_tung_cau(path, ds, root):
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


def bootstrap(cells, B=10000, seed=0):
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


def boot_gop(vals, B=10000, seed=0):
    rng = random.Random(seed)
    n = len(vals)
    m = sum(vals) / n
    bs = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return m, bs[int(0.025 * B)], bs[int(0.975 * B) - 1]


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj
