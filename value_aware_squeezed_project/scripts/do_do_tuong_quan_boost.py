"""
Vong 2 - kiem chung cac luan diem cua bai (chi boosting, beta = 0, phan cum giu nguyen repo goc).

L1  gamma chi tac dong qua sap xep lai cum bien; duoi gamma_first thi y het SQ.
L2  sigma_V mang hai tin hieu nguoc chieu: (+) voi phan SQ cham thieu khoi luong (r_m),
    (-) voi phan Value cua chi phi cat (r_v) o layer sau.
L3  Phan (+) chinh la khoang cach Jensen cua tam Key:  r_m ~ (1/2) Var_cum(logit) = (s^2/2) q^T Sigma_K q.
    Kiem tra: Spearman(r_m, Jensen) va tuong quan rieng phan r_m~nvar | Jensen
    (neu ve ~0 thi sigma_V chi la proxy cua do phan tan Key).
L4  Theo layer: boost co loi o L0-1, co hai o L2-31 khi ngan sach hep -> boost theo layer.
L5  Chuan hoa: min-max vs thu hang vs log-ratio chi doi bien do boost, khong doi thu tu.

Phan A: tuong quan (khong phu thuoc gamma), tren cum ranh gioi ngan sach.
Phan B: gamma_first theo head (cho nvar min-max nhu repo).
Phan C: tap chon that cho tung bien the -> % token doi, d_mass, d_e, ty le thang.
Che do chi_goc=True: chi tinh e0/mass0 (dung cho moc "dense L0-1 cung ngan sach").

Dung:  (trong lay_tensor_buoc1.py)  ghi.them(meta=..., q=..., K=..., ...)
       python do_tuong_quan_boost.py tong_hop ket_qua_vong2.jsonl
       python do_tuong_quan_boost.py tu_kiem_tra
"""
import json
import math
import sys
from collections import defaultdict

GAMMAS = [0.1, 0.5, 1.0, 2.0, 4.0, 8.0]
CHUAN_HOA = ("mm", "rank", "lr")       # min-max (repo), thu hang, log-ratio voi trung vi
LR_C = math.log(4.0)                   # log-ratio: trung vi -> 0, 4x trung vi -> 1 (cat [0,1])
BIEN = 2.0
MIN_CUM_BIEN = 5


# ======================================================================= tinh
def _torch():
    import torch
    return torch


def _spearman_t(a, b):
    torch = _torch()
    ok = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[ok], b[ok]
    if a.numel() < MIN_CUM_BIEN:
        return float("nan")
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = (ra.norm() * rb.norm()).item()
    return float("nan") if den == 0 else (ra @ rb).item() / den


def _partial(rxy, rxz, ryz):
    d = (1 - rxz ** 2) * (1 - ryz ** 2)
    if not (d > 0):
        return float("nan")
    return (rxy - rxz * ryz) / math.sqrt(d)


def _nanmean(xs):
    xs = [x for x in xs if x is not None and x == x and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def _rank_trong_cum(labels, cnt):
    torch = _torch()
    H, N = labels.shape
    cnt_i = cnt.long()
    start_c = cnt_i.cumsum(-1) - cnt_i
    srt = torch.argsort(labels, dim=-1, stable=True)
    lab_srt = labels.gather(-1, srt)
    pos = torch.arange(N, device=labels.device).view(1, -1).expand(H, -1)
    rank_srt = pos - start_c.gather(-1, lab_srt)
    return torch.zeros_like(rank_srt).scatter_(-1, srt, rank_srt).float()


def _chon_budget(score, cnt, labels, rank_tok, budget):
    sc = score.masked_fill(cnt == 0, float("-inf"))
    order = sc.argsort(-1, descending=True)
    sz = cnt.gather(-1, order)
    take_s = (budget - (sz.cumsum(-1) - sz)).clamp(min=0)
    take_s = take_s.minimum(sz)
    take = take_s.new_zeros(take_s.shape).scatter_(-1, order, take_s)
    keep = rank_tok < take.gather(-1, labels)
    return keep, take


def _chuan_hoa(vvar, valid, nvar_mm, kieu):
    torch = _torch()
    if kieu == "mm":
        return nvar_mm
    if kieu == "rank":
        vv = vvar.masked_fill(~valid, float("-inf"))
        rk = vv.argsort(-1).argsort(-1).float()
        n_bo = (~valid).sum(-1, keepdim=True).float()
        n_ok = valid.sum(-1, keepdim=True).float()
        return ((rk - n_bo).clamp(min=0) / (n_ok - 1).clamp(min=1)).masked_fill(~valid, 0)
    if kieu == "lr":
        med = torch.nanmedian(vvar.masked_fill(~valid, float("nan")), dim=-1, keepdim=True).values
        s = torch.log(vvar.clamp(min=1e-12) / med.clamp(min=1e-12)) / LR_C
        return s.clamp(0, 1).masked_fill(~valid, 0)
    raise ValueError(kieu)


def phan_tich(q, K, V, labels, nvar, vvar, keep_ratio, obs_len,
              K_luon=None, V_luon=None, sm_scale=None, chi_goc=False):
    torch = _torch()
    with torch.no_grad():
        q, K, V = q.float(), K.float(), V.float()
        H, N, D = K.shape
        labels = labels.long().reshape(H, N)
        Kc = nvar.reshape(H, -1).shape[-1]
        nvar = nvar.float().reshape(H, Kc).to(K.device)
        vvar = vvar.float().reshape(H, Kc).to(K.device)
        s = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)
        if K_luon is None:
            K_luon = K.new_zeros(H, 0, D)
            V_luon = V.new_zeros(H, 0, V.shape[-1])
        Kx, Vx = K_luon.float(), V_luon.float()
        Dv = V.shape[-1]

        lg = torch.einsum("hd,hnd->hn", q, K) * s
        lgx = torch.einsum("hd,hmd->hm", q, Kx) * s
        mx = lg.max(-1, keepdim=True).values
        if lgx.shape[-1]:
            mx = torch.maximum(mx, lgx.max(-1, keepdim=True).values)
        e, ex = torch.exp(lg - mx), torch.exp(lgx - mx)
        Z = e.sum(-1, keepdim=True) + ex.sum(-1, keepdim=True)
        pi, pix = e / Z, ex / Z
        o = torch.einsum("hn,hnd->hd", pi, V) + torch.einsum("hm,hmd->hd", pix, Vx)

        ones = torch.ones(H, N, device=K.device)
        cnt = torch.zeros(H, Kc, device=K.device).scatter_add_(1, labels, ones)
        n1 = cnt.clamp(min=1)
        iD = labels.unsqueeze(-1).expand(-1, -1, D)
        C = torch.zeros(H, Kc, D, device=K.device).scatter_add_(1, iD, K) / n1.unsqueeze(-1)
        valid = cnt > 0
        lc = torch.einsum("hd,hkd->hk", q, C) * s          # = trung binh logit trong cum

        budget = max(int(float(keep_ratio) * (N + obs_len)) - obs_len, 0)
        rank_tok = _rank_trong_cum(labels, cnt)

        def dau_ra(keep):
            l = torch.cat([lg.masked_fill(~keep, float("-inf")), lgx], -1)
            w = torch.softmax(l, -1)
            return torch.einsum("hn,hnd->hd", w[:, :N], V) + torch.einsum("hm,hmd->hd", w[:, N:], Vx)

        def sai_so(oh):
            return (o - oh).norm(dim=-1) / o.norm(dim=-1).clamp(min=1e-12)

        keep0, take0 = _chon_budget(lc, cnt, labels, rank_tok, budget)
        o0 = dau_ra(keep0)
        e0 = sai_so(o0)
        mass0 = (pi * keep0).sum(-1)
        Cg = {"e0": e0.mean().item(), "mass0": mass0.mean().item()}
        if chi_goc:
            return {"C": Cg}

        iDv = labels.unsqueeze(-1).expand(-1, -1, Dv)
        mass = torch.zeros(H, Kc, device=K.device).scatter_add_(1, labels, pi)
        piv = torch.zeros(H, Kc, Dv, device=K.device).scatter_add_(1, iDv, pi.unsqueeze(-1) * V)

        # ---- khoang cach Jensen: that (tu moi key) va xap xi luu duoc ----
        l2 = torch.zeros(H, Kc, device=K.device).scatter_add_(1, labels, lg * lg) / n1
        J_full = 0.5 * (l2 - lc * lc).clamp(min=0)                     # (s^2/2) q^T Sigma q, chinh xac
        K2 = torch.zeros(H, Kc, D, device=K.device).scatter_add_(1, iD, K * K) / n1.unsqueeze(-1)
        varK = (K2 - C * C).clamp(min=0)                               # phuong sai Key tung kenh
        J_diag = 0.5 * s * s * torch.einsum("hd,hkd->hk", q * q, varK)
        J_iso = 0.5 * s * s * (q * q).sum(-1, keepdim=True) * varK.mean(-1)

        # ---- A. tuong quan tren cum ranh gioi ----
        r_m = (mass / n1).clamp(min=1e-38).log() - lc + (mx + Z.log())  # = log mean exp(l) - mean l
        vbar = piv / mass.clamp(min=1e-38).unsqueeze(-1)
        r_v = (vbar - o0.unsqueeze(1)).norm(dim=-1).clamp(min=1e-38).log()
        r = r_m + r_v
        cut = lc.masked_fill(~(take0 > 0), float("inf")).min(-1, keepdim=True).values
        bien = valid & ((lc - cut).abs() <= math.log(BIEN)) & (mass > 0)

        s_norm = {k: _chuan_hoa(vvar, valid, nvar, k) for k in CHUAN_HOA}
        du_doan = {"nvar": nvar, "J_full": J_full, "J_diag": J_diag, "J_iso": J_iso}
        A = {}
        cap = [("r", r), ("r_m", r_m), ("r_v", r_v)]
        per = defaultdict(list)
        for h in range(H):
            b = bien[h]
            for tr, rr in cap:
                for tx, xx in du_doan.items():
                    per[f"{tr}~{tx}"].append(_spearman_t(rr[h][b], xx[h][b]))
            per["nvar~J_full"].append(_spearman_t(nvar[h][b], J_full[h][b]))
            rxy = _spearman_t(r_m[h][b], nvar[h][b])
            rxz = _spearman_t(r_m[h][b], J_full[h][b])
            ryz = _spearman_t(nvar[h][b], J_full[h][b])
            per["r_m~nvar|J_full"].append(_partial(rxy, rxz, ryz))
        A = {k: _nanmean(v) for k, v in per.items()}
        A["so_cum_bien_tb"] = bien.float().sum(-1).mean().item()

        # ---- B. gamma_first (nvar min-max) ----
        Sx = torch.exp(lc - lc.masked_fill(~valid, -1e30).max(-1, keepdim=True).values)
        vao, ra = (take0 > 0) & valid, (take0 == 0) & valid
        gf = []
        for h in range(H):
            Si, si = Sx[h][vao[h]], nvar[h][vao[h]]
            Sj, sj = Sx[h][ra[h]], nvar[h][ra[h]]
            if Si.numel() == 0 or Sj.numel() == 0:
                gf.append(float("inf"))
                continue
            num = Si.unsqueeze(1) - Sj.unsqueeze(0)
            den = Sj.unsqueeze(0) * sj.unsqueeze(0) - Si.unsqueeze(1) * si.unsqueeze(1)
            g = torch.where(den > 0, num / den.clamp(min=1e-38), torch.full_like(num, float("inf")))
            gf.append(g.min().item())
        gft = torch.tensor(gf)
        fin = gft[torch.isfinite(gft)]
        B = {"gamma_first_q50": fin.median().item() if fin.numel() else float("inf"),
             "ty_le_head_khong_bao_gio_doi": (~torch.isfinite(gft)).float().mean().item()}

        # ---- C. bien the ----
        bt = {}
        for k in CHUAN_HOA:
            for g in GAMMAS:
                bt[f"{k}_g={g:g}"] = lc + torch.log1p(g * s_norm[k])
        bt["jensen_full"] = lc + J_full          # tham chieu: hieu chinh Jensen bac hai (khong luu duoc re)
        bt["jensen_diag"] = lc + J_diag          # tham chieu: ban cheo (luu duoc, H x K x D)
        for ten, sc in bt.items():
            keep, _ = _chon_budget(sc, cnt, labels, rank_tok, budget)
            eg = sai_so(dau_ra(keep))
            doi = (keep ^ keep0).float().sum(-1) / N
            co = (doi > 0).float().sum().item()
            Cg[ten] = {
                "tok": 100 * doi.mean().item(),
                "dm": 1e3 * ((pi * keep).sum(-1) - mass0).mean().item(),
                "de": 1e3 * (eg - e0).mean().item(),
                "win": 100 * ((eg < e0) & (doi > 0)).float().sum().item() / co if co else float("nan"),
            }
        return {"A": A, "B": B, "C": Cg}


class BoGhi:
    def __init__(self, duong_dan):
        self.f = open(duong_dan, "a", encoding="utf-8")

    def them(self, meta, **kw):
        kq = phan_tich(**kw)
        self.f.write(json.dumps({"meta": meta, **kq}, ensure_ascii=False) + "\n")
        self.f.flush()
        return kq

    def dong(self):
        self.f.close()


# ================================================================== tong hop
# (chi dung json/math, chay duoc ca tren may khong co torch)
def _thong_ke_doc(rows, getter):
    by = defaultdict(list)
    for r in rows:
        v = getter(r)
        if v is not None and v == v and math.isfinite(v):
            by[r["meta"]["tai_lieu"]].append(v)
    dm = [sum(v) / len(v) for v in by.values() if v]
    if not dm:
        return float("nan"), float("nan"), float("nan")
    m = sum(dm) / len(dm)
    sd = (sum((x - m) ** 2 for x in dm) / max(len(dm) - 1, 1)) ** 0.5
    return m, sd / len(dm) ** 0.5, sum(x < 0 for x in dm) / len(dm)


def _gate_doc(rows, ten, gate):
    """Delta e (x1e-3) trung binh tren MOI layer, boost chi o layer trong gate (layer khac = 0)."""
    by = defaultdict(list)
    for r in rows:
        v = r["C"][ten]["de"] if r["meta"]["layer"] in gate else 0.0
        by[(r["meta"]["tai_lieu"])].append(v)
    dm = [sum(v) / len(v) for v in by.values()]
    m = sum(dm) / len(dm)
    sd = (sum((x - m) ** 2 for x in dm) / max(len(dm) - 1, 1)) ** 0.5
    return m, sd / len(dm) ** 0.5, sum(x < 0 for x in dm) / len(dm)


def tong_hop(duong_dan):
    rows = [json.loads(l) for l in open(duong_dan, encoding="utf-8") if l.strip()]
    chinh = [r for r in rows if "A" in r]
    goc = [r for r in rows if "A" not in r]
    nl = 1 + max(r["meta"]["layer"] for r in chinh)
    GATES = {"L0": {0}, "L0-1": {0, 1}, "L0-2": {0, 1, 2}, "L0-3": {0, 1, 2, 3}, "all": set(range(nl))}
    taps = sorted({r["meta"]["tap"] for r in chinh}) + ["ALL"]
    keeps = sorted({r["meta"]["keep"] for r in chinh}, reverse=True)

    for keep in keeps:
        for tap in taps:
            R = [r for r in chinh if r["meta"]["keep"] == keep and (tap == "ALL" or r["meta"]["tap"] == tap)]
            if not R:
                continue
            print(f"\n######## tap={tap}  keep={keep:g}  (dong={len(R)})")
            for nhom, f in (("L0-1", lambda L: L <= 1), ("L2+", lambda L: L >= 2)):
                Rg = [r for r in R if f(r["meta"]["layer"])]
                g = lambda k: _thong_ke_doc(Rg, lambda r: r["A"].get(k))[0]
                print(f"  [{nhom}] L2: r_m~nvar={g('r_m~nvar'):+.3f}  r_v~nvar={g('r_v~nvar'):+.3f}  r~nvar={g('r~nvar'):+.3f}"
                      f"   gamma_first_q50={_thong_ke_doc(Rg, lambda r: r['B']['gamma_first_q50'])[0]:.3f}")
                print(f"  [{nhom}] L3: r_m~J_full={g('r_m~J_full'):+.3f}  r_m~J_diag={g('r_m~J_diag'):+.3f}  r_m~J_iso={g('r_m~J_iso'):+.3f}"
                      f"  nvar~J_full={g('nvar~J_full'):+.3f}  r_m~nvar|J_full={g('r_m~nvar|J_full'):+.3f}")
                print(f"  [{nhom}] e0={_thong_ke_doc(Rg, lambda r: r['C']['e0'])[0]:.4f}  mass0={_thong_ke_doc(Rg, lambda r: r['C']['mass0'])[0]:.4f}")
                print(f"     {'bien the':<14}{'tok%':>7}{'dmass e-3':>11}{'de e-3':>9}{'±se':>7}{'doc<0':>7}{'win%':>6}")
                for ten in [f"{k}_g={x:g}" for k in CHUAN_HOA for x in GAMMAS] + ["jensen_diag", "jensen_full"]:
                    de, se, fn = _thong_ke_doc(Rg, lambda r: r["C"][ten]["de"])
                    print(f"     {ten:<14}{_thong_ke_doc(Rg, lambda r: r['C'][ten]['tok'])[0]:>7.3f}"
                          f"{_thong_ke_doc(Rg, lambda r: r['C'][ten]['dm'])[0]:>+11.3f}{de:>+9.3f}{se:>7.3f}{fn:>7.2f}"
                          f"{_thong_ke_doc(Rg, lambda r: r['C'][ten]['win'])[0]:>6.1f}")

            # ---- L4: boost theo layer, so voi moc cong bang ----
            e_sq = _thong_ke_doc(R, lambda r: r["C"]["e0"])[0]
            print(f"  L4 boost theo layer: Delta e (x1e-3) trung binh tren {nl} layer; e(SQ, moi layer)={1e3*e_sq:.1f}e-3")
            print(f"     {'bien the':<14}" + "".join(f"{gn:>16}" for gn in GATES))
            for ten in [f"mm_g={x:g}" for x in GAMMAS] + [f"rank_g={x:g}" for x in (1.0, 2.0, 4.0)] + [f"lr_g={x:g}" for x in (1.0, 2.0, 4.0)]:
                cells = []
                for gn, gs in GATES.items():
                    m, se, fn = _gate_doc(R, ten, gs)
                    cells.append(f"{m:+8.2f}({fn:.2f})")
                print(f"     {ten:<14}" + "".join(f"{c:>16}" for c in cells))
            # moc dense L0-1 cung tong ngan sach: L0-1 doc het (e=0), L2+ giu keep_deep
            keep_deep = (keep * nl - 2) / (nl - 2)
            G = [r for r in goc if abs(r["meta"]["keep"] - keep_deep) < 5e-3
                 and (tap == "ALL" or r["meta"]["tap"] == tap)]
            if G:
                e_deep = _thong_ke_doc(G, lambda r: r["C"]["e0"])[0]
                e_dense = e_deep * (nl - 2) / nl
                print(f"  Moc dense L0-1 cung ngan sach (L2+ giu {100*keep_deep:.1f}%): e={1e3*e_dense:.1f}e-3"
                      f"  -> so voi SQ: {1e3*(e_dense-e_sq):+.1f}e-3")
            else:
                print(f"  (chua co dong chi_goc voi keep={keep_deep:.3f} -> chay --keep_deep de co moc dense L0-1)")


def tu_kiem_tra():
    torch = _torch()
    torch.manual_seed(0)
    H, N, D, Kc, M = 4, 1500, 64, 75, 120
    labels = torch.randint(0, Kc, (H, N))
    cen = torch.randn(H, Kc, D)
    sp = (0.2 + torch.rand(H, Kc, 1))
    K = cen.gather(1, labels.unsqueeze(-1).expand(-1, -1, D)) + sp.gather(1, labels.unsqueeze(-1)) * torch.randn(H, N, D)
    V = torch.randn(H, N, D)
    cnt = torch.zeros(H, Kc).scatter_add_(1, labels, torch.ones(H, N)).clamp(min=1)
    mu = torch.zeros(H, Kc, D).scatter_add_(1, labels.unsqueeze(-1).expand(-1, -1, D), V) / cnt.unsqueeze(-1)
    vv = torch.zeros(H, Kc).scatter_add_(1, labels, (V - mu.gather(1, labels.unsqueeze(-1).expand(-1, -1, D))).pow(2).sum(-1)) / cnt
    nv = (vv - vv.min(-1, keepdim=True).values) / (vv.max(-1, keepdim=True).values - vv.min(-1, keepdim=True).values)
    for kr in (0.3, 0.1):
        kq = phan_tich(torch.randn(H, D) * 2, K, V, labels, nv, vv, keep_ratio=kr, obs_len=100,
                       K_luon=torch.randn(H, M, D), V_luon=torch.randn(H, M, D))
        print(kr, json.dumps(kq["A"])[:400])
        print(kr, "e0", kq["C"]["e0"], "jensen_full", kq["C"]["jensen_full"])
    print(phan_tich(torch.randn(H, D), K, V, labels, nv, vv, keep_ratio=0.25, obs_len=100, chi_goc=True))
    print("OK")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "tu_kiem_tra":
        tu_kiem_tra()
    elif len(sys.argv) >= 3 and sys.argv[1] == "tong_hop":
        tong_hop(sys.argv[2])
    else:
        print(__doc__)
