"""
Buoc 1: sigma~ (phuong sai Value) co chi dung vao cho SQ cham diem sai khong?

Khong can LongBench, khong can sinh van ban, khong can sweep gamma.
Chay tren tensor q, K, V lay tu attention day du (giong pipeline do cua bai FJCAI).

Ba phan, deu tinh trong MOT lan goi cho moi (layer, buoc giai ma):
  A. Tuong quan (KHONG phu thuoc gamma), chi tren cac cum o RANH GIOI ngan sach:
       r_m = log(khoi luong that / token) - log(diem SQ / token)   phan SQ cham sai ve khoi luong
       r_v = log ||vbar_k - o_hat||                                 phan "Value" cua chi phi cat
       r   = r_m + r_v = log(chi phi cat that / token) - log(diem SQ)
     Spearman cua r, r_m, r_v voi: sigma~ (nvar), sigma^2 tho (vvar), 0.5*log(d^2 + sigma^2).
     > 0 nghia la: day cum do len (boost) la dung huong.
  B. gamma_first: gamma nho nhat lam tap chon doi it nhat mot token (theo tung head).
     Tap chon la hang so tung khoang theo gamma, nen gamma < gamma_first = y het gamma = 0.
  C. Kiem tra nhanh tren luoi gamma (chi la sap xep lai, vai mili-giay): ty le token doi,
     khoi luong giu, sai so dau ra e (cong thuc 5) - de doi chieu voi Bang I.

Luat chon: dung ham budget trong modeling_llama.py (ClusterKV, cat cum bien theo vi tri).

Cach dung trong script lay tensor co san (hook o tung layer):
    from do_tuong_quan_boost import BoGhi
    ghi = BoGhi("ket_qua_buoc1.jsonl")
    ghi.them(meta=dict(tap="hotpotqa", p=0.9, layer=l, buoc=t, tai_lieu=i, seed=s),
             q=q,                 # (H, D)    truy van cua token hien tai
             K=K_prefix, V=V_prefix,  # (H, N, D) phan tien to CO NHAN cum (khong gom cua so)
             labels=labels,       # (H, N)    nhan cum (centroid_labels cua layer nay)
             nvar=nvar, vvar=vvar,    # (H, Kc)   normalized_variance va value_variance (.pt da luu)
             keep_ratio=1-p, obs_len=100,
             K_luon=K_luon, V_luon=V_luon)  # (H, M, D) cua so + moi token sau tien to (luon doc)
    ...
    python do_tuong_quan_boost.py tong_hop ket_qua_buoc1.jsonl
Tu kiem tra (du lieu ngau nhien, chi de chac code chay):
    python do_tuong_quan_boost.py tu_kiem_tra
"""
import json
import math
import sys
from collections import defaultdict

import torch

GAMMAS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]
RHOS = [0.0, 0.5, 1.0]          # cho he so suy ra sqrt(d^2 + rho*sigma^2), doi chieu
BIEN = 2.0                      # cum ranh gioi: diem SQ trong khoang x/2 .. x2 diem cum bi cat
MIN_CUM_BIEN = 5                # head co it hon so cum bien nay thi bo qua o phan A


# ------------------------------------------------------------------ tien ich
def _spearman(a, b):
    ok = torch.isfinite(a) & torch.isfinite(b)
    a, b = a[ok], b[ok]
    if a.numel() < MIN_CUM_BIEN:
        return float("nan")
    ra = a.argsort().argsort().float()
    rb = b.argsort().argsort().float()
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = (ra.norm() * rb.norm()).item()
    return float("nan") if den == 0 else (ra @ rb).item() / den


def _nanmean(xs):
    xs = [x for x in xs if x == x and math.isfinite(x)]
    return sum(xs) / len(xs) if xs else float("nan")


def _rank_trong_cum(labels, cnt):
    """Hang cua moi token trong cum cua no theo vi tri - y het modeling_llama.py."""
    H, N = labels.shape
    cnt_i = cnt.long()
    start_c = cnt_i.cumsum(-1) - cnt_i
    srt = torch.argsort(labels, dim=-1, stable=True)
    lab_srt = labels.gather(-1, srt)
    pos = torch.arange(N, device=labels.device).view(1, -1).expand(H, -1)
    rank_srt = pos - start_c.gather(-1, lab_srt)
    return torch.zeros_like(rank_srt).scatter_(-1, srt, rank_srt).float()


def _chon_budget(score, cnt, labels, rank_tok, budget):
    """score: (H, Kc) diem/token (log hay khong deu duoc, chi can don dieu)."""
    sc = score.masked_fill(cnt == 0, float("-inf"))
    order = sc.argsort(-1, descending=True)
    sz = cnt.gather(-1, order)
    take_s = torch.minimum((budget - (sz.cumsum(-1) - sz)).clamp(min=0), sz)
    take = torch.zeros_like(take_s).scatter_(-1, order, take_s)
    keep = rank_tok < take.gather(-1, labels)
    return keep, take


# ------------------------------------------------------------- phan tich chinh
@torch.no_grad()
def phan_tich(q, K, V, labels, nvar, vvar, keep_ratio, obs_len,
              K_luon=None, V_luon=None, sm_scale=None):
    q, K, V = q.float(), K.float(), V.float()
    labels = labels.long().reshape(K.shape[0], K.shape[1])
    H, N, D = K.shape
    Kc = nvar.reshape(H, -1).shape[-1]
    nvar = nvar.float().reshape(H, Kc).to(K.device)
    vvar = vvar.float().reshape(H, Kc).to(K.device)
    s = sm_scale if sm_scale is not None else 1.0 / math.sqrt(D)
    if K_luon is None:
        K_luon = K.new_zeros(H, 0, D)
        V_luon = V.new_zeros(H, 0, V.shape[-1])
    Kx, Vx = K_luon.float(), V_luon.float()

    # attention day du
    lg = torch.einsum("hd,hnd->hn", q, K) * s
    lgx = torch.einsum("hd,hmd->hm", q, Kx) * s
    mx = torch.maximum(lg.max(-1, keepdim=True).values,
                       lgx.max(-1, keepdim=True).values if lgx.shape[-1] else lg.max(-1, keepdim=True).values)
    e, ex = torch.exp(lg - mx), torch.exp(lgx - mx)
    Z = e.sum(-1, keepdim=True) + ex.sum(-1, keepdim=True)
    pi, pix = e / Z, ex / Z
    o = torch.einsum("hn,hnd->hd", pi, V) + torch.einsum("hm,hmd->hd", pix, Vx)

    # thong ke cum
    cnt = torch.zeros(H, Kc, device=K.device).scatter_add_(1, labels, torch.ones(H, N, device=K.device))
    n1 = cnt.clamp(min=1).unsqueeze(-1)
    iD = labels.unsqueeze(-1).expand(-1, -1, D)
    iDv = labels.unsqueeze(-1).expand(-1, -1, V.shape[-1])
    C = torch.zeros(H, Kc, D, device=K.device).scatter_add_(1, iD, K) / n1
    mu = torch.zeros(H, Kc, V.shape[-1], device=K.device).scatter_add_(1, iDv, V) / n1
    mass = torch.zeros(H, Kc, device=K.device).scatter_add_(1, labels, pi)
    piv = torch.zeros(H, Kc, V.shape[-1], device=K.device).scatter_add_(1, iDv, pi.unsqueeze(-1) * V)
    valid = cnt > 0

    # diem SQ (cong thuc 1, log, chua chuan hoa) va o_ref uoc luong tu tam (nhu khoi VBLEND)
    lc = torch.einsum("hd,hkd->hk", q, C) * s
    mc = torch.maximum(lc.masked_fill(~valid, -1e30).max(-1, keepdim=True).values,
                       lgx.max(-1, keepdim=True).values if lgx.shape[-1] else lc.max(-1, keepdim=True).values)
    wc = cnt * torch.exp(lc - mc)
    wx = torch.exp(lgx - mc)
    Zh = wc.sum(-1, keepdim=True) + wx.sum(-1, keepdim=True)
    o_ref = torch.einsum("hk,hkd->hd", wc / Zh, mu) + torch.einsum("hm,hmd->hd", wx / Zh, Vx)
    d2 = (mu - o_ref.unsqueeze(1)).pow(2).sum(-1)

    # tap chon goc (gamma = 0)
    budget = max(int(float(keep_ratio) * (N + obs_len)) - obs_len, 0)
    rank_tok = _rank_trong_cum(labels, cnt)

    def dau_ra(keep):
        l = torch.cat([lg.masked_fill(~keep, float("-inf")), lgx], -1)
        w = torch.softmax(l, -1)
        return torch.einsum("hn,hnd->hd", w[:, :N], V) + torch.einsum("hm,hmd->hd", w[:, N:], Vx)

    def sai_so(o_hat):
        return ((o - o_hat).norm(dim=-1) / o.norm(dim=-1).clamp(min=1e-12))   # (H,)

    keep0, take0 = _chon_budget(lc, cnt, labels, rank_tok, budget)
    o0 = dau_ra(keep0)
    e0 = sai_so(o0)
    mass0 = (pi * keep0).sum(-1)

    # ---------------- A. tuong quan tren cum ranh gioi -------------------------
    cost = (piv - mass.unsqueeze(-1) * o0.unsqueeze(1)).norm(dim=-1)          # ||sum pi (v - o_hat)||
    r_m = (mass / cnt.clamp(min=1)).clamp(min=1e-38).log() - (lc - mx.squeeze(-1).unsqueeze(-1)) + Z.log()
    vbar = piv / mass.clamp(min=1e-38).unsqueeze(-1)
    r_v = (vbar - o0.unsqueeze(1)).norm(dim=-1).clamp(min=1e-38).log()
    r = r_m + r_v
    # diem cum bi cat = diem nho nhat trong cac cum co take > 0
    cut = lc.masked_fill(~(take0 > 0), float("inf")).min(-1, keepdim=True).values
    bien = valid & ((lc - cut).abs() <= math.log(BIEN)) & (mass > 0)

    du_doan = {
        "nvar": nvar,
        "vvar": vvar.clamp(min=1e-38).log(),
        "suy_ra_rho0": 0.5 * d2.clamp(min=1e-38).log(),
        "suy_ra_rho1": 0.5 * (d2 + vvar).clamp(min=1e-38).log(),
    }
    A = {}
    for ten_r, rr in (("r", r), ("r_m", r_m), ("r_v", r_v)):
        for ten_x, xx in du_doan.items():
            A[f"{ten_r}~{ten_x}"] = _nanmean([_spearman(rr[h][bien[h]], xx[h][bien[h]]) for h in range(H)])
    A["so_cum_bien_tb"] = bien.float().sum(-1).mean().item()

    # ---------------- B. gamma_first theo tung head ----------------------------
    Sx = torch.exp(lc - lc.masked_fill(~valid, -1e30).max(-1, keepdim=True).values)
    vao = (take0 > 0) & valid
    ra = (take0 == 0) & valid
    gf = []
    for h in range(H):
        Si, si = Sx[h][vao[h]], nvar[h][vao[h]]
        Sj, sj = Sx[h][ra[h]], nvar[h][ra[h]]
        if Si.numel() == 0 or Sj.numel() == 0:
            gf.append(float("inf"))
            continue
        num = Si.unsqueeze(1) - Sj.unsqueeze(0)                      # >= 0
        den = Sj.unsqueeze(0) * sj.unsqueeze(0) - Si.unsqueeze(1) * si.unsqueeze(1)
        g = torch.where(den > 0, num / den.clamp(min=1e-38), torch.full_like(num, float("inf")))
        gf.append(g.min().item())
    gft = torch.tensor(gf)
    B = {f"gamma_first_q{int(qq*100)}": torch.quantile(gft[torch.isfinite(gft)], qq).item()
         if torch.isfinite(gft).any() else float("inf") for qq in (0.1, 0.25, 0.5, 0.75, 0.9)}
    B["ty_le_head_khong_bao_gio_doi"] = (~torch.isfinite(gft)).float().mean().item()

    # ---------------- C. luoi gamma va he so suy ra ----------------------------
    Cg = {"e0": e0.mean().item(), "mass0": mass0.mean().item()}
    bien_the = {f"g={g:g}": lc + torch.log1p(g * nvar) for g in GAMMAS}
    for rho in RHOS:
        bien_the[f"suy_ra_rho={rho:g}"] = lc + 0.5 * (d2 + rho * vvar).clamp(min=1e-38).log()
    for ten, sc in bien_the.items():
        keep, _ = _chon_budget(sc, cnt, labels, rank_tok, budget)
        eg = sai_so(dau_ra(keep))
        doi = (keep ^ keep0).float().sum(-1) / N
        Cg[ten] = {
            "token_doi_pct": 100 * doi.mean().item(),
            "head_co_doi_pct": 100 * (doi > 0).float().mean().item(),
            "d_mass_x1e3": 1e3 * ((pi * keep).sum(-1) - mass0).mean().item(),
            "d_e_x1e3": 1e3 * (eg - e0).mean().item(),
            "ty_le_thang_pct": 100 * ((eg < e0) & (doi > 0)).float().sum().item()
                               / max((doi > 0).float().sum().item(), 1),
        }
    return {"A": A, "B": B, "C": Cg}


# --------------------------------------------------------------------- ghi file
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


# --------------------------------------------------------------------- tong hop
def _gop(dong_list):
    """Trung binh moi so trong A/B/C qua cac dong."""
    acc = defaultdict(list)
    for d in dong_list:
        for phan in ("A", "B"):
            for k, v in d[phan].items():
                acc[f"{phan}.{k}"].append(v)
        for k, v in d["C"].items():
            if isinstance(v, dict):
                for k2, v2 in v.items():
                    acc[f"C.{k}.{k2}"].append(v2)
            else:
                acc[f"C.{k}"].append(v)
    return {k: _nanmean(v) for k, v in acc.items()}


def tong_hop(duong_dan):
    rows = [json.loads(l) for l in open(duong_dan, encoding="utf-8") if l.strip()]
    nhom = defaultdict(list)
    for r in rows:
        m = r["meta"]
        lg = "L0-1" if int(m.get("layer", 99)) <= 1 else "L2-31"
        nhom[(m.get("tap", "?"), m.get("p", "?"), "tat_ca")].append(r)
        nhom[(m.get("tap", "?"), m.get("p", "?"), lg)].append(r)
    for key in sorted(nhom, key=str):
        g = _gop(nhom[key])
        print(f"\n=== tap={key[0]}  p={key[1]}  layer={key[2]}  (n={len(nhom[key])})")
        print("  A. Spearman tren cum ranh gioi (>0: boost dung huong)")
        for ten_r in ("r", "r_m", "r_v"):
            print(f"     {ten_r:<4}" + "".join(
                f"  {x}={g.get(f'A.{ten_r}~{x}', float('nan')):+.3f}"
                for x in ("nvar", "vvar", "suy_ra_rho0", "suy_ra_rho1")))
        print(f"     so cum bien / head: {g.get('A.so_cum_bien_tb', float('nan')):.1f}")
        print("  B. gamma_first (trung vi theo head): "
              + "  ".join(f"q{q}={g.get(f'B.gamma_first_q{q}', float('nan')):.3g}"
                          for q in (10, 25, 50, 75, 90))
              + f"  | head khong bao gio doi: {100*g.get('B.ty_le_head_khong_bao_gio_doi', 0):.1f}%")
        print(f"  C. e0={g.get('C.e0', float('nan')):.4f}  mass0={g.get('C.mass0', float('nan')):.4f}")
        ten_bt = [f"g={x:g}" for x in GAMMAS] + [f"suy_ra_rho={x:g}" for x in RHOS]
        print(f"     {'bien the':<16}{'token doi%':>11}{'head doi%':>10}{'dmass e-3':>11}{'de e-3':>9}{'thang%':>8}")
        for t in ten_bt:
            print(f"     {t:<16}"
                  f"{g.get(f'C.{t}.token_doi_pct', float('nan')):>11.3f}"
                  f"{g.get(f'C.{t}.head_co_doi_pct', float('nan')):>10.1f}"
                  f"{g.get(f'C.{t}.d_mass_x1e3', float('nan')):>+11.3f}"
                  f"{g.get(f'C.{t}.d_e_x1e3', float('nan')):>+9.3f}"
                  f"{g.get(f'C.{t}.ty_le_thang_pct', float('nan')):>8.1f}")


def tu_kiem_tra():
    torch.manual_seed(0)
    H, N, D, Kc, M = 4, 1500, 64, 75, 120
    labels = torch.randint(0, Kc, (H, N))
    cen = torch.randn(H, Kc, D)
    K = cen.gather(1, labels.unsqueeze(-1).expand(-1, -1, D)) + 0.5 * torch.randn(H, N, D)
    V = torch.randn(H, N, D) * (1 + torch.rand(H, Kc, 1)).gather(1, labels.unsqueeze(-1).expand(-1, -1, 1))
    mu = torch.zeros(H, Kc, D).scatter_add_(1, labels.unsqueeze(-1).expand(-1, -1, D), V)
    cnt = torch.zeros(H, Kc).scatter_add_(1, labels, torch.ones(H, N)).clamp(min=1)
    mu = mu / cnt.unsqueeze(-1)
    vv = torch.zeros(H, Kc).scatter_add_(1, labels, (V - mu.gather(1, labels.unsqueeze(-1).expand(-1, -1, D))).pow(2).sum(-1)) / cnt
    nv = (vv - vv.min(-1, keepdim=True).values) / (vv.max(-1, keepdim=True).values - vv.min(-1, keepdim=True).values)
    kq = phan_tich(torch.randn(H, D) * 2, K, V, labels, nv, vv, keep_ratio=0.1, obs_len=100,
                   K_luon=torch.randn(H, M, D), V_luon=torch.randn(H, M, D))
    print(json.dumps(kq, indent=1)[:2500])
    print("OK")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "tu_kiem_tra":
        tu_kiem_tra()
    elif len(sys.argv) >= 3 and sys.argv[1] == "tong_hop":
        tong_hop(sys.argv[2])
    else:
        print(__doc__)
