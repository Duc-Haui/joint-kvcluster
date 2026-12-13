"""
Lay tensor that cho Buoc 1 va ghi ket_qua_buoc1.jsonl (dung do_tuong_quan_boost.py).

Dat file nay o thu muc SqueezedAttention-main/ (cung cho offline_clustering.py), chay tu do.
Quy trinh giong bai FJCAI:
  - nap model va cat prompt y het offline_clustering.py
  - buoc 0: forward toan bo prompt -> lay K, V tien to -> phan cum beta=0 (value_aware_kmeans,
    cung seed torch.manual_seed(seed*1000003 + dataidx) nhu offline_clustering.py)
  - sinh tham lam bang attention DAY DU; o moi buoc 1..steps, hook tung layer lay
    q cua token hien tai + toan bo K, V, roi goi phan_tich() cho moi muc ngan sach
  - chi do, KHONG anh huong qua trinh sinh

Vi du (AWQ, 20 tai lieu val dau tien, seed 0, giu 30% va 10%):
  python lay_tensor_buoc1.py LLaMA-2-7B-32K --dataset qasper_val --limit 20 --seed 0 \
      --keep 0.3 0.1 --load_awq --awq_model_path <duong_dan_awq> --out ket_qua_buoc1.jsonl
"""
import argparse
import json
import os
import sys
import types

import torch

# ---- giong offline_clustering.py: custom transformers + bo qua model thieu cua autoawq ----
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "transformers", "src")))


class DummyRMSNorm:
    pass


class DummyModule(types.ModuleType):
    __file__ = "<dummy>"
    __loader__ = None
    __spec__ = None

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return DummyRMSNorm


for _m in ["gemma2", "phi3", "qwen3", "qwen2_moe", "mamba", "jamba"]:
    sys.modules[f"transformers.models.{_m}.modeling_{_m}"] = DummyModule(f"transformers.models.{_m}.modeling_{_m}")
    sys.modules[f"transformers.models.{_m}"] = DummyModule(f"transformers.models.{_m}")

from transformers import AutoTokenizer, LlamaForCausalLM, LlamaConfig  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
LB = None
for p in (os.path.join(HERE, "value_aware_squeezed_project"),
          os.path.join(HERE, "value_aware_squeezed_project", "scripts"),
          os.path.abspath(os.path.join(HERE, "..", "value_aware_squeezed_project")),
          os.path.abspath(os.path.join(HERE, "..", "value_aware_squeezed_project", "scripts"))):
    if os.path.isdir(p):
        sys.path.append(p)

from utils.model_parse import parse_model, get_layers  # noqa: E402
from squeezedattention.utils import truncate_fn  # noqa: E402
from value_aware.clustering import run_value_aware_clustering  # noqa: E402
sys.path.insert(0, HERE)  # uu tien file cung thu muc
from vong2_phan_tich import BoGhi, phan_tich  # noqa: E402
import inspect  # noqa: E402
assert "chi_goc" in inspect.signature(phan_tich).parameters, "vong2_phan_tich.py la ban cu"


def tim_longbench(goi_y=None):
    """Tim thu muc LongBench/ (chua config/model2path.json) o cac cho hay gap."""
    ung_vien = [goi_y] if goi_y else []
    ung_vien += [os.path.join(HERE, "LongBench"), os.path.join(os.getcwd(), "LongBench"),
                 os.path.join(HERE, "..", "LongBench"),
                 os.path.join(HERE, "value_aware_squeezed_project", "LongBench"),
                 os.path.join(HERE, "..", "SqueezedAttention-main", "LongBench")]
    for c in ung_vien:
        if c and os.path.isfile(os.path.join(c, "config", "model2path.json")):
            return os.path.abspath(c)
    raise FileNotFoundError("Khong thay LongBench/config/model2path.json. Da thu:\n  "
                            + "\n  ".join(os.path.abspath(c) for c in ung_vien if c)
                            + "\nChay: find ~ -name model2path.json  roi truyen --longbench_dir <thu_muc_LongBench>")


def nap_model(args, DEV):
    model2path = json.load(open(os.path.join(LB, "config", "model2path.json")))
    model2maxlen = json.load(open(os.path.join(LB, "config", "model2maxlen.json")))
    model_path = model2path[args.model]
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    if args.load_awq:
        cfg = LlamaConfig.from_pretrained(args.awq_model_path)
        orig = LlamaConfig.from_pretrained(model_path)
        if hasattr(orig, "rope_scaling"):
            cfg.rope_scaling = orig.rope_scaling
        if hasattr(orig, "max_position_embeddings"):
            cfg.max_position_embeddings = orig.max_position_embeddings
        cfg.return_qkv_states = True
        cfg._flash_attn_2_enabled = False
        cfg._attn_implementation = "sdpa"
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(
            args.awq_model_path, config=cfg, torch_dtype=torch.float16,
            device_map={"": DEV}, low_cpu_mem_usage=True)
    else:
        cfg = LlamaConfig.from_pretrained(model_path)
        cfg.return_qkv_states = True
        cfg._flash_attn_2_enabled = False
        cfg._attn_implementation = "sdpa"
        model = LlamaForCausalLM.from_pretrained(
            model_path, config=cfg, torch_dtype=torch.float16, device_map={"": DEV})
    model.eval()
    return model, tok, model2maxlen[args.model]


def nap_du_lieu(dataset):
    from datasets import load_dataset
    if dataset.endswith("_val"):
        f = os.path.join(LB, "data_val", dataset + ".jsonl")
        return load_dataset("json", data_files=f, split="train")
    return load_dataset("THUDM/LongBench", dataset, split="test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--keep", type=float, nargs="+", default=[0.3, 0.2, 0.1],
                    help="ty le giu (1-p): 0.3 0.2 0.1 = p 70/80/90%%")
    ap.add_argument("--keep_deep", type=float, nargs="*", default=[],
                    help="ngan sach L2+ cho moc dense L0-1 cung tong ngan sach; 32 layer: 0.2533 (ung 0.3), 0.04 (ung 0.1)")
    ap.add_argument("--steps", type=int, default=8, help="so buoc giai ma duoc do (sau token dau)")
    ap.add_argument("--percent_clusters", type=float, default=5)
    ap.add_argument("--observation_window", type=int, default=100)
    ap.add_argument("--layers", type=str, default="all", help="'all' hoac vd '0,1,2,15,31'")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--load_awq", action="store_true")
    ap.add_argument("--awq_model_path", type=str, default=None)
    ap.add_argument("--out", type=str, default="ket_qua_buoc1.jsonl")
    ap.add_argument("--longbench_dir", type=str, default=None,
                    help="thu muc LongBench/ (chua config/ va data_val/); mac dinh tu tim")
    args = ap.parse_args()
    global LB
    LB = tim_longbench(args.longbench_dir)
    print(f"[LongBench] {LB}", flush=True)

    DEV = torch.device(f"cuda:{args.device}")
    model, tok, max_length = nap_model(args, DEV)
    layers = get_layers(model, parse_model(model))
    chon_layer = set(range(len(layers))) if args.layers == "all" else {int(x) for x in args.layers.split(",")}

    ds_name = args.dataset
    base = ds_name[:-4] if ds_name.endswith("_val") else ds_name
    d2p = json.load(open(os.path.join(LB, "config", "dataset2prompt.json")))
    fmt = d2p[ds_name] if ds_name in d2p else d2p[base]
    fmt_only = d2p[ds_name + "_prompt"] if ds_name + "_prompt" in d2p else d2p[base + "_prompt"]
    data = nap_du_lieu(ds_name)
    obs = args.observation_window
    ghi = BoGhi(args.out)

    # trang thai dung chung cho hook
    st = {"pha": None, "K": {}, "V": {}, "labels": None, "nvar": None, "vvar": None,
          "sp": 0, "doc": 0, "buoc": 0}

    def tao_hook(li):
        def hook(module, inp, out):
            _, qkv, _ = out
            if qkv is None:
                return
            q, k, v = qkv                                      # (1, H, L, D), sau RoPE
            if st["pha"] == "phan_cum":
                st["K"][li] = k[:, :, :st["sp"]].detach()
                st["V"][li] = v[:, :, :st["sp"]].detach()
            elif st["pha"] == "do" and li in chon_layer:
                n_cum = st["sp"] - obs
                chung = dict(q=q[0, :, -1], K=k[0, :, :n_cum], V=v[0, :, :n_cum],
                             labels=st["labels"][li].squeeze(0),
                             nvar=st["nvar"][li].squeeze(0), vvar=st["vvar"][li].squeeze(0),
                             obs_len=obs, K_luon=k[0, :, n_cum:], V_luon=v[0, :, n_cum:])
                # moc "dense L0-1 cung tong ngan sach": chi can e0 cua L2+ o ngan sach nho hon
                if li >= 2:
                    for kd in args.keep_deep:
                        ghi.them(meta=dict(tap=ds_name, keep=kd, layer=li, buoc=st["buoc"],
                                           tai_lieu=st["doc"], seed=args.seed),
                                 keep_ratio=kd, chi_goc=True, **chung)
                for kr in args.keep:
                    ghi.them(
                        meta=dict(tap=ds_name, keep=kr, p=round(1 - kr, 2), layer=li, buoc=st["buoc"],
                                  tai_lieu=st["doc"], seed=args.seed),
                        q=q[0, :, -1], K=k[0, :, :n_cum], V=v[0, :, :n_cum],
                        labels=st["labels"][li].squeeze(0),
                        nvar=st["nvar"][li].squeeze(0), vvar=st["vvar"][li].squeeze(0),
                        keep_ratio=kr, obs_len=obs,
                        K_luon=k[0, :, n_cum:], V_luon=v[0, :, n_cum:])
        return hook

    for i, lyr in enumerate(layers):
        lyr.self_attn.register_forward_hook(tao_hook(i))

    for di, d in enumerate(data):
        if args.limit > 0 and di >= args.limit:
            break
        prompt, sp_len = truncate_fn(fmt.format(**d), fmt_only.format(**d), tok, max_length, ds_name, DEV)
        ids = tok(prompt, truncation=False, return_tensors="pt").input_ids.to(DEV)
        st.update(sp=sp_len, doc=di, K={}, V={})
        print(f"[doc {di}] len={ids.shape[1]} prefix={sp_len}", flush=True)

        # buoc 0: forward day du, lay K/V tien to, phan cum beta = 0
        with torch.no_grad():
            st["pha"] = "phan_cum"
            logits = model(ids, use_cache=False).logits
        n_clusters = max(int(args.percent_clusters / 100.0 * (sp_len - obs)), 1)
        torch.manual_seed(args.seed * 1000003 + di)            # giong offline_clustering.py
        L = len(layers)
        _, _, lbl, vvar, nvar = run_value_aware_clustering(
            [st["K"][i] for i in range(L)], [st["V"][i] for i in range(L)],
            num_clusters=n_clusters, observation_window=obs, alpha=1.0, beta=0.0, device=DEV)
        st.update(labels=lbl, vvar=vvar, nvar=nvar, K={}, V={})
        torch.cuda.empty_cache()

        # sinh tham lam bang attention day du, do o moi buoc 1..steps
        nxt = logits[0, -1].argmax().view(1, 1)
        for t in range(1, args.steps + 1):
            ids = torch.cat([ids, nxt], dim=1)
            st.update(pha="do", buoc=t)
            with torch.no_grad():
                logits = model(ids, use_cache=False).logits
            nxt = logits[0, -1].argmax().view(1, 1)
            del logits
            torch.cuda.empty_cache()
        st["pha"] = None
    ghi.dong()
    print(f"Xong. Tong hop: python vong2_phan_tich.py tong_hop {args.out}")


if __name__ == "__main__":
    main()
