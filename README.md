# Joint KVCluster: Clustering Keys and Values for Query-Aware KV Cache Retrieval

Code for the paper

> **Clustering Keys and Values for Query-Aware KV Cache Retrieval in LLM Inference**
> Hong Duc Dang, Trung Tin Nguyen, Ly Vu.
> Institute of Information and Communication Technology, Le Quy Don Technical University, Hanoi.
> WCCCT 2027.

Cluster-based KV cache retrieval (Squeezed Attention, ClusterKV) groups the cached prefix tokens
by their **Key** vectors and, at each decoding step, reads only the clusters that best match the
query. **Joint KVCluster** clusters the tokens in a joint **Key–Value** space instead:

```
Z_i = Normalize([ K_i/||K_i|| ; β · V_i/||V_i|| ])
```

A single weight `β` sets the Value share of the clustering similarity (`β²/(1+β²)`); `β = 0`
recovers Squeezed Attention exactly. Only the offline clustering changes. The retrieval score,
the calibrated threshold and the attention computation are those of Squeezed Attention.

The folder `value_aware_squeezed_project/scripts/` holds the scripts that produce every number
in the paper: running all methods, choosing `β` on held-out validation data, the statistics, the
mechanism analysis and the runtime table.

---

## 1. Hardware and setting used in the paper

| Item | Value |
|---|---|
| GPU | 1 × NVIDIA Quadro RTX 5000, **16 GB VRAM** (Turing, sm_75) |
| Model | LLaMA-2-7B-32K, 4-bit **AWQ** |
| Attention | **eager** (FlashAttention-2 is not supported on this GPU) |
| Input length | prompts truncated in the middle to **5,000 tokens** |
| Output length | greedy decoding, at most 128 new tokens (64 for MultiFieldQA-en) |
| Datasets | LongBench Qasper, NarrativeQA, MultiFieldQA-en (+ held-out validation sets) |
| Clusters | `M = ⌊0.05 (N − w)⌋` clusters, observation window `w = 100` |
| Compression targets | `p ∈ {70, 80, 90}%`, plus one extra check at `p = 95%` |
| Seeds | 3 K-means seeds (0, 1, 2) |

### Why 5,000 tokens

The original Squeezed Attention setting uses inputs of more than 31K tokens. At that length the
KV cache of a 7B model does not fit in 16 GB, so all methods (including the uncompressed All-KV
baseline) use the same 5,000-token limit.

The limit is read from **`SqueezedAttention-main/LongBench/config/model2maxlen.json`** by both
the offline clustering and the prediction step:

```json
"LLaMA-2-7B-32K": 5000,
```

On a GPU with more memory, set it back to `31500` to match the original Squeezed Attention setting.
Clustering and prediction must use the same value. If you change it, delete the old
`Clusters-*` folders so the clusters are rebuilt.

---

## 2. Folder layout

The scripts find the repository folders from their own location, as long as the layout is:

```
<root>/
├── SqueezedAttention-main/                 # REPO: fork of Squeezed Attention
│   ├── transformers/src/                   #   patched transformers (modeling_llama.py)
│   ├── offline_clustering.py               #   Key-only clustering (Squeezed / ClusterKV)
│   ├── run_offline_clustering.sh           #   runner for All-KV / Squeezed / ClusterKV
│   └── LongBench/                          #   pred.py, eval.py, config/, data_val/, outputs
└── value_aware_squeezed_project/           # VA_PROJECT
    ├── value_aware/                        #   joint K–V clustering library
    ├── patches/offline_clustering_value_aware.py
    └── scripts/                            #   run all commands from here
```

The model is read from `$HOME/models/LLaMA-2-7B-32K-AWQ`. Every default can be overridden with an
environment variable:

| Variable | Default | Meaning |
|---|---|---|
| `REPO` | `<root>/SqueezedAttention-main` | Squeezed Attention fork |
| `VA_PROJECT` | `<root>/value_aware_squeezed_project` | this project |
| `AWQ_MODEL_PATH` | `$HOME/models/LLaMA-2-7B-32K-AWQ` | 4-bit AWQ checkpoint |

```bash
AWQ_MODEL_PATH=/data/models/llama2-7b-32k-awq bash chay_toan_bo_valid_test.sh
```

---

## 3. Installation

```bash
conda create -n jkv python=3.10 -y && conda activate jkv
pip install torch                       # a CUDA build matching your driver
pip install -r value_aware_squeezed_project/requirements.txt
pip install autoawq "huggingface-hub==0.25.0" "datasets<4.0" numpy openpyxl
```

- `huggingface-hub==0.25.0`: the patched transformers 4.40 in `REPO/transformers/src` does not
  import with `huggingface-hub ≥ 1.0`.
- `datasets<4.0`: LongBench loads its data with a dataset script, which `datasets 4.x` removed.
- The scripts put `VA_PROJECT`, `REPO/transformers/src` and `REPO` on `PYTHONPATH` themselves.
  Do **not** `pip install transformers` over the patched copy.

### Model files

You need the original LLaMA-2-7B-32K and a 4-bit AWQ version of it.

```bash
huggingface-cli download togethercomputer/LLaMA-2-7B-32K --local-dir $HOME/models/LLaMA-2-7B-32K
cd SqueezedAttention-main
FP16_MODEL_PATH=$HOME/models/LLaMA-2-7B-32K \
AWQ_MODEL_PATH=$HOME/models/LLaMA-2-7B-32K-AWQ \
  python awq_quantize_llama2_32k.py
```

`awq_quantization_colab.py` does the same job on a Colab GPU. The two scripts can use different
calibration lengths, so their weights are not guaranteed to match.

After quantization, both scripts copy `rope_scaling` and the tokenizer files from the original model
into the AWQ folder. Without that step, a checkpoint made with a recent `transformers` release either
fails to load in the patched 4.40 copy or loses its RoPE scaling without any warning.

Then open `SqueezedAttention-main/LongBench/config/model2path.json` and point `LLaMA-2-7B-32K` at
the folder of the original model. The config and tokenizer are read from there; the weights come from
`AWQ_MODEL_PATH`.

### Quick check (a few minutes)

```bash
cd value_aware_squeezed_project/scripts
SQ_LIMIT=2 SQ_SELECT_MODE=threshold BETA=0.3 GAMMA=0 \
  SQ_DATASETS="qasper" SQ_PERCENTILES="0.7" bash run_joint_kvcluster.sh
```

`SQ_LIMIT=2` clusters and answers only the first 2 questions and writes into separate `-lim2`
folders, so it never mixes with real results.

---

## 4. Reproducing the paper

All commands run from `value_aware_squeezed_project/scripts/`. GPU runs are long, so run them in
`tmux`. The runners count the answers in each result file, skip the complete ones and redo any file
that was cut off, so you can stop and restart at any time.

### Step 1. Validation sets (Sec. IV, no GPU)

```bash
python3 tao_tap_valid.py --kiem_tra   # preview
python3 tao_tap_valid.py              # build qasper_val, narrativeqa_val
```

- `qasper_val`, `narrativeqa_val`: 200 questions each from the official validation splits,
  documents that overlap the LongBench test sets removed. Written to `LongBench/data_val/`.
- `multifieldqa_en`: no validation split. `tach_mfqa.py` splits its 150 questions once, at random,
  into 50 for validation (`multifieldqa_en_val`) and 100 for testing (`multifieldqa_en_test`).
  It is called automatically in Step 2.

### Step 2. All methods, 3 seeds, validation + test (Tables I and II)

```bash
KIEM_TRA=1 bash chay_toan_bo_valid_test.sh                    # count what is missing, no GPU
bash chay_toan_bo_valid_test.sh 2>&1 | tee chay_toan_bo.log  # run everything
```

Stages (choose with `GIAI_DOAN="..."`):

| Stage | What it does |
|---|---|
| `chuan_bi` | validation sets and LongBench config |
| `goc` | All-KV, Squeezed Attention (threshold rule), ClusterKV (budget rule) |
| `jkv` | Joint KVCluster on the grid `BETAS`, both rules (`run_joint_kvcluster.sh`) |
| `tong_hop` | choose `β` on validation, report on test, paired bootstrap (no GPU) |

The default grid is `BETAS="0.05 0.1 0.2 0.3 0.5 1.0 1.2"`, `MODES="threshold budget"`.
To run only the configurations in Table II (threshold rule):

```bash
MODES=threshold BETAS="0.05 0.3 1.2" bash chay_toan_bo_valid_test.sh
```

Tables I and II and the pooled gains, from existing predictions (no GPU):

```bash
python3 tach_mfqa.py
python3 bang_chinh.py --beta 0.3 --betas "0.05 0.3 1.2"
```

Analysis only, from existing predictions:

```bash
GIAI_DOAN="tong_hop" bash chay_toan_bo_valid_test.sh
```

Results go to `scripts/ket_qua_cuoi/`:

| File | Content |
|---|---|
| `heldout_val.*` | `β` chosen per setting on validation, test F1, paired bootstrap 95% CI (supplementary) |
| `heldout_chia.*` | check: choose on 30% of test questions, report on 70% (20 splits) |
| `xep_hang_VALID.xlsx`, `xep_hang_TEST.xlsx` | every configuration, mean ± std over seeds, wins vs. baseline |
| `ket_qua_valid_test.xlsx` | per-run scores |
| `kept_pc.*` | fraction of tokens actually kept, from `[SQDBG]` logs |

### Step 3. Equal-sparsity comparison with ClusterKV (Table IV) and measured sparsity (Sec. V-B)

```bash
bash chay_phan_bien.sh thu   # 2 questions, checks the pipeline and times one run
bash chay_phan_bien.sh C1    # β = 0.3 with the budget rule on the test sets, 3 seeds, p = 70/80/90%
bash chay_phan_bien.sh C2    # fraction of skipped tokens at p = 90% (first 40 questions, 1 seed)
bash chay_phan_bien.sh bang  # no GPU: Table IV (paired bootstrap) and kept% from the logs
```

Table IV compares `pred_E1_b0_g0_s*_bgt` (ClusterKV, β = 0) with `pred_E1_b0.3_g0_s*_bgt` in the
same code path. The skipped fraction is logged for the first layer only (`[SQDBG]`); read it with
`python3 kept_pc.py --logs <LongBench>/logs_E1 --ca_lim` (Joint KVCluster) and
`--logs <LongBench>/logs_SQ --ca_lim` (Squeezed Attention).

`bash chay_du.sh A` logs the same fraction at p = 70% and 80%, again on the first 40 questions with one
seed.

### Step 4. Within-cluster Value variance (Sec. V-B, "Effect on the clusters")

```bash
bash chay_phuong_sai.sh          # β = 0, 0.3, 1.2; first 20 documents per dataset; 1 seed
```

Clusters only (prefill + K-means, no generation), then `do_phuong_sai_cum.py` compares the
size-weighted within-cluster Value variance against Key-only clustering.

### Step 5. Answer self-repetition (Sec. V-B, no GPU)

```bash
python3 dem_lap.py --n 4 --seeds "0 1 2"
```

### Step 6. Runtime and memory (Table III)

```bash
bash chay_bang3.sh
```

1K-token context, batch size 1, 32 generated tokens, mean over 20 repetitions. The script
re-clusters both configurations at 1K tokens (to time the clustering), then measures All-KV,
Squeezed Attention and Joint KVCluster (`β = 0.3`), each in its own process. It is
self-contained: the Python code it needs is embedded at the end of the file and unpacked into
`ket_qua_bang3/_code/` at run time. Results go to `scripts/ket_qua_bang3/`
(`bang3_toc_do.json`, `bang3.tex`, `ket_qua_bang3.txt`). Settings (context length, number of
repetitions, `β`) are at the top of the file. Set `MAIN_TEX=path/to/main.tex` to fill Table III
in place.

### Step 7. Per-task β and p = 95% (Sec. V-B)

```bash
bash chay_phan_bien.sh betatask   # no GPU: choose β per dataset on validation, report on test
bash chay_phan_bien.sh kiem95     # no GPU: do the existing clusters contain the 0.95 threshold?
bash chay_phan_bien.sh P95        # ClusterKV, Squeezed Attention, Joint KVCluster; 3 seeds, test sets
bash chay_phan_bien.sh bang95     # no GPU: F1 table and kept% at p = 95%
```

If `kiem95` reports a missing threshold, run the `mv` commands it prints before starting `P95`.
Results go to `ket_qua_beta_task.txt` and `ket_qua_p95.txt`.

Neither experiment favours the method. Choosing `β` per dataset gives +0.33 F1 on test, less than the
+0.56 of a single `β = 0.3`. At p = 95%, Joint KVCluster is 0.23 F1 below Squeezed Attention (95%
interval [−1.24, +0.81]).

---

## 5. Running one configuration

```bash
# Joint KVCluster, β = 0.3, threshold rule, seed 0
SQ_SELECT_MODE=threshold BETA=0.3 GAMMA=0 SQ_SEED=0 \
  SQ_DATASETS="qasper narrativeqa" SQ_PERCENTILES="0.7 0.8 0.9" bash run_joint_kvcluster.sh

# Several seeds of the same configuration
SQ_SELECT_MODE=threshold ONLY=e1 SEEDS="0 1 2" BETAS="0.3" GAMMAS="0" \
  DATASETS="qasper" bash run_repeat.sh
```

| Variable | Values | Meaning |
|---|---|---|
| `BETA` | `0` … `1.2` | Value weight `β` (`0` = Squeezed Attention clusters) |
| `GAMMA` | `0` | not used in the paper; keep `0` |
| `SQ_SELECT_MODE` | `threshold` / `budget` | Squeezed Attention rule / ClusterKV rule |
| `SQ_PERCENTILES` | `"0.7 0.8 0.9"` | compression targets `p` |
| `SQ_SEED` | `0`, `1`, `2` | K-means seed |
| `SQ_DATASETS` | e.g. `"qasper_val narrativeqa"` | datasets |
| `SQ_LIMIT` | `0` (all) or `N` | test run on the first `N` questions |
| `SQ_DEBUG` | `1` / `0` | log the fraction of kept tokens (`[SQDBG]`) |

### Output folders

Inside `SqueezedAttention-main/`:

| Path | Method |
|---|---|
| `LongBench/pred_baseline/` | All-KV |
| `LongBench/pred_s<seed>_thr/` | Squeezed Attention |
| `LongBench/pred_s<seed>_bgt/` | ClusterKV |
| `LongBench/pred_E1_b<β>_g0_s<seed>_thr/` | Joint KVCluster (threshold rule) |
| `LongBench/pred_E1_b<β>_g0_s<seed>_bgt/` | joint clustering with the budget rule (Table IV) |
| `Clusters-E1-b<β>-g0-s<seed>/` | Joint KVCluster clusters |

The `E1` prefix in folder names is kept from the first experiments so that existing results stay
readable; it means Joint KVCluster. The `g0` part records `γ = 0`; every result in the paper uses it.

---

## 6. Scripts and the paper

| Paper item | Script(s) | GPU |
|---|---|---|
| Validation sets (Sec. IV) | `tao_tap_valid.py`, `tach_mfqa.py` | no |
| All runs, 3 seeds, validation + test | `chay_toan_bo_valid_test.sh` → `run_joint_kvcluster.sh`, `kiem_tra_du.py` | yes |
| Table I, Table II, pooled gains (+0.56 F1 [+0.05, +1.08] on test) | `bang_chinh.py` (uses `thong_ke.py`, `xuat_ket_qua.py`) | no |
| Measured sparsity (Sec. V-B) | `chay_du.sh A`, `chay_phan_bien.sh C2` → `run_repeat.sh`; `kept_pc.py` | yes |
| Table IV, equal sparsity vs. ClusterKV | `chay_phan_bien.sh C1` → `run_repeat.sh`; `bang_iso_budget.py` | yes |
| Within-cluster Value variance (Sec. V-B) | `chay_phuong_sai.sh` → `do_phuong_sai_cum.py` | yes |
| Answer self-repetition (Sec. V-B) | `dem_lap.py` | no |
| Per-task `β` (Sec. V-B) | `chay_phan_bien.sh betatask` → `bang_beta_task.py` | no |
| p = 95% (Sec. V-B) | `chay_phan_bien.sh P95`, `bang95` → `run_repeat.sh`, `bang_chinh.py` | yes |
| Table III, runtime and memory | `chay_bang3.sh` (self-contained) | yes |

---

## 7. Notes and limitations

- **No memory saving.** The prototype masks the skipped tokens in eager PyTorch and keeps the
  full KV cache resident. It reduces the KV entries read, not the memory footprint. Without a
  sparse kernel, both threshold methods decode about 1.5× slower than All-KV.
- **Threshold rule ≠ target sparsity.** Under the threshold rule, `p` only sets the quantile
  level `p/100` of `T_p`, so the fraction of skipped tokens varies from layer to layer and need
  not equal `p`. Use `SQ_DEBUG=1` and `kept_pc.py` to measure it (`SQ_DEBUG_LAYER=-1` logs every
  layer).
- **Determinism.** Decoding is greedy. The only source of randomness is the K-means
  initialization (`SQ_SEED`). K-means on GPU uses `scatter_add_`, so re-clustering with the same
  seed can differ slightly (≤ ~0.2 F1 observed).

---

## Citation

```bibtex
@inproceedings{dang2027jointkvcluster,
  title     = {Clustering Keys and Values for Query-Aware {KV} Cache Retrieval in {LLM} Inference},
  author    = {Dang, Hong Duc and Nguyen, Trung Tin and Vu, Ly},
  booktitle = {Proceedings of WCCCT 2027},
  year      = {2027}
}
```

## Code sources

`SqueezedAttention-main/` is a modified copy of
[Squeezed Attention](https://github.com/SqueezeAILab/SqueezedAttention) (Hooper et al., ACL 2025).
The evaluation code comes from [LongBench](https://github.com/THUDM/LongBench) (Bai et al., ACL 2024).
