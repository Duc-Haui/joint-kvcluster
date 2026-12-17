# Joint Key-Value clustering

This folder holds the clustering code and the experiment scripts of Joint KVCluster. Installation, the
commands for each table and the paper reference are in the [main README](../README.md).

## What changes compared with Squeezed Attention

Squeezed Attention groups the cached prefix tokens by their Keys. Two tokens with similar Keys can still
carry very different Values, and they are then kept or dropped together. Here the K-means step sees both:

```
Z_i = Normalize([ K_i/||K_i|| ; β · V_i/||V_i|| ])
```

The similarity between two tokens becomes a weighted average of their Key and Value cosine
similarities, with a Value share of `β²/(1+β²)`:

| `β` | Value share |
|---|---|
| 0 | 0%, same clusters as Squeezed Attention |
| 0.05 | 0.25% |
| 0.3 (used in the paper) | 8.3% |
| 1.2 | 59% |

The centroids are still the mean Keys of each cluster, so scoring, thresholds and attention stay as they
are in Squeezed Attention. Only the offline clustering is slower, by about 1.3× at a 1K-token
context.

## Files

| Path | Content |
|---|---|
| `value_aware/clustering.py` | K-means on the joint space, Key centroids, labels |
| `value_aware/threshold.py` | global thresholds from the calibration scores |
| `value_aware/retrieval.py` | small reference version of the lookup, used by the tests |
| `patches/offline_clustering_value_aware.py` | offline step for a full dataset; writes clusters that `pred.py` can read |
| `scripts/` | all experiment runners and statistics |
| `tests/test_all.py` | 15 unit tests, CPU only |

## Tests

From this folder, with the environment of the main README:

```bash
export PYTHONPATH="$PWD:$PWD/../SqueezedAttention-main"
python tests/test_all.py
```

The K-means routine is imported from the Squeezed Attention fork, which is why both folders must be on
`PYTHONPATH`. The tests use small random tensors and need neither a GPU nor the model.

## Using the clustering on its own

With the same `PYTHONPATH`:

```python
import torch
from value_aware import run_value_aware_clustering, run_value_aware_global_threshold

# one tensor per layer, shape (1, heads, tokens, head_dim)
keys    = [torch.randn(1, 4, 600, 32) for _ in range(2)]
values  = [torch.randn(1, 4, 600, 32) for _ in range(2)]
queries = [torch.randn(1, 4, 600, 32) for _ in range(2)]
cpu = torch.device("cpu")

key_centroids, _, labels, _, norm_var = run_value_aware_clustering(
    keys, values, num_clusters=25, observation_window=100, beta=0.3, device=cpu)

thresholds = run_value_aware_global_threshold(
    keys, queries, key_centroids, labels, norm_var,
    num_clusters=25, observation_window=100, gamma=0.0, device=cpu)

print(labels[0].shape)    # cluster index of each token before the observation window
print(thresholds[0.9])    # T_p for p = 90%
```

Pass `beta=0.3` and `gamma=0.0` explicitly, as above: the library defaults are different from the paper
setting. The experiment scripts already set both.

## Limits

The experiments cover one 7B model with 5K-token inputs. The prototype masks tokens in PyTorch and keeps
the whole cache on the GPU, so it saves no memory, and decoding is slower than with the full cache. The
gain over Squeezed Attention is small: +0.56 F1 pooled over 500 test questions, 95% interval
[+0.05, +1.08].
