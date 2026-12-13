# So với Full KV — tập test, γ = 4, seed 0 1 2

- Full KV: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_baseline/LLaMA-2-7B-32K_baseline`
- SQ (γ=0) seed 0: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s0_bgt`
- SQ (γ=0) seed 1: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s1_bgt`
- SQ (γ=0) seed 2: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s2_bgt`
- γ=4: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g4_s<seed>_bgt_gl0-1`

## 1. F1 chuẩn LongBench (không cắt), TB các seed

| Tập | Nén | Full KV | SQ | γ=4 | SQ − Full | γ − Full | SQ giữ | γ giữ |
|---|---|---|---|---|---|---|---|---|
| qasper | 70% | 12.69 | 12.17 | 11.77 | -0.52 | -0.92 | 96% | 93% |
| qasper | 80% | 12.69 | 12.81 | 11.97 | +0.12 | -0.72 | 101% | 94% |
| qasper | 90% | 12.69 | 12.53 | 11.92 | -0.17 | -0.77 | 99% | 94% |
| narrativeqa | 70% | 14.01 | 13.15 | 12.90 | -0.86 | -1.11 | 94% | 92% |
| narrativeqa | 80% | 14.01 | 13.36 | 13.52 | -0.65 | -0.49 | 95% | 96% |
| narrativeqa | 90% | 14.01 | 13.58 | 14.29 | -0.43 | +0.27 | 97% | 102% |
| multifieldqa_en_test | 70% | 33.81 | 20.25 | 21.50 | -13.56 | -12.31 | 60% | 64% |
| multifieldqa_en_test | 80% | 33.81 | 19.21 | 19.93 | -14.60 | -13.89 | 57% | 59% |
| multifieldqa_en_test | 90% | 33.81 | 17.90 | 19.15 | -15.92 | -14.66 | 53% | 57% |
| **TB 9 ô** | | 20.17 | 15.00 | 15.22 | -5.18 | -4.96 | 74% | 75% |

## 2. Độ giống Full KV (F1 với câu trả lời Full KV, cả hai cắt `bo_bia`)

| Tập | Nén | SQ giống Full | γ=4 giống Full | Δ (γ − SQ) | CI 95% |
|---|---|---|---|---|---|
| qasper | 70% | 50.9 | 58.9 | +7.98 | [+5.79; +10.23] |
| qasper | 80% | 45.0 | 47.6 | +2.63 | [+0.57; +4.67] |
| qasper | 90% | 46.3 | 49.7 | +3.40 | [+1.19; +5.81] |
| narrativeqa | 70% | 65.5 | 74.0 | +8.51 | [+6.09; +10.95] |
| narrativeqa | 80% | 61.2 | 64.2 | +3.00 | [+1.19; +4.74] |
| narrativeqa | 90% | 57.9 | 60.8 | +2.90 | [+1.31; +4.65] |
| multifieldqa_en_test | 70% | 47.6 | 55.6 | +7.94 | [+4.55; +11.42] |
| multifieldqa_en_test | 80% | 43.1 | 46.6 | +3.52 | [-0.19; +7.37] |
| multifieldqa_en_test | 90% | 41.9 | 44.5 | +2.63 | [-0.40; +5.73] |
| **TB 9 ô** | | | | **+4.72** | [+3.81; +5.56] |

Dương = câu trả lời của γ giống câu trả lời của Full KV hơn SQ.

## 3. Các câu tạo ra mức chênh `bo_bia` (γ − SQ)

Tổng 1500 câu-ô: 392 câu γ tốt hơn, 300 câu γ kém hơn, 808 câu bằng nhau. Câu trả lời in ra là seed 0 (đã cắt); Δ là TB các seed.

### γ tốt hơn nhiều nhất (20 câu)

### multifieldqa_en_test 70% — câu #28 — Δ bo_bia TB 3 seed: +68.4
- **Đáp án:** Environmental fluctuation and uncertainty control the reliance of artificial organisms on plasticity.
- **Full KV** (40): environmental variability and uncertainty
- **SQ, seed 0** (16): environmental variability to adapt to their environment and the task they are trying to solve
- **γ=4, seed 0** (91): environmental variability and uncertainty control the reliance of artificial organisms on plasticity.

### qasper 70% — câu #162 — Δ bo_bia TB 3 seed: +66.7
- **Đáp án:** Unanswerable |  Paraphrase Database (PPDB) ,  book corpus | Unanswerable
- **Full KV** (100): unanswerable
- **SQ, seed 0** (100): unanswerable
- **γ=4, seed 0** (100): unanswerable

### qasper 90% — câu #162 — Δ bo_bia TB 3 seed: +66.7
- **Đáp án:** Unanswerable |  Paraphrase Database (PPDB) ,  book corpus | Unanswerable
- **Full KV** (100): unanswerable
- **SQ, seed 0** (0): unlabeled data from Twitter
- **γ=4, seed 0** (100): unanswerable

### narrativeqa 70% — câu #100 — Δ bo_bia TB 3 seed: +66.7
- **Đáp án:** Ruth Honeywill
- **Full KV** (67): RUTH
- **SQ, seed 0** (0): RUTHis wife
- **γ=4, seed 0** (67): RUTH

### multifieldqa_en_test 70% — câu #36 — Δ bo_bia TB 3 seed: +60.3
- **Đáp án:** Long Term Capital Management (LTCM).
- **Full KV** (89): Long Term Capital Management
- **SQ, seed 0** (29): Long Terms
- **γ=4, seed 0** (89): Long Term Capital Management

### narrativeqa 90% — câu #92 — Δ bo_bia TB 3 seed: +57.1
- **Đáp án:** It's her son
- **Full KV** (57): He is her son.
- **SQ, seed 0** (0): He is a very cute
- **γ=4, seed 0** (57): He is her son.

### qasper 80% — câu #25 — Δ bo_bia TB 3 seed: +50.0
- **Đáp án:** Unanswerable
- **Full KV** (100): unanswerable
- **SQ, seed 0** (50): unanswerable to be
- **γ=4, seed 0** (100): unanswerable

### multifieldqa_en_test 90% — câu #54 — Δ bo_bia TB 3 seed: +49.0
- **Đáp án:** This research paper proposed an approach based on approximating the posterior distribution with an isotropic Gaussian distribution.
- **Full KV** (42): Approximating the posterior distribution $p({\bf w}_k|y_{1:k})$, in general a multivariate Gaussian distribution with a full covariance matrix, by an isotropic spherical Gaussian distribution 
- **SQ, seed 0** (0): Approximilar
- **γ=4, seed 0** (55): Approximating the posterior distribution by an isotropic spherical Gaussian distribution.

### qasper 70% — câu #166 — Δ bo_bia TB 3 seed: +47.6
- **Đáp án:** using the machine translation platform Apertium  | machine translation platform Apertium BIBREF5
- **Full KV** (71): The training data was translated using the machine translation platform Apertium.
- **SQ, seed 0** (71): The training data was translated using the machine translation platform Apertium
- **γ=4, seed 0** (71): The training data was translated using the machine translation platform Apertium.

### qasper 80% — câu #155 — Δ bo_bia TB 3 seed: +41.9
- **Đáp án:** A semi-character based RNN (ScRNN) treats the first and last characters individually, and is agnostic to the ordering of the internal characters | processes a sentence of words with misspelled characters, predicting the  …
- **Full KV** (25): A semicharacter architecture is a word recognition model that predicts the correct word given a sequence of characters.
- **SQ, seed 0** (0): A semichar architecture
- **γ=4, seed 0** (13): A semicharacter architecture is a word recognition model that is trained on a large unlabeled corpus.

### multifieldqa_en_test 80% — câu #36 — Δ bo_bia TB 3 seed: +40.2
- **Đáp án:** Long Term Capital Management (LTCM).
- **Full KV** (89): Long Term Capital Management
- **SQ, seed 0** (29): Long Terms
- **γ=4, seed 0** (89): Long Term Capital Management

### narrativeqa 70% — câu #92 — Δ bo_bia TB 3 seed: +38.1
- **Đáp án:** It's her son
- **Full KV** (57): He is her son.
- **SQ, seed 0** (0): He is a very cute nine-month old boy
- **γ=4, seed 0** (57): He is her son

### qasper 70% — câu #8 — Δ bo_bia TB 3 seed: +37.1
- **Đáp án:** GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **Full KV** (79): It is evident from Table TABREF17 that GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **SQ, seed 0** (6): It is a variant of max margin objective based on the asymmetric KL divergence energy function to capture textual entailment.
- **γ=4, seed 0** (29): It is better than w2g and w2gm approaches.

### narrativeqa 80% — câu #136 — Δ bo_bia TB 3 seed: +36.4
- **Đáp án:** Pierre Grassou.
- **Full KV** (100): Pierre Grassou
- **SQ, seed 0** (50): Pierre Grasson
- **γ=4, seed 0** (100): Pierre Grassou

### qasper 70% — câu #108 — Δ bo_bia TB 3 seed: +35.8
- **Đáp án:** Affective Text, Fairy Tales, ISEAR |  Affective Text dataset, Fairy Tales dataset, ISEAR dataset
- **Full KV** (94): The Affective Text dataset, the Fairy Tales dataset, and the ISEAR dataset.
- **SQ, seed 0** (73): The Affective, the Fairy Tales, and the ISEAR datasets.
- **γ=4, seed 0** (94): The Affective Text dataset, the Fairy Tales dataset, and the ISEAR dataset.

### qasper 90% — câu #151 — Δ bo_bia TB 3 seed: +35.5
- **Đáp án:** One can think $(1-p_{i1})$ as a weight associated with each example, which changes as training proceeds. The intuition of changing $p_{i1}$ to $(1-p_{i1}) p_{i1}$ is to push down the weight of easy examples. For easy exa …
- **Full KV** (95): The proposed method associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds.
- **SQ, seed 0** (19): The proposed method is to make the model attentend to the training examples with the model to be more difficult to learn.
- **γ=4, seed 0** (65): The proposed a dynamic weight adjusting strategy, which associates each training example with a weight in proportion to $(1-p)

### narrativeqa 70% — câu #156 — Δ bo_bia TB 3 seed: +33.3
- **Đáp án:** Apis
- **Full KV** (100): Apis
- **SQ, seed 0** (100): Apis
- **γ=4, seed 0** (100): Apis

### narrativeqa 90% — câu #87 — Δ bo_bia TB 3 seed: +33.3
- **Đáp án:** Dana
- **Full KV** (67): Dana Barrett
- **SQ, seed 0** (0): DANSWEN
- **γ=4, seed 0** (100): Dana

### narrativeqa 70% — câu #6 — Δ bo_bia TB 3 seed: +33.3
- **Đáp án:** Lisa, the blacksmith's wife.
- **Full KV** (33): With the knight's wife.
- **SQ, seed 0** (0): With the knight
- **γ=4, seed 0** (33): With the knight's wife.

### narrativeqa 80% — câu #15 — Δ bo_bia TB 3 seed: +32.5
- **Đáp án:** The slime gets into Dana's apartment from the bathtub.
- **Full KV** (63): The slime gets into Dana's apartment when the baby buggy rolls away from her.
- **SQ, seed 0** (25): The slime
- **γ=4, seed 0** (56): The slime gets into Dana's apartment when she is chasing the baby buggy.

### γ kém hơn nhiều nhất (10 câu)

### qasper 90% — câu #92 — Δ bo_bia TB 3 seed: -32.8
- **Đáp án:** Yes | Yes
- **Full KV** (100): yes
- **SQ, seed 0** (100): yes
- **γ=4, seed 0** (2): yes no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no no  …

### narrativeqa 70% — câu #0 — Δ bo_bia TB 3 seed: -29.0
- **Đáp án:** He is a guest in the home of the Mulvilles.
- **Full KV** (67): He is an inmate of the Mulvilles.
- **SQ, seed 0** (40): He is an inmate
- **γ=4, seed 0** (10): He is an inmate and doesn't dress, but he keeps dinner on this occasion waiting, and the first words he uttered on coming into the room were an elated announcement to Mulville that he had found out something.

### multifieldqa_en_test 90% — câu #71 — Δ bo_bia TB 3 seed: -28.6
- **Đáp án:** By using a propagator in the latent space.
- **Full KV** (35): The framework uses a continuous ODE in the latent space to capture the reduced-order dynamics.
- **SQ, seed 0** (62): The framework uses a propagator in the latent space dynamics
- **γ=4, seed 0** (17): The framework uses a non-linear autoencoders and decoders to map the latent dynamics to the latent space and identify the latent dynamics.

### narrativeqa 70% — câu #162 — Δ bo_bia TB 3 seed: -28.0
- **Đáp án:** That artists laugh at and ridicule his work.
- **Full KV** (44): That artists laugh at his work; that his name is a term of contempt in the studios; and that the feuilletons take no notice of his pictures.
- **SQ, seed 0** (86): That artists laugh at his work.
- **γ=4, seed 0** (44): That artists laugh at his work; that his name is a term of contempt in the studios; and that the feuilletons take no notice of his pictures.

### narrativeqa 80% — câu #162 — Δ bo_bia TB 3 seed: -27.0
- **Đáp án:** That artists laugh at and ridicule his work.
- **Full KV** (44): That artists laugh at his work; that his name is a term of contempt in the studios; and that the feuilletons take no notice of his pictures.
- **SQ, seed 0** (86): That artists laugh at his work
- **γ=4, seed 0** (47): That artists laugh at his work; that his name is a term of contempt; and that the feuilletons take no notice of his pictures.

### qasper 70% — câu #155 — Δ bo_bia TB 3 seed: -26.9
- **Đáp án:** A semi-character based RNN (ScRNN) treats the first and last characters individually, and is agnostic to the ordering of the internal characters | processes a sentence of words with misspelled characters, predicting the  …
- **Full KV** (25): A semicharacter architecture is a word recognition model that predicts the correct word given a sequence of characters.
- **SQ, seed 0** (86): A semicharacter-based RNNs process a sentence of words with misspelled characters, predicting the correct words at each step.
- **γ=4, seed 0** (20): A semicharacter architecture is a word recognition model that is trained on a large corpus and is used to backoff when the word recognition model predicts UNK.

### qasper 80% — câu #156 — Δ bo_bia TB 3 seed: -26.0
- **Đáp án:** Bulgarian, Croatian, Czech, Danish, English, French, German, Indonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish | Bulgarian, Croatian, Czech, Danish, English, French, German, Indo …
- **Full KV** (92): The languages explored are Bulgarian, Croatian, Czech, Danish, English, French, German, Indonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish.
- **SQ, seed 0** (78): The languages are explored by MElt and MarMoT are Bulgarian, Croatian, Czech, Danish, English, French, German, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish.
- **γ=4, seed 0** (0): The 16

### multifieldqa_en_test 70% — câu #68 — Δ bo_bia TB 3 seed: -25.8
- **Đáp án:** Smartphones are more compact and power constrained.
- **Full KV** (93): Smartphones are far more compact and power constrained.
- **SQ, seed 0** (88): Smartificially, smartphones are far more compact and power constrained.
- **γ=4, seed 0** (88): Smartificially, smartphones are far more compact and power constrained.

### qasper 80% — câu #126 — Δ bo_bia TB 3 seed: -24.5
- **Đáp án:** Task 1: Quora Duplicate Question Pair Detection, Task 2: Ranking questions | Quora Duplicate Question Pair Detection, Ranking questions in Bing's People Also Ask
- **Full KV** (67): The conflict method is tested on the task of duplicate question detection and ranking questions in Bing's People Also Ask.
- **SQ, seed 0** (13): The conflict is a model is a 1
- **γ=4, seed 0** (0): The conflict is a)

### qasper 70% — câu #156 — Δ bo_bia TB 3 seed: -23.8
- **Đáp án:** Bulgarian, Croatian, Czech, Danish, English, French, German, Indonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish | Bulgarian, Croatian, Czech, Danish, English, French, German, Indo …
- **Full KV** (92): The languages explored are Bulgarian, Croatian, Czech, Danish, English, French, German, Indonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish.
- **SQ, seed 0** (78): The languages are explored by MElt and MarMoT are Bulgarian, Croatian, Czech, Danish, English, French, German, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish.
- **γ=4, seed 0** (0): The 16 languages are explored.

