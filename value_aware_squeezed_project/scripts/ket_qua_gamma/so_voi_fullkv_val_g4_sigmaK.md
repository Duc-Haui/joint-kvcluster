# So với Full KV — tập val, γ = 4, seed 0

- Full KV: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_baseline/LLaMA-2-7B-32K_baseline`
- SQ (γ=0) seed 0: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s0_bgt`
- γ=4: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g4_s<seed>-vk_bgt_gl0-1`

## 1. F1 chuẩn LongBench (không cắt), TB các seed

| Tập | Nén | Full KV | SQ | γ=4 | SQ − Full | γ − Full | SQ giữ | γ giữ |
|---|---|---|---|---|---|---|---|---|
| qasper_val | 70% | 12.74 | 12.32 | 12.02 | -0.42 | -0.72 | 97% | 94% |
| qasper_val | 80% | 12.74 | 11.99 | 11.41 | -0.75 | -1.33 | 94% | 90% |
| qasper_val | 90% | 12.74 | 9.91 | 9.64 | -2.82 | -3.10 | 78% | 76% |
| narrativeqa_val | 70% | 16.49 | 12.58 | 11.72 | -3.91 | -4.78 | 76% | 71% |
| narrativeqa_val | 80% | 16.49 | 12.01 | 12.62 | -4.48 | -3.87 | 73% | 77% |
| narrativeqa_val | 90% | 16.49 | 11.77 | 12.39 | -4.72 | -4.10 | 71% | 75% |
| multifieldqa_en_val | 70% | 32.99 | 28.88 | 26.49 | -4.10 | -6.49 | 88% | 80% |
| multifieldqa_en_val | 80% | 32.99 | 25.43 | 24.73 | -7.56 | -8.26 | 77% | 75% |
| multifieldqa_en_val | 90% | 32.99 | 23.02 | 27.54 | -9.96 | -5.45 | 70% | 83% |
| **TB 9 ô** | | 20.74 | 16.44 | 16.51 | -4.30 | -4.23 | 79% | 80% |

## 2. Độ giống Full KV (F1 với câu trả lời Full KV, cả hai cắt `bo_bia`)

| Tập | Nén | SQ giống Full | γ=4 giống Full | Δ (γ − SQ) | CI 95% |
|---|---|---|---|---|---|
| qasper_val | 70% | 51.7 | 53.0 | +1.33 | [-1.43; +4.30] |
| qasper_val | 80% | 43.4 | 46.5 | +3.14 | [+0.14; +6.24] |
| qasper_val | 90% | 39.0 | 43.3 | +4.38 | [+0.98; +7.94] |
| narrativeqa_val | 70% | 57.8 | 54.9 | -2.87 | [-5.38; -0.46] |
| narrativeqa_val | 80% | 50.9 | 52.4 | +1.48 | [-0.95; +3.96] |
| narrativeqa_val | 90% | 51.0 | 52.0 | +0.96 | [-2.15; +4.02] |
| multifieldqa_en_val | 70% | 54.3 | 51.8 | -2.53 | [-7.01; +1.81] |
| multifieldqa_en_val | 80% | 46.3 | 46.6 | +0.31 | [-2.94; +3.44] |
| multifieldqa_en_val | 90% | 44.9 | 50.1 | +5.20 | [-1.25; +12.36] |
| **TB 9 ô** | | | | **+1.27** | [-0.00; +2.44] |

Dương = câu trả lời của γ giống câu trả lời của Full KV hơn SQ.

## 3. Các câu tạo ra mức chênh `bo_bia` (γ − SQ)

Tổng 1350 câu-ô: 189 câu γ tốt hơn, 171 câu γ kém hơn, 990 câu bằng nhau. Câu trả lời in ra là seed 0 (đã cắt); Δ là TB các seed.

### γ tốt hơn nhiều nhất (20 câu)

### qasper_val 90% — câu #140 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** 244 | 244 
- **Full KV** (100): 244
- **SQ, seed 0** (0): 2444
- **γ=4, seed 0** (100): 244

### qasper_val 90% — câu #175 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** 100  | 100 crowdworkers 
- **Full KV** (100): 100
- **SQ, seed 0** (0): 10
- **γ=4, seed 0** (100): 100

### multifieldqa_en_val 90% — câu #41 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** McPherson.
- **Full KV** (100): McPherson
- **SQ, seed 0** (0): McPhilosophy
- **γ=4, seed 0** (100): McPherson

### qasper_val 80% — câu #32 — Δ bo_bia TB 1 seed: +77.4
- **Đáp án:** A corpus of 740 classical and contemporary English poems,  a corpus of 14950 metaphor sentences retrieved from a metaphor database website , a corpus of 1500 song lyrics ranging across genres, Gutenberg dataset  | (1) A  …
- **Full KV** (89): The datasets used are: (1) A corpus of 740 classical and contemporary English poems, (2) a corpus of 14950 metaphor sentences retrieved from a metaphor database website and (3) a corpus of 1500 song lyrics ranging across …
- **SQ, seed 0** (0): The datasets are used
- **γ=4, seed 0** (77): The datasets used are: (1) A corpus of 7400 classical and contemporary English poems, (2) a corpus of 14950 metaphoric sentences retrieved from a metaphor database website and (3) a corpus of 1500 song lyrics.

### qasper_val 70% — câu #131 — Δ bo_bia TB 1 seed: +67.8
- **Đáp án:** LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets | Top-$k$ replies, likes, or re-tweets, FacTweet (tweet-level), …
- **Full KV** (100): LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets.
- **SQ, seed 0** (5): LRum, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet …
- **γ=4, seed 0** (72): LRum, Tweet2vec, LR + All Features (chunk-level), LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets, LR + All Features (tweet-level), LR + All  …

### narrativeqa_val 70% — câu #121 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** Alvin Dewey | capote
- **Full KV** (100): Alvin Dewey
- **SQ, seed 0** (0): Alvincentreporter
- **γ=4, seed 0** (67): Alvin

### narrativeqa_val 90% — câu #63 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** Herzi.  | Herzl
- **Full KV** (67): Theodor Herzl
- **SQ, seed 0** (0): Theodor
- **γ=4, seed 0** (67): Theodor Herzl

### multifieldqa_en_val 90% — câu #20 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** 23 September.
- **Full KV** (9): 23 September 2017
 Title: A great book for the beginner
Review: This book is a great book for the beginner. It is easy to understand and has a lot of good examples. I would recommend this book to anyone who is just start …
- **SQ, seed 0** (0): 237
- **γ=4, seed 0** (67): 23

### narrativeqa_val 90% — câu #47 — Δ bo_bia TB 1 seed: +54.9
- **Đáp án:** She is blind. | Blindness
- **Full KV** (67): She is dead.
- **SQ, seed 0** (12): She is plagainsthealthis conscious, and, and with a dull ailment of the heart the sense of freedom came to him, and with it the happiness that he had missed the evening before pulsed through his veins.
- **γ=4, seed 0** (67): She is consciousness

### qasper_val 90% — câu #20 — Δ bo_bia TB 1 seed: +53.9
- **Đáp án:** One can think $(1-p_{i1})$ as a weight associated with each example, which changes as training proceeds. The intuition of changing $p_{i1}$ to $(1-p_{i1}) p_{i1}$ is to push down the weight of easy examples. For easy exa …
- **Full KV** (43): Inspired by the idea of focal loss BIBREF16 in computer vision, we propose a dynamic weight adjusting strategy, which associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically c …
- **SQ, seed 0** (31): In this strategy helps to alleviolate the dominating influence from easy-negative examples in training, we propose to associate training examples with dynamically adjusted weights to deemphasize hard-negative examples.
- **γ=4, seed 0** (85): Inspend of training, each training example is associated with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds.

### qasper_val 80% — câu #188 — Δ bo_bia TB 1 seed: +53.3
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower contexts via peephole connections
- **Full KV** (20): The baselines are plain stacked LSTMs.
- **SQ, seed 0** (25): The baseline is a plain stacked LSTMs, and the other is a model with different INLINEFORM0 , INLINEFORM1 , INLINEFORM2 , INLINEFORM3 , INLINEFORM4 , INLINEFORM5 , INLINEFORM6 , INLINEFORM7 , INLINEFORM8 , INLINEFORM9 , I …
- **γ=4, seed 0** (78): The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections.

### qasper_val 80% — câu #65 — Δ bo_bia TB 1 seed: +50.0
- **Đáp án:** stochastic gradient descent, naive bayes, decision tree | Unanswerable
- **Full KV** (100): unanswerable
- **SQ, seed 0** (50): unanswerable to the norms
- **γ=4, seed 0** (100): unanswerable

### narrativeqa_val 80% — câu #113 — Δ bo_bia TB 1 seed: +50.0
- **Đáp án:** Nineteen years | 19
- **Full KV** (100): 19
- **SQ, seed 0** (0): 160
- **γ=4, seed 0** (50): 16 years

### qasper_val 70% — câu #7 — Δ bo_bia TB 1 seed: +49.0
- **Đáp án:** Dimension size, window size, architecture, algorithm, epochs, hidden dimension size, learning rate, loss function, optimizer algorithm. | Hyperparameters explored were: dimension size, window size, architecture, algorith …
- **Full KV** (70): The hyperparameters explored are window size, dimension size, training epochs and vocabulary size.
- **SQ, seed 0** (11): The window size, vocab, dim, epoch, subsamp, heirarchical softmax, window size, training epochs, training epochs, training epochs, training epochs, training epochs, training epochs, training epochs, training epochs, trai …
- **γ=4, seed 0** (60): The window size, vocabundary size, training epochs, dimension size, type of algorithm and learning rate

### narrativeqa_val 80% — câu #47 — Δ bo_bia TB 1 seed: +48.5
- **Đáp án:** She is blind. | Blindness
- **Full KV** (67): She is dead.
- **SQ, seed 0** (18): She is plagainsthe sat down in the pale sunshine beside the damask rosebush, on which a single flower blossomed out of season.
- **γ=4, seed 0** (67): She is plagainstillness

### multifieldqa_en_val 90% — câu #4 — Δ bo_bia TB 1 seed: +42.9
- **Đáp án:** Vice Admiral.
- **Full KV** (100): Vice admiral
- **SQ, seed 0** (57): Vice admiral
Title: Vice Admiral
- **γ=4, seed 0** (100): Vice admiral

### qasper_val 70% — câu #37 — Δ bo_bia TB 1 seed: +42.3
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text,  …
- **Full KV** (53): The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. It contains over 45,000 scholarly articles, including over 33,000 with f …
- **SQ, seed 0** (14): The COVID-19 is an open-access online database of medical images, teaching cases, and clinical topics. It contains more than 90000 topics, 5900000 images from 1200000 patient cases.
- **γ=4, seed 0** (57): The COVID-1. The COVID-19 dataset is an open-access dataset that contains over 45,0000 scholarly articles, including over 33,0000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. These articles are  …

### qasper_val 90% — câu #152 — Δ bo_bia TB 1 seed: +41.6
- **Đáp án:** The speech was collected from respondents using an android application. | Android application
- **Full KV** (27): The data collection was done using an Android application. Each respondent installed the application on his/her personal device and recorded several phrases in different sessions.
- **SQ, seed 0** (12): The data collection was mainly for text-dependent speaker verification purposes,
- **γ=4, seed 0** (53): The data collection was done using an Android application.

### qasper_val 80% — câu #118 — Δ bo_bia TB 1 seed: +40.0
- **Đáp án:** Intelligence Squared Debates | “Intelligence Squared Debates” (IQ2 for short)
- **Full KV** (40): Oxford-style debates
- **SQ, seed 0** (0): Oxford-
- **γ=4, seed 0** (40): Oxford-style debates

### narrativeqa_val 80% — câu #72 — Δ bo_bia TB 1 seed: +40.0
- **Đáp án:** Release to the public domain. | They support the new will
- **Full KV** (44): Tolstoians support the will of the people.
- **SQ, seed 0** (0): Tolstoic
- **γ=4, seed 0** (40): Tolsto support the will of Leo Tolstoy

### γ kém hơn nhiều nhất (10 câu)

### narrativeqa_val 70% — câu #113 — Δ bo_bia TB 1 seed: -100.0
- **Đáp án:** Nineteen years | 19
- **Full KV** (100): 19
- **SQ, seed 0** (100): 19
- **γ=4, seed 0** (0): 16

### narrativeqa_val 80% — câu #0 — Δ bo_bia TB 1 seed: -77.8
- **Đáp án:** He is a member of the British House of Commons. | member of the house of commons
- **Full KV** (0): Under-Secretary for Foreign Affairs
- **SQ, seed 0** (78): Under-Sir Robert Chiltern is a member of the British House of Commons.
- **γ=4, seed 0** (0): Under-Siron the stair

### multifieldqa_en_val 70% — câu #42 — Δ bo_bia TB 1 seed: -70.6
- **Đáp án:** Decorrelating the data before running the PLS algorithm improves the performance of the algorithm.
- **Full KV** (38): The decorrelation of the data is a necessary condition for the PLS algorithm to work.
- **SQ, seed 0** (71): The decorrelationship of the data before running the PLS algorithm.
- **γ=4, seed 0** (0): The decorrelationship

### narrativeqa_val 70% — câu #70 — Δ bo_bia TB 1 seed: -66.7
- **Đáp án:** Sunnybrook Farm | Sunnybrook Farm
- **Full KV** (100): Sunnybrook Farm
- **SQ, seed 0** (67): Sunnybrook
- **γ=4, seed 0** (0): Sunny

### multifieldqa_en_val 90% — câu #15 — Δ bo_bia TB 1 seed: -60.2
- **Đáp án:** Four.
- **Full KV** (5): Four
 Title: A great book for the beginner
Review: This book is a great book for the beginner. It is easy to understand and the exercises are very helpful. I would recommend this book to anyone who is just starting out.
 …
- **SQ, seed 0** (67): Four
 Title:
- **γ=4, seed 0** (6): Four Brothers
 Title: The River Between is a novel is a novel by a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a novel a Jomo Keny …

### qasper_val 70% — câu #188 — Δ bo_bia TB 1 seed: -58.3
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower contexts via peephole connections
- **Full KV** (20): The baselines are plain stacked LSTMs.
- **SQ, seed 0** (78): The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections.
- **γ=4, seed 0** (20): The baselines are plain stacked LSTMs.

### qasper_val 90% — câu #109 — Δ bo_bia TB 1 seed: -49.1
- **Đáp án:** pivoting, pivoting$_{\rm m}$ | firstly translates a source language into the pivot language which is later translated to the target language
- **Full KV** (33): pivoting and pivot-synthetic.
- **SQ, seed 0** (65): pivoting the pivoting to the source language is translated to the pivot language, which is then translated to the target language.
- **γ=4, seed 0** (15): pivoting the pivoting the zero-shot scenario, the pivot-based baselines are pivoting and pivot-synthetic.

### multifieldqa_en_val 70% — câu #22 — Δ bo_bia TB 1 seed: -47.7
- **Đáp án:** The three phases are exegetical, theological, and homiletical.
- **Full KV** (73): exegetical, theological, and homiletical.
- **SQ, seed 0** (73): exegetical, theological, and homiletical
- **γ=4, seed 0** (25): exegetical

### multifieldqa_en_val 80% — câu #15 — Δ bo_bia TB 1 seed: -43.1
- **Đáp án:** Four.
- **Full KV** (5): Four
 Title: A great book for the beginner
Review: This book is a great book for the beginner. It is easy to understand and the exercises are very helpful. I would recommend this book to anyone who is just starting out.
 …
- **SQ, seed 0** (50): Four
 Title:
 Title:
- **γ=4, seed 0** (7): Four
 Title: The River Between is a novel by Ngũgĩ wa Thiong'o.
 Title: The River Between is a novel by Ngũgĩ wa Thiong'o.
 Title: The River Between is a novel by Ngũgĩ wa Thiong'o.

### qasper_val 80% — câu #7 — Δ bo_bia TB 1 seed: -41.8
- **Đáp án:** Dimension size, window size, architecture, algorithm, epochs, hidden dimension size, learning rate, loss function, optimizer algorithm. | Hyperparameters explored were: dimension size, window size, architecture, algorith …
- **Full KV** (70): The hyperparameters explored are window size, dimension size, training epochs and vocabulary size.
- **SQ, seed 0** (57): The window size, vocabbr, window size, training epochs, dimension size, learning rate, training algorithm, subsampling rate, and the type of algorithm
- **γ=4, seed 0** (15): The window size, vocabulary size, dimension size, training epochs, training algorithm, window size, training corpus size, training corpus size, training corpus size, training corpus size, training corpus size, training c …

