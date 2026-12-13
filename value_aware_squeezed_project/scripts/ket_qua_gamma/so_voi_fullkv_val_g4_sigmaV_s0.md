# So với Full KV — tập val, γ = 4, seed 0

- Full KV: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_baseline/LLaMA-2-7B-32K_baseline`
- SQ (γ=0) seed 0: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s0_bgt`
- γ=4: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g4_s<seed>_bgt_gl0-1`

## 1. F1 chuẩn LongBench (không cắt), TB các seed

| Tập | Nén | Full KV | SQ | γ=4 | SQ − Full | γ − Full | SQ giữ | γ giữ |
|---|---|---|---|---|---|---|---|---|
| qasper_val | 70% | 12.74 | 12.32 | 12.37 | -0.42 | -0.37 | 97% | 97% |
| qasper_val | 80% | 12.74 | 11.99 | 10.72 | -0.75 | -2.02 | 94% | 84% |
| qasper_val | 90% | 12.74 | 9.91 | 10.21 | -2.82 | -2.53 | 78% | 80% |
| narrativeqa_val | 70% | 16.49 | 12.58 | 14.36 | -3.91 | -2.13 | 76% | 87% |
| narrativeqa_val | 80% | 16.49 | 12.01 | 12.66 | -4.48 | -3.83 | 73% | 77% |
| narrativeqa_val | 90% | 16.49 | 11.77 | 13.41 | -4.72 | -3.08 | 71% | 81% |
| multifieldqa_en_val | 70% | 32.99 | 28.88 | 27.71 | -4.10 | -5.27 | 88% | 84% |
| multifieldqa_en_val | 80% | 32.99 | 25.43 | 25.22 | -7.56 | -7.77 | 77% | 76% |
| multifieldqa_en_val | 90% | 32.99 | 23.02 | 23.53 | -9.96 | -9.46 | 70% | 71% |
| **TB 9 ô** | | 20.74 | 16.44 | 16.69 | -4.30 | -4.05 | 79% | 80% |

## 2. Độ giống Full KV (F1 với câu trả lời Full KV, cả hai cắt `bo_bia`)

| Tập | Nén | SQ giống Full | γ=4 giống Full | Δ (γ − SQ) | CI 95% |
|---|---|---|---|---|---|
| qasper_val | 70% | 51.7 | 57.3 | +5.67 | [+1.75; +9.81] |
| qasper_val | 80% | 43.4 | 47.0 | +3.65 | [+0.37; +6.98] |
| qasper_val | 90% | 39.0 | 45.7 | +6.75 | [+2.69; +10.88] |
| narrativeqa_val | 70% | 57.8 | 65.6 | +7.79 | [+4.81; +10.98] |
| narrativeqa_val | 80% | 50.9 | 55.9 | +4.92 | [+1.71; +8.33] |
| narrativeqa_val | 90% | 51.0 | 54.2 | +3.14 | [-0.23; +6.52] |
| multifieldqa_en_val | 70% | 54.3 | 59.1 | +4.78 | [-1.12; +11.43] |
| multifieldqa_en_val | 80% | 46.3 | 51.4 | +5.10 | [+0.29; +10.64] |
| multifieldqa_en_val | 90% | 44.9 | 44.6 | -0.22 | [-7.07; +6.86] |
| **TB 9 ô** | | | | **+4.62** | [+3.09; +6.16] |

Dương = câu trả lời của γ giống câu trả lời của Full KV hơn SQ.

## 3. Các câu tạo ra mức chênh `bo_bia` (γ − SQ)

Tổng 1350 câu-ô: 232 câu γ tốt hơn, 189 câu γ kém hơn, 929 câu bằng nhau. Câu trả lời in ra là seed 0 (đã cắt); Δ là TB các seed.

### γ tốt hơn nhiều nhất (20 câu)

### qasper_val 90% — câu #140 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** 244 | 244 
- **Full KV** (100): 244
- **SQ, seed 0** (0): 2444
- **γ=4, seed 0** (100): 244

### narrativeqa_val 70% — câu #30 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** Balthus | A scout and Balthus.
- **Full KV** (100): Balthus
- **SQ, seed 0** (0): Balthoutside the river.
- **γ=4, seed 0** (100): Balthus

### narrativeqa_val 80% — câu #113 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** Nineteen years | 19
- **Full KV** (100): 19
- **SQ, seed 0** (0): 160
- **γ=4, seed 0** (100): 19

### qasper_val 70% — câu #131 — Δ bo_bia TB 1 seed: +92.8
- **Đáp án:** LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets | Top-$k$ replies, likes, or re-tweets, FacTweet (tweet-level), …
- **Full KV** (100): LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets.
- **SQ, seed 0** (5): LRum, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet …
- **γ=4, seed 0** (97): LR LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets

### qasper_val 80% — câu #93 — Δ bo_bia TB 1 seed: +88.9
- **Đáp án:** Task 1: Quora Duplicate Question Pair Detection, Task 2: Ranking questions | Quora Duplicate Question Pair Detection, Ranking questions in Bing's People Also Ask
- **Full KV** (67): The conflict method is tested on the task of duplicate question detection and ranking questions in Bing's People Also Ask.
- **SQ, seed 0** (0): The tasks are pair-level classification tasks.
- **γ=4, seed 0** (89): The tasks 1) Quora Duplicate Question Pair Detection 2) Ranking questions in Bing's People Also Ask

### narrativeqa_val 70% — câu #196 — Δ bo_bia TB 1 seed: +80.0
- **Đáp án:** The Ural mountains | Ural Mountains.
- **Full KV** (0): In the Urals.
- **SQ, seed 0** (0): In the Uraland
- **γ=4, seed 0** (80): In the Ural Mountains

### multifieldqa_en_val 70% — câu #16 — Δ bo_bia TB 1 seed: +70.0
- **Đáp án:** The normalized least mean square (NLMS) algorithm.
- **Full KV** (86): The normalized least mean square (NLMS) algorithm is engaged
- **SQ, seed 0** (30): The normalized least mean square-partial parallel interference cancelation (NLMS-PPIC) method is engaged in the PLMS-PPIC method.
- **γ=4, seed 0** (100): The normalized least mean square (NLMS) algorithm.

### qasper_val 80% — câu #174 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** German–English
- **Full KV** (6): The IWSLT German–English spoken-domain translation dataset consists of 209,772 sentence pairs of parallel training data from transcribed TED and TEDx presentations, with a mean sentence length of 103 characters for Germa …
- **SQ, seed 0** (0): The IWSLT
- **γ=4, seed 0** (67): The IWSLT German–English

### qasper_val 90% — câu #4 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** $3,209$ reviews  | $3,209$ reviews about 553 different cars from 49 different car manufacturers
- **Full KV** (67): 3209
- **SQ, seed 0** (0): 3,20909
- **γ=4, seed 0** (67): 3,209

### narrativeqa_val 90% — câu #63 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** Herzi.  | Herzl
- **Full KV** (67): Theodor Herzl
- **SQ, seed 0** (0): Theodor
- **γ=4, seed 0** (67): Theodor Herzl

### qasper_val 70% — câu #37 — Δ bo_bia TB 1 seed: +60.7
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text,  …
- **Full KV** (53): The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. It contains over 45,000 scholarly articles, including over 33,000 with f …
- **SQ, seed 0** (14): The COVID-19 is an open-access online database of medical images, teaching cases, and clinical topics. It contains more than 90000 topics, 5900000 images from 1200000 patient cases.
- **γ=4, seed 0** (75): The COVID-19 dataset is an open-access dataset that contains over 45,0000 scholarly articles, including over 33,0000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses.

### multifieldqa_en_val 80% — câu #9 — Δ bo_bia TB 1 seed: +60.0
- **Đáp án:** Lasa, Gitastrophe, and Shadoks.
- **Full KV** (100): Lasa, Gitastrophe, and Shadoks
- **SQ, seed 0** (40): Lasa.
- **γ=4, seed 0** (100): Lasa. Gitastrophe, and Shadoks

### qasper_val 70% — câu #7 — Δ bo_bia TB 1 seed: +58.6
- **Đáp án:** Dimension size, window size, architecture, algorithm, epochs, hidden dimension size, learning rate, loss function, optimizer algorithm. | Hyperparameters explored were: dimension size, window size, architecture, algorith …
- **Full KV** (70): The hyperparameters explored are window size, dimension size, training epochs and vocabulary size.
- **SQ, seed 0** (11): The window size, vocab, dim, epoch, subsamp, heirarchical softmax, window size, training epochs, training epochs, training epochs, training epochs, training epochs, training epochs, training epochs, training epochs, trai …
- **γ=4, seed 0** (70): The hyperparameters explored are vocabulary size, window size, training epochs, and dimension size.

### qasper_val 80% — câu #188 — Δ bo_bia TB 1 seed: +53.3
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower contexts via peephole connections
- **Full KV** (20): The baselines are plain stacked LSTMs.
- **SQ, seed 0** (25): The baseline is a plain stacked LSTMs, and the other is a model with different INLINEFORM0 , INLINEFORM1 , INLINEFORM2 , INLINEFORM3 , INLINEFORM4 , INLINEFORM5 , INLINEFORM6 , INLINEFORM7 , INLINEFORM8 , INLINEFORM9 , I …
- **γ=4, seed 0** (78): The baselines are plain stacked LSTMs, models with different INLINEFORM0, models without INLINEFORM1, and models that integrate lower contexts via peephole connections.

### qasper_val 80% — câu #102 — Δ bo_bia TB 1 seed: +52.2
- **Đáp án:**  Transformer BIBREF1 model and the conventional RNN-Search model BIBREF0 | Transformer, RNN-Search model
- **Full KV** (20): The models they test their word importance approach on are Transformer and LSTM.
- **SQ, seed 0** (5): The models with the Transformer and the latter are the Transformer and the latter are the Transformer and the latter are the Transformer and the latter are the Transformer and the latter are the Transformer and the latte …
- **γ=4, seed 0** (57): The models with the Transformer model.

### narrativeqa_val 80% — câu #196 — Δ bo_bia TB 1 seed: +50.0
- **Đáp án:** The Ural mountains | Ural Mountains.
- **Full KV** (0): In the Urals.
- **SQ, seed 0** (0): In the Uraland the Uraland
- **γ=4, seed 0** (50): In the Ural

### qasper_val 70% — câu #163 — Δ bo_bia TB 1 seed: +49.9
- **Đáp án:** CSAT dataset, 20 newsgroups, Fisher Phase 1 corpus | CSAT dataset , 20 newsgroups, Fisher Phase 1 corpus
- **Full KV** (62): 20 newsgroups, Fisher, and CSAT.
- **SQ, seed 0** (12): 20. CSATREF2222 shows statistics of our datasets. It can be observed that average length of Fisher is much higher than 20 newsgroups and CSAT. Cumulative distribution of document lengths for each dataset is shown in Fig. …
- **γ=4, seed 0** (62): 20 newsgroups, Fisher and CSAT.

### qasper_val 90% — câu #36 — Δ bo_bia TB 1 seed: +48.4
- **Đáp án:** the attention heads in the proposed adaptively sparse Transformer can specialize more and with higher confidence | We introduce sparse attention into the Transformer architecture
- **Full KV** (23): The authors show that the attention heads in their model learn different sparsity behaviors.
- **SQ, seed 0** (26): The main advantage of the attention heads in different layers learn different sparsity preferences and tend to be more diverse in their attention distributions than softmax transformers.
- **γ=4, seed 0** (74): The main advantage of sparse attention heads can specialize more and with higher confidence.

### multifieldqa_en_val 80% — câu #22 — Δ bo_bia TB 1 seed: +47.7
- **Đáp án:** The three phases are exegetical, theological, and homiletical.
- **Full KV** (73): exegetical, theological, and homiletical.
- **SQ, seed 0** (25): exegetical
- **γ=4, seed 0** (73): exegetical, theological, and homiletical

### qasper_val 90% — câu #132 — Δ bo_bia TB 1 seed: +46.5
- **Đáp án:** Viral tweets are the ones that are retweeted more than 1000 times | those that contain a high number of retweets
- **Full KV** (74): tweets that were retweeted more than 1000 times
- **SQ, seed 0** (17): tweets
- **γ=4, seed 0** (63): tweets that were retweeted more than 100000 times

### γ kém hơn nhiều nhất (10 câu)

### qasper_val 70% — câu #0 — Δ bo_bia TB 1 seed: -71.6
- **Đáp án:** the Carnegie Mellon Pronouncing Dictionary BIBREF12, the multilingual pronunciation corpus collected by deri2016grapheme , ranscriptions extracted from Wiktionary | multilingual pronunciation corpus collected by deri2016 …
- **Full KV** (91): The multilingual pronunciation corpus collected by
- **SQ, seed 0** (83): The multilingual pronunciation corpus collected by ostling2017continuous.
- **γ=4, seed 0** (12): The multilingual pronunciation corpus collected by: in the German examples in Table TABREF11 , the raw German symbols and are both converted to . This is useful because the in Ansbach and the in Kaninchen are instances o …

### qasper_val 90% — câu #174 — Δ bo_bia TB 1 seed: -66.7
- **Đáp án:** German–English
- **Full KV** (6): The IWSLT German–English spoken-domain translation dataset consists of 209,772 sentence pairs of parallel training data from transcribed TED and TEDx presentations, with a mean sentence length of 103 characters for Germa …
- **SQ, seed 0** (67): The IWSLT German–English
- **γ=4, seed 0** (0): The IWSLT1000000

### multifieldqa_en_val 70% — câu #42 — Δ bo_bia TB 1 seed: -64.3
- **Đáp án:** Decorrelating the data before running the PLS algorithm improves the performance of the algorithm.
- **Full KV** (38): The decorrelation of the data is a necessary condition for the PLS algorithm to work.
- **SQ, seed 0** (71): The decorrelationship of the data before running the PLS algorithm.
- **γ=4, seed 0** (6): The decorrelationship between the true channel diameter on the test set and the prediction on the same test set based on raw (grey) and decorrelated data (black).

### multifieldqa_en_val 90% — câu #9 — Δ bo_bia TB 1 seed: -60.0
- **Đáp án:** Lasa, Gitastrophe, and Shadoks.
- **Full KV** (100): Lasa, Gitastrophe, and Shadoks
- **SQ, seed 0** (100): Lasa. Gitastrophe, and Shadoks
- **γ=4, seed 0** (40): Lasa.

### multifieldqa_en_val 90% — câu #15 — Δ bo_bia TB 1 seed: -59.3
- **Đáp án:** Four.
- **Full KV** (5): Four
 Title: A great book for the beginner
Review: This book is a great book for the beginner. It is easy to understand and the exercises are very helpful. I would recommend this book to anyone who is just starting out.
 …
- **SQ, seed 0** (67): Four
 Title:
- **γ=4, seed 0** (7): Four
 Title: The River: The River Between is a 1964 novel by Kenyan author Ngũgĩ wa Thiong'o.
 Title: The River Between is a 1964 novel by Kenyan author Ngũgĩ wa Thiong'o.

### qasper_val 70% — câu #188 — Δ bo_bia TB 1 seed: -58.3
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower contexts via peephole connections
- **Full KV** (20): The baselines are plain stacked LSTMs.
- **SQ, seed 0** (78): The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections.
- **γ=4, seed 0** (20): The baselines are plain stacked LSTMs.

### qasper_val 80% — câu #38 — Δ bo_bia TB 1 seed: -56.7
- **Đáp án:** MEDDOCAN, NUBes-PHI | MEDDOCAN, NUBes 
- **Full KV** (10): NUBes-PHI is a corpus of around 7,000 real medical reports written in Spanish and annotated with negation and uncertainty information.
- **SQ, seed 0** (67): NUBes
- **γ=4, seed 0** (10): NUBes-PHI, a corpus of around 7,0000 real medical reports written in Spanish and annotated with negation and uncertainty information.

### narrativeqa_val 90% — câu #196 — Δ bo_bia TB 1 seed: -50.0
- **Đáp án:** The Ural mountains | Ural Mountains.
- **Full KV** (0): In the Urals.
- **SQ, seed 0** (50): In the Ural
- **γ=4, seed 0** (0): In the Ugold

### narrativeqa_val 90% — câu #113 — Δ bo_bia TB 1 seed: -50.0
- **Đáp án:** Nineteen years | 19
- **Full KV** (100): 19
- **SQ, seed 0** (50): 16 years
- **γ=4, seed 0** (0): 16

### multifieldqa_en_val 70% — câu #8 — Δ bo_bia TB 1 seed: -44.4
- **Đáp án:** Margaret Way was born in Brisbane and died in Cleveland, Queensland, Australia.
- **Full KV** (29): Brisbane, Queensland
- **SQ, seed 0** (44): Bris a proliving in Cleveland, Queensland, Australia
- **γ=4, seed 0** (0): Bris a writer

