# So với Full KV — tập val, γ = 4, seed 0

- Full KV: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_baseline/LLaMA-2-7B-32K_baseline`
- SQ (γ=0) seed 0: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g4_s0_bgt_gl0-1`
- γ=4: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g4_s<seed>-vk_bgt_gl0-1`

## 1. F1 chuẩn LongBench (không cắt), TB các seed

| Tập | Nén | Full KV | SQ | γ=4 | SQ − Full | γ − Full | SQ giữ | γ giữ |
|---|---|---|---|---|---|---|---|---|
| qasper_val | 70% | 12.74 | 12.37 | 12.02 | -0.37 | -0.72 | 97% | 94% |
| qasper_val | 80% | 12.74 | 10.72 | 11.41 | -2.02 | -1.33 | 84% | 90% |
| qasper_val | 90% | 12.74 | 10.21 | 9.64 | -2.53 | -3.10 | 80% | 76% |
| narrativeqa_val | 70% | 16.49 | 14.36 | 11.72 | -2.13 | -4.78 | 87% | 71% |
| narrativeqa_val | 80% | 16.49 | 12.66 | 12.62 | -3.83 | -3.87 | 77% | 77% |
| narrativeqa_val | 90% | 16.49 | 13.41 | 12.39 | -3.08 | -4.10 | 81% | 75% |
| multifieldqa_en_val | 70% | 32.99 | 27.71 | 26.49 | -5.27 | -6.49 | 84% | 80% |
| multifieldqa_en_val | 80% | 32.99 | 25.22 | 24.73 | -7.77 | -8.26 | 76% | 75% |
| multifieldqa_en_val | 90% | 32.99 | 23.53 | 27.54 | -9.46 | -5.45 | 71% | 83% |
| **TB 9 ô** | | 20.74 | 16.69 | 16.51 | -4.05 | -4.23 | 80% | 80% |

## 2. Độ giống Full KV (F1 với câu trả lời Full KV, cả hai cắt `bo_bia`)

| Tập | Nén | SQ giống Full | γ=4 giống Full | Δ (γ − SQ) | CI 95% |
|---|---|---|---|---|---|
| qasper_val | 70% | 57.3 | 53.0 | -4.33 | [-8.44; -0.33] |
| qasper_val | 80% | 47.0 | 46.5 | -0.51 | [-4.35; +3.22] |
| qasper_val | 90% | 45.7 | 43.3 | -2.37 | [-6.31; +1.60] |
| narrativeqa_val | 70% | 65.6 | 54.9 | -10.66 | [-14.55; -7.01] |
| narrativeqa_val | 80% | 55.9 | 52.4 | -3.45 | [-6.87; -0.12] |
| narrativeqa_val | 90% | 54.2 | 52.0 | -2.18 | [-6.00; +1.59] |
| multifieldqa_en_val | 70% | 59.1 | 51.8 | -7.30 | [-14.51; -0.78] |
| multifieldqa_en_val | 80% | 51.4 | 46.6 | -4.79 | [-10.21; -0.09] |
| multifieldqa_en_val | 90% | 44.6 | 50.1 | +5.41 | [-1.01; +12.48] |
| **TB 9 ô** | | | | **-3.35** | [-4.98; -1.73] |

Dương = câu trả lời của γ giống câu trả lời của Full KV hơn SQ.

## 3. Các câu tạo ra mức chênh `bo_bia` (γ − SQ)

Tổng 1350 câu-ô: 197 câu γ tốt hơn, 255 câu γ kém hơn, 898 câu bằng nhau. Câu trả lời in ra là seed 0 (đã cắt); Δ là TB các seed.

### γ tốt hơn nhiều nhất (20 câu)

### qasper_val 90% — câu #175 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** 100  | 100 crowdworkers 
- **Full KV** (100): 100
- **SQ, seed 0** (0): 10
- **γ=4, seed 0** (100): 100

### multifieldqa_en_val 90% — câu #41 — Δ bo_bia TB 1 seed: +100.0
- **Đáp án:** McPherson.
- **Full KV** (100): McPherson
- **SQ, seed 0** (0): McPhilbertson
- **γ=4, seed 0** (100): McPherson

### qasper_val 90% — câu #20 — Δ bo_bia TB 1 seed: +78.2
- **Đáp án:** One can think $(1-p_{i1})$ as a weight associated with each example, which changes as training proceeds. The intuition of changing $p_{i1}$ to $(1-p_{i1}) p_{i1}$ is to push down the weight of easy examples. For easy exa …
- **Full KV** (43): Inspired by the idea of focal loss BIBREF16 in computer vision, we propose a dynamic weight adjusting strategy, which associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically c …
- **SQ, seed 0** (7): Inspanswers10.1. The proposed DSC loss performs as a hard version of the F1 score.2. The proposed DSC loss performs as a soft version of the $F_{\beta }$ score.3. The proposed DSC loss performs as a hard version of the F …
- **γ=4, seed 0** (85): Inspend of training, each training example is associated with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds.

### qasper_val 70% — câu #0 — Δ bo_bia TB 1 seed: +71.6
- **Đáp án:** the Carnegie Mellon Pronouncing Dictionary BIBREF12, the multilingual pronunciation corpus collected by deri2016grapheme , ranscriptions extracted from Wiktionary | multilingual pronunciation corpus collected by deri2016 …
- **Full KV** (91): The multilingual pronunciation corpus collected by
- **SQ, seed 0** (12): The multilingual pronunciation corpus collected by: in the German examples in Table TABREF11 , the raw German symbols and are both converted to . This is useful because the in Ansbach and the in Kaninchen are instances o …
- **γ=4, seed 0** (83): The multilingual pronunciation corpus collected by ostling2017continuous.

### qasper_val 80% — câu #65 — Δ bo_bia TB 1 seed: +71.4
- **Đáp án:** stochastic gradient descent, naive bayes, decision tree | Unanswerable
- **Full KV** (100): unanswerable
- **SQ, seed 0** (29): unanswerable comments made by [deleted] authors
- **γ=4, seed 0** (100): unanswerable

### qasper_val 90% — câu #174 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** German–English
- **Full KV** (6): The IWSLT German–English spoken-domain translation dataset consists of 209,772 sentence pairs of parallel training data from transcribed TED and TEDx presentations, with a mean sentence length of 103 characters for Germa …
- **SQ, seed 0** (0): The IWSLT1000000
- **γ=4, seed 0** (67): The IWSLT German–English

### narrativeqa_val 70% — câu #121 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** Alvin Dewey | capote
- **Full KV** (100): Alvin Dewey
- **SQ, seed 0** (0): Alvincenters
- **γ=4, seed 0** (67): Alvin

### multifieldqa_en_val 90% — câu #20 — Δ bo_bia TB 1 seed: +66.7
- **Đáp án:** 23 September.
- **Full KV** (9): 23 September 2017
 Title: A great book for the beginner
Review: This book is a great book for the beginner. It is easy to understand and has a lot of good examples. I would recommend this book to anyone who is just start …
- **SQ, seed 0** (0): 237
- **γ=4, seed 0** (67): 23

### multifieldqa_en_val 90% — câu #9 — Δ bo_bia TB 1 seed: +60.0
- **Đáp án:** Lasa, Gitastrophe, and Shadoks.
- **Full KV** (100): Lasa, Gitastrophe, and Shadoks
- **SQ, seed 0** (40): Lasa.
- **γ=4, seed 0** (100): Lasa, Gitastrophe, and Shadoks

### qasper_val 80% — câu #38 — Δ bo_bia TB 1 seed: +56.7
- **Đáp án:** MEDDOCAN, NUBes-PHI | MEDDOCAN, NUBes 
- **Full KV** (10): NUBes-PHI is a corpus of around 7,000 real medical reports written in Spanish and annotated with negation and uncertainty information.
- **SQ, seed 0** (10): NUBes-PHI, a corpus of around 7,0000 real medical reports written in Spanish and annotated with negation and uncertainty information.
- **γ=4, seed 0** (67): NUBes

### narrativeqa_val 90% — câu #113 — Δ bo_bia TB 1 seed: +50.0
- **Đáp án:** Nineteen years | 19
- **Full KV** (100): 19
- **SQ, seed 0** (0): 16
- **γ=4, seed 0** (50): 16 years

### narrativeqa_val 90% — câu #196 — Δ bo_bia TB 1 seed: +50.0
- **Đáp án:** The Ural mountains | Ural Mountains.
- **Full KV** (0): In the Urals.
- **SQ, seed 0** (0): In the Ugold
- **γ=4, seed 0** (50): In the Ural

### narrativeqa_val 80% — câu #47 — Δ bo_bia TB 1 seed: +48.5
- **Đáp án:** She is blind. | Blindness
- **Full KV** (67): She is dead.
- **SQ, seed 0** (18): She is plagainsthe sat down in the pale sunshine beside the damask rosebush, on which a
single flower blossomed out of season.
- **γ=4, seed 0** (67): She is plagainstillness

### qasper_val 80% — câu #32 — Δ bo_bia TB 1 seed: +45.8
- **Đáp án:** A corpus of 740 classical and contemporary English poems,  a corpus of 14950 metaphor sentences retrieved from a metaphor database website , a corpus of 1500 song lyrics ranging across genres, Gutenberg dataset  | (1) A  …
- **Full KV** (89): The datasets used are: (1) A corpus of 740 classical and contemporary English poems, (2) a corpus of 14950 metaphor sentences retrieved from a metaphor database website and (3) a corpus of 1500 song lyrics ranging across …
- **SQ, seed 0** (32): The datasets are the Gutenberg dataset, the metaphor dataset and the song lyrics dataset
- **γ=4, seed 0** (77): The datasets used are: (1) A corpus of 7400 classical and contemporary English poems, (2) a corpus of 14950 metaphoric sentences retrieved from a metaphor database website and (3) a corpus of 1500 song lyrics.

### multifieldqa_en_val 90% — câu #45 — Δ bo_bia TB 1 seed: +44.9
- **Đáp án:** The specific-heat ratio affects the average motion of the bubble. The bubbles with smaller specific-heat ratios have slower average motion.
- **Full KV** (55): The smaller the specific-heat ratio, the slower average motion.
- **SQ, seed 0** (11): The smaller the specific-heat-ratio-ratio
- **γ=4, seed 0** (56): The smaller the specific-heat-heat ratio, the average motion of the bubble is slower.

### multifieldqa_en_val 70% — câu #8 — Δ bo_bia TB 1 seed: +44.4
- **Đáp án:** Margaret Way was born in Brisbane and died in Cleveland, Queensland, Australia.
- **Full KV** (29): Brisbane, Queensland
- **SQ, seed 0** (0): Bris a writer
- **γ=4, seed 0** (44): Bris a proliving in Cleveland, Queensland, Australia

### qasper_val 70% — câu #55 — Δ bo_bia TB 1 seed: +43.7
- **Đáp án:** A process of training a model when selected unlabeled samples are annotated on each iteration. | Active learning is a process that selectively determines which unlabeled samples for a machine learning model should be ann …
- **Full KV** (49): Active learning is a machine learning technique that iteratively selects samples from a set of unlabeled data and asks for their labels.
- **SQ, seed 0** (29): Active learning is a method for reducing annotation costs for text classification
- **γ=4, seed 0** (72): Active learning is a technique that iteratively trains machine learning models by selectively determining which unlabeled samples should be annotated.

### qasper_val 70% — câu #142 — Δ bo_bia TB 1 seed: +42.8
- **Đáp án:**  ambiguous words, unknown words | lacks of complete review approaches, datasets and toolkits 
- **Full KV** (28): According to our observation, we found that is lacks of complete review approaches, datasets and toolkits which we recently used in Vietnamese word segmentation. A all sided review of word segmentation will help next stu …
- **SQ, seed 0** (4): According to our observation, there are several limitations in existing Vietnamese word segmentation systems. Firstly, there is no a large corpus for training and testing. Secondly, there is no a large corpus for trainin …
- **γ=4, seed 0** (47): According to our observation, there is a lack of complete review approaches, datasets and toolkits which we recently used in Vietnamese word segmentation.

### qasper_val 80% — câu #118 — Δ bo_bia TB 1 seed: +40.0
- **Đáp án:** Intelligence Squared Debates | “Intelligence Squared Debates” (IQ2 for short)
- **Full KV** (40): Oxford-style debates
- **SQ, seed 0** (0): Oxford-debates
- **γ=4, seed 0** (40): Oxford-style debates

### narrativeqa_val 70% — câu #75 — Δ bo_bia TB 1 seed: +40.0
- **Đáp án:** On the bus | On a bus to Miami.
- **Full KV** (29): In the back seat of the bus.
- **SQ, seed 0** (0): In the back seat farthest back, wider than the others.
- **γ=4, seed 0** (40): In the back seat farthanks to the bus

### γ kém hơn nhiều nhất (10 câu)

### narrativeqa_val 70% — câu #113 — Δ bo_bia TB 1 seed: -100.0
- **Đáp án:** Nineteen years | 19
- **Full KV** (100): 19
- **SQ, seed 0** (100): 19
- **γ=4, seed 0** (0): 16

### narrativeqa_val 70% — câu #30 — Δ bo_bia TB 1 seed: -100.0
- **Đáp án:** Balthus | A scout and Balthus.
- **Full KV** (100): Balthus
- **SQ, seed 0** (100): Balthus
- **γ=4, seed 0** (0): Balthub

### qasper_val 80% — câu #93 — Δ bo_bia TB 1 seed: -88.9
- **Đáp án:** Task 1: Quora Duplicate Question Pair Detection, Task 2: Ranking questions | Quora Duplicate Question Pair Detection, Ranking questions in Bing's People Also Ask
- **Full KV** (67): The conflict method is tested on the task of duplicate question detection and ranking questions in Bing's People Also Ask.
- **SQ, seed 0** (89): The tasks 1) Quora Duplicate Question Pair Detection 2) Ranking questions in Bing's People Also Ask
- **γ=4, seed 0** (0): The tasks are pair-level classification tasks.

### narrativeqa_val 70% — câu #196 — Δ bo_bia TB 1 seed: -80.0
- **Đáp án:** The Ural mountains | Ural Mountains.
- **Full KV** (0): In the Urals.
- **SQ, seed 0** (80): In the Ural Mountains
- **γ=4, seed 0** (0): In the Urales

### narrativeqa_val 80% — câu #0 — Δ bo_bia TB 1 seed: -71.4
- **Đáp án:** He is a member of the British House of Commons. | member of the house of commons
- **Full KV** (0): Under-Secretary for Foreign Affairs
- **SQ, seed 0** (71): Under-Sir Robert Chiltern is a member of the House of Commons.
- **γ=4, seed 0** (0): Under-Siron the stair

### narrativeqa_val 70% — câu #70 — Δ bo_bia TB 1 seed: -66.7
- **Đáp án:** Sunnybrook Farm | Sunnybrook Farm
- **Full KV** (100): Sunnybrook Farm
- **SQ, seed 0** (67): Sunnybrook
- **γ=4, seed 0** (0): Sunny

### qasper_val 90% — câu #4 — Δ bo_bia TB 1 seed: -66.7
- **Đáp án:** $3,209$ reviews  | $3,209$ reviews about 553 different cars from 49 different car manufacturers
- **Full KV** (67): 3209
- **SQ, seed 0** (67): 3,209
- **γ=4, seed 0** (0): 3,20909

### qasper_val 80% — câu #174 — Δ bo_bia TB 1 seed: -66.7
- **Đáp án:** German–English
- **Full KV** (6): The IWSLT German–English spoken-domain translation dataset consists of 209,772 sentence pairs of parallel training data from transcribed TED and TEDx presentations, with a mean sentence length of 103 characters for Germa …
- **SQ, seed 0** (67): The IWSLT German–English
- **γ=4, seed 0** (0): The IWSLT

### multifieldqa_en_val 70% — câu #16 — Δ bo_bia TB 1 seed: -64.7
- **Đáp án:** The normalized least mean square (NLMS) algorithm.
- **Full KV** (86): The normalized least mean square (NLMS) algorithm is engaged
- **SQ, seed 0** (100): The normalized least mean square (NLMS) algorithm.
- **γ=4, seed 0** (35): The normalized least mean square-partial parallel interference cancelation (NLMS-PPIC) method is engaged.

### multifieldqa_en_val 80% — câu #9 — Δ bo_bia TB 1 seed: -60.0
- **Đáp án:** Lasa, Gitastrophe, and Shadoks.
- **Full KV** (100): Lasa, Gitastrophe, and Shadoks
- **SQ, seed 0** (100): Lasa. Gitastrophe, and Shadoks
- **γ=4, seed 0** (40): Lasa.

