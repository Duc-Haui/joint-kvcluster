# So với Full KV — tập val, γ = 4, seed 0 1 2

- Full KV: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_baseline/LLaMA-2-7B-32K_baseline`
- SQ (γ=0) seed 0: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s0_bgt`
- SQ (γ=0) seed 1: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s1_bgt`
- SQ (γ=0) seed 2: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g0_s2_bgt`
- γ=4: `/home/mtahackathon/Desktop/DucDang/SqueezedAttention-main/SqueezedAttention-main/LongBench/pred_E1_b0_g4_s<seed>_bgt_gl0-1`

## 1. F1 chuẩn LongBench (không cắt), TB các seed

| Tập | Nén | Full KV | SQ | γ=4 | SQ − Full | γ − Full | SQ giữ | γ giữ |
|---|---|---|---|---|---|---|---|---|
| qasper_val | 70% | 12.74 | 10.65 | 11.31 | -2.09 | -1.43 | 84% | 89% |
| qasper_val | 80% | 12.74 | 10.32 | 10.03 | -2.42 | -2.70 | 81% | 79% |
| qasper_val | 90% | 12.74 | 8.20 | 9.09 | -4.54 | -3.65 | 64% | 71% |
| narrativeqa_val | 70% | 16.49 | 12.59 | 13.66 | -3.91 | -2.83 | 76% | 83% |
| narrativeqa_val | 80% | 16.49 | 12.16 | 12.03 | -4.34 | -4.46 | 74% | 73% |
| narrativeqa_val | 90% | 16.49 | 12.07 | 12.80 | -4.42 | -3.70 | 73% | 78% |
| multifieldqa_en_val | 70% | 32.99 | 27.72 | 27.50 | -5.27 | -5.49 | 84% | 83% |
| multifieldqa_en_val | 80% | 32.99 | 25.48 | 23.81 | -7.51 | -9.17 | 77% | 72% |
| multifieldqa_en_val | 90% | 32.99 | 22.33 | 25.86 | -10.65 | -7.13 | 68% | 78% |
| **TB 9 ô** | | 20.74 | 15.72 | 16.23 | -5.02 | -4.51 | 76% | 78% |

## 2. Độ giống Full KV (F1 với câu trả lời Full KV, cả hai cắt `bo_bia`)

| Tập | Nén | SQ giống Full | γ=4 giống Full | Δ (γ − SQ) | CI 95% |
|---|---|---|---|---|---|
| qasper_val | 70% | 51.3 | 57.9 | +6.60 | [+3.99; +9.16] |
| qasper_val | 80% | 43.1 | 48.6 | +5.51 | [+3.35; +7.66] |
| qasper_val | 90% | 40.0 | 45.5 | +5.55 | [+2.92; +8.36] |
| narrativeqa_val | 70% | 56.2 | 63.7 | +7.51 | [+5.46; +9.75] |
| narrativeqa_val | 80% | 51.6 | 54.7 | +3.13 | [+1.22; +5.18] |
| narrativeqa_val | 90% | 49.6 | 54.1 | +4.49 | [+2.26; +6.71] |
| multifieldqa_en_val | 70% | 51.9 | 56.2 | +4.25 | [+0.51; +8.66] |
| multifieldqa_en_val | 80% | 45.2 | 47.1 | +1.90 | [-0.85; +4.93] |
| multifieldqa_en_val | 90% | 42.3 | 45.2 | +2.94 | [-1.90; +7.58] |
| **TB 9 ô** | | | | **+4.66** | [+3.62; +5.64] |

Dương = câu trả lời của γ giống câu trả lời của Full KV hơn SQ.

## 3. Các câu tạo ra mức chênh `bo_bia` (γ − SQ)

Tổng 1350 câu-ô: 373 câu γ tốt hơn, 265 câu γ kém hơn, 712 câu bằng nhau. Câu trả lời in ra là seed 0 (đã cắt); Δ là TB các seed.

### γ tốt hơn nhiều nhất (20 câu)

### qasper_val 90% — câu #4 — Δ bo_bia TB 3 seed: +66.7
- **Đáp án:** $3,209$ reviews  | $3,209$ reviews about 553 different cars from 49 different car manufacturers
- **Full KV** (67): 3209
- **SQ, seed 0** (0): 3,20909
- **γ=4, seed 0** (67): 3,209

### narrativeqa_val 70% — câu #196 — Δ bo_bia TB 3 seed: +63.3
- **Đáp án:** The Ural mountains | Ural Mountains.
- **Full KV** (0): In the Urals.
- **SQ, seed 0** (0): In the Uraland
- **γ=4, seed 0** (80): In the Ural Mountains

### qasper_val 70% — câu #37 — Δ bo_bia TB 3 seed: +52.8
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text,  …
- **Full KV** (53): The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. It contains over 45,000 scholarly articles, including over 33,000 with f …
- **SQ, seed 0** (14): The COVID-19 is an open-access online database of medical images, teaching cases, and clinical topics. It contains more than 90000 topics, 5900000 images from 1200000 patient cases.
- **γ=4, seed 0** (75): The COVID-19 dataset is an open-access dataset that contains over 45,0000 scholarly articles, including over 33,0000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses.

### narrativeqa_val 80% — câu #113 — Δ bo_bia TB 3 seed: +44.4
- **Đáp án:** Nineteen years | 19
- **Full KV** (100): 19
- **SQ, seed 0** (0): 160
- **γ=4, seed 0** (100): 19

### narrativeqa_val 70% — câu #41 — Δ bo_bia TB 3 seed: +44.4
- **Đáp án:** The 18th century. | 18th century
- **Full KV** (100): 18th century
- **SQ, seed 0** (100): 18th century
- **γ=4, seed 0** (67): 18th

### multifieldqa_en_val 90% — câu #20 — Δ bo_bia TB 3 seed: +43.3
- **Đáp án:** 23 September.
- **Full KV** (9): 23 September 2017
 Title: A great book for the beginner
Review: This book is a great book for the beginner. It is easy to understand and has a lot of good examples. I would recommend this book to anyone who is just start …
- **SQ, seed 0** (0): 237
- **γ=4, seed 0** (0): 237

### qasper_val 80% — câu #93 — Δ bo_bia TB 3 seed: +42.7
- **Đáp án:** Task 1: Quora Duplicate Question Pair Detection, Task 2: Ranking questions | Quora Duplicate Question Pair Detection, Ranking questions in Bing's People Also Ask
- **Full KV** (67): The conflict method is tested on the task of duplicate question detection and ranking questions in Bing's People Also Ask.
- **SQ, seed 0** (0): The tasks are pair-level classification tasks.
- **γ=4, seed 0** (89): The tasks 1) Quora Duplicate Question Pair Detection 2) Ranking questions in Bing's People Also Ask

### qasper_val 90% — câu #163 — Δ bo_bia TB 3 seed: +42.6
- **Đáp án:** CSAT dataset, 20 newsgroups, Fisher Phase 1 corpus | CSAT dataset , 20 newsgroups, Fisher Phase 1 corpus
- **Full KV** (62): 20 newsgroups, Fisher, and CSAT.
- **SQ, seed 0** (0): 20.6.
- **γ=4, seed 0** (0): 20.6.

### qasper_val 90% — câu #131 — Δ bo_bia TB 3 seed: +40.5
- **Đáp án:** LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets | Top-$k$ replies, likes, or re-tweets, FacTweet (tweet-level), …
- **Full KV** (100): LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets.
- **SQ, seed 0** (11): LR
- **γ=4, seed 0** (27): LRumor + All Features (tweet-level)

### narrativeqa_val 90% — câu #176 — Δ bo_bia TB 3 seed: +39.7
- **Đáp án:** East Harlem in New York City. | East Harlem in New York City
- **Full KV** (50): East Harlem
- **SQ, seed 0** (10): East Harlem.
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
<br>
- **γ=4, seed 0** (50): East Harlem.

### qasper_val 80% — câu #188 — Δ bo_bia TB 3 seed: +39.2
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower contexts via peephole connections
- **Full KV** (20): The baselines are plain stacked LSTMs.
- **SQ, seed 0** (25): The baseline is a plain stacked LSTMs, and the other is a model with different INLINEFORM0 , INLINEFORM1 , INLINEFORM2 , INLINEFORM3 , INLINEFORM4 , INLINEFORM5 , INLINEFORM6 , INLINEFORM7 , INLINEFORM8 , INLINEFORM9 , I …
- **γ=4, seed 0** (78): The baselines are plain stacked LSTMs, models with different INLINEFORM0, models without INLINEFORM1, and models that integrate lower contexts via peephole connections.

### qasper_val 70% — câu #140 — Δ bo_bia TB 3 seed: +33.3
- **Đáp án:** 244 | 244 
- **Full KV** (100): 244
- **SQ, seed 0** (0): 24
- **γ=4, seed 0** (0): 24

### qasper_val 70% — câu #170 — Δ bo_bia TB 3 seed: +33.3
- **Đáp án:** BIBREF26  | BIBREF26
- **Full KV** (100): BIBREF26
- **SQ, seed 0** (100): BIBREF26
- **γ=4, seed 0** (100): BIBREF26

### qasper_val 90% — câu #140 — Δ bo_bia TB 3 seed: +33.3
- **Đáp án:** 244 | 244 
- **Full KV** (100): 244
- **SQ, seed 0** (0): 2444
- **γ=4, seed 0** (100): 244

### narrativeqa_val 70% — câu #30 — Δ bo_bia TB 3 seed: +33.3
- **Đáp án:** Balthus | A scout and Balthus.
- **Full KV** (100): Balthus
- **SQ, seed 0** (0): Balthoutside the river.
- **γ=4, seed 0** (100): Balthus

### qasper_val 80% — câu #32 — Δ bo_bia TB 3 seed: +32.9
- **Đáp án:** A corpus of 740 classical and contemporary English poems,  a corpus of 14950 metaphor sentences retrieved from a metaphor database website , a corpus of 1500 song lyrics ranging across genres, Gutenberg dataset  | (1) A  …
- **Full KV** (89): The datasets used are: (1) A corpus of 740 classical and contemporary English poems, (2) a corpus of 14950 metaphor sentences retrieved from a metaphor database website and (3) a corpus of 1500 song lyrics ranging across …
- **SQ, seed 0** (0): The datasets are used
- **γ=4, seed 0** (32): The datasets are the Gutenberg dataset, the metaphor dataset and the song lyrics dataset

### qasper_val 90% — câu #160 — Δ bo_bia TB 3 seed: +32.5
- **Đáp án:** De-En, Ja-En, Ro-En
- **Full KV** (0): The paper explores three language pairs: German-English, Japanese-English, and Russian-English.
- **SQ, seed 0** (0): The paper explores the language pairs.
- **γ=4, seed 0** (0): The language pairs explored in this paper are German-English, Ja-English, and Ro-English, and German-English.

### narrativeqa_val 70% — câu #36 — Δ bo_bia TB 3 seed: +31.1
- **Đáp án:** DIck Forrest | Dick Forrest
- **Full KV** (100): Dick Forrest
- **SQ, seed 0** (67): Dick Forrest of the story
- **γ=4, seed 0** (100): Dick Forrest

### qasper_val 80% — câu #136 — Δ bo_bia TB 3 seed: +30.7
- **Đáp án:** Asian Scientific Paper Excerpt Corpus (ASPEC) BIBREF0, NTCIR PatentMT Parallel Corpus BIBREF1 | Asian Scientific Paper Excerpt Corpus, NTCIR PatentMT Parallel Corpus 
- **Full KV** (75): The encoder-decoder-reconstructor was trained on the Asian Scientific Paper Excerpt Corpus (ASPEC) and the NTCIR PatentMT Parallel Corpus.
- **SQ, seed 0** (40): The Asian Scientificial Scientifical Paper Corpus Excerc
- **γ=4, seed 0** (71): The Asian Scientific corpus Excerpt Corpus

### qasper_val 80% — câu #54 — Δ bo_bia TB 3 seed: +30.5
- **Đáp án:** DSTC2 | The manual transcriptions of the DSTC2 training set 
- **Full KV** (100): DSTC2
- **SQ, seed 0** (14): DSTCross-model is trained on a corpus of 160009 dialogues.
- **γ=4, seed 0** (6): DSTCross-model evaluation is performed i.e. training on one simulator and testing on the other. Furthermore, the trained policies are tested on real users. In both evaluation tasks the NUS outperformed the ABUS.

### γ kém hơn nhiều nhất (10 câu)

### qasper_val 70% — câu #0 — Δ bo_bia TB 3 seed: -52.7
- **Đáp án:** the Carnegie Mellon Pronouncing Dictionary BIBREF12, the multilingual pronunciation corpus collected by deri2016grapheme , ranscriptions extracted from Wiktionary | multilingual pronunciation corpus collected by deri2016 …
- **Full KV** (91): The multilingual pronunciation corpus collected by
- **SQ, seed 0** (83): The multilingual pronunciation corpus collected by ostling2017continuous.
- **γ=4, seed 0** (12): The multilingual pronunciation corpus collected by: in the German examples in Table TABREF11 , the raw German symbols and are both converted to . This is useful because the in Ansbach and the in Kaninchen are instances o …

### multifieldqa_en_val 70% — câu #42 — Δ bo_bia TB 3 seed: -41.3
- **Đáp án:** Decorrelating the data before running the PLS algorithm improves the performance of the algorithm.
- **Full KV** (38): The decorrelation of the data is a necessary condition for the PLS algorithm to work.
- **SQ, seed 0** (71): The decorrelationship of the data before running the PLS algorithm.
- **γ=4, seed 0** (6): The decorrelationship between the true channel diameter on the test set and the prediction on the same test set based on raw (grey) and decorrelated data (black).

### qasper_val 90% — câu #170 — Δ bo_bia TB 3 seed: -33.3
- **Đáp án:** BIBREF26  | BIBREF26
- **Full KV** (100): BIBREF26
- **SQ, seed 0** (100): BIBREF26
- **γ=4, seed 0** (100): BIBREF26

### qasper_val 90% — câu #108 — Δ bo_bia TB 3 seed: -32.8
- **Đáp án:** Yes
- **Full KV** (100): yes
- **SQ, seed 0** (100): yes
- **γ=4, seed 0** (100): yes

### multifieldqa_en_val 70% — câu #8 — Δ bo_bia TB 3 seed: -29.6
- **Đáp án:** Margaret Way was born in Brisbane and died in Cleveland, Queensland, Australia.
- **Full KV** (29): Brisbane, Queensland
- **SQ, seed 0** (44): Bris a proliving in Cleveland, Queensland, Australia
- **γ=4, seed 0** (0): Bris a writer

### qasper_val 80% — câu #117 — Δ bo_bia TB 3 seed: -26.9
- **Đáp án:** F1 scores of 85.99 on the DL-PS data,  75.15 on the EC-MT data and 71.53 on the EC-UQ data | F1 of 85.99 on the DL-PS dataset (dialog domain); 75.15 on EC-MT and 71.53 on EC-UQ (e-commerce domain)
- **Full KV** (50): The proposed system achieves 91.2% F1 on the DL-PS dataset, 86.6% F1 on the EC-MT dataset, and 88.6% F1 on the EC-UQ dataset.
- **SQ, seed 0** (40): The proposed system achieves the best performance on the DL-PS dataset, and outperforms the strong baseline system on the EC-MT and EC-UQ datasets.
- **γ=4, seed 0** (0): The proposed system achieves better performances than strong baseline systems.

### qasper_val 80% — câu #37 — Δ bo_bia TB 3 seed: -26.0
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text,  …
- **Full KV** (53): The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. It contains over 45,000 scholarly articles, including over 33,000 with f …
- **SQ, seed 0** (48): The COVID-1. In response to the COVID-19 pandemic, the White House and a coalition of research groups prepared the CORD-19 dataset. It contains over 45,0000 scholarly articles, including over 33,0000 with full text, abou …
- **γ=4, seed 0** (14): The COVID-19 is an infectious disease that has affected more than one million individuals all over the world and caused more than 55,0000 deaths, as of April 3 in 202020.

### multifieldqa_en_val 90% — câu #9 — Δ bo_bia TB 3 seed: -25.7
- **Đáp án:** Lasa, Gitastrophe, and Shadoks.
- **Full KV** (100): Lasa, Gitastrophe, and Shadoks
- **SQ, seed 0** (100): Lasa. Gitastrophe, and Shadoks
- **γ=4, seed 0** (40): Lasa.

### narrativeqa_val 90% — câu #0 — Δ bo_bia TB 3 seed: -25.2
- **Đáp án:** He is a member of the British House of Commons. | member of the house of commons
- **Full KV** (0): Under-Secretary for Foreign Affairs
- **SQ, seed 0** (0): Under-Siron a single phrase-
- **γ=4, seed 0** (0): Under-Sir Robert Chilton's Butler to Sir Robert Chiltern

### qasper_val 70% — câu #136 — Δ bo_bia TB 3 seed: -24.0
- **Đáp án:** Asian Scientific Paper Excerpt Corpus (ASPEC) BIBREF0, NTCIR PatentMT Parallel Corpus BIBREF1 | Asian Scientific Paper Excerpt Corpus, NTCIR PatentMT Parallel Corpus 
- **Full KV** (75): The encoder-decoder-reconstructor was trained on the Asian Scientific Paper Excerpt Corpus (ASPEC) and the NTCIR PatentMT Parallel Corpus.
- **SQ, seed 0** (67): The Asian Scientificial Scientific Paper Excerpt Corpus
- **γ=4, seed 0** (67): The Asian Scientific Paper Excerpt Corpus (ASPEC)

