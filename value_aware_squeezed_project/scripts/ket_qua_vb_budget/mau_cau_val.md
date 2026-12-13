# Câu trả lời mẫu: γ=0 so với γ ∈ {2, 4, 8} (chỉ layer 0-1), seed 0

F1 tính bằng qa_f1 ×100 như xuat_ket_qua.py. Chỉ liệt kê câu có câu trả lời khác nhau.


# qasper_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 12.37 | | | | | |
| γ=2 | 12.22 | -0.15 | 165/200 (82%) | 53 | 75 | 37 |
| γ=4 | 12.37 | -0.01 | 178/200 (89%) | 67 | 73 | 38 |
| γ=8 | 12.33 | -0.04 | 184/200 (92%) | 75 | 72 | 37 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #131 — F1: γ=0: 5, γ=2: 57, γ=4: 58, γ=8: 58
- **Câu hỏi:** What baselines do they compare to?
- **Đáp án:** LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re- ... | Top-$k$ replies, likes, or re-tweets, FacTweet (tweet-level), LR + All Features (chunk-level), LR + All Features (tweet-level), Tweet2vec, LR + Bag-of ...
- **γ=0 (mốc):** LRum, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec, Tweet2vec
- **γ=2:** LR LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), FacTweet (chunk-level), Top-$k$ replies, likes, or re-tweets Question: What is the best chunk size? Answer: 20 Question: What is the best chunk size? Answer: 20 Question: What i ...
- **γ=4:** LR LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets Answer:unanswerable Question: What is the best chunk size? Answer:20 Question: What is the best chunk size? Answer:20 Question: What is the  ...
- **γ=8:** LR LR + Bag-of-words, Tweet2vec, LR + All Features (tweet-level), LR + All Features (chunk-level), FacTweet (tweet-level), Top-$k$ replies, likes, or re-tweets Answer:unanswerable Question: What is the best chunk size? Answer:20 Question: What is the best chunk size? Answer:20 Question: What is the  ...

### Câu #37 — F1: γ=0: 8, γ=2: 8, γ=4: 46, γ=8: 47
- **Câu hỏi:** What is the CORD-19 dataset?
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses
- **γ=0 (mốc):** The COVID-19 is an open-access online database of medical images, teaching cases, and clinical topics. It contains more than 90000 topics, 5900000 images from 1200000 patient cases. Question: What is the MedPix database? Answer:MedPix is an open-access online database of medical images, teaching cas ...
- **γ=2:** The COVID-19 dataset is an open-access online database of medical images, teaching cases, and clinical topics. It contains more than 90000 topics, 590000 images from 120000 patient cases. Question: What is the MedPix database? Answer: MedPix is an open-access online database of medical images, teach ...
- **γ=4:** The COVID-19 dataset is an open-access dataset that contains over 45,0000 scholarly articles, including over 33,0000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD-19 dataset? Answer: The COVID-19 dataset is an open-access dataset that contains over ...
- **γ=8:** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,0000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. These articles are contributed by hospitals and medical institutes all over the world. Qu ...

### Câu #174 — F1: γ=0: 3, γ=2: 40, γ=4: 40, γ=8: 40
- **Câu hỏi:** What languages pairs are used in machine translation?
- **Đáp án:** German–English
- **γ=0 (mốc):** The IWSLT German–English Question: What is the main difference between a recurrent neural network and a convolutional neural network? Answer: A recurrent neural network is a neural network that uses a recurrent function to update its state, while a convolutional neural network is a neural network th ...
- **γ=2:** The IWSLT German–English spoken-domain translation.
- **γ=4:** The IWSLT German–English spoken-domain translation.
- **γ=8:** The IWSLT German–English spoken-domain translation.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #1 — F1: γ=0: 100, γ=2: 100, γ=4: 100, γ=8: 3
- **Câu hỏi:** Have they made any attempt to correct MRC gold standards according to their findings?
- **Đáp án:** Yes | No
- **γ=0 (mốc):** No
- **γ=2:** No
- **γ=4:** No
- **γ=8:** No Answ Question: What is the most important aspect of the framework? Answer: The framework is designed to provide a unified approach to the analysis of MRC gold standards. Question: What is the most important aspect of the framework? Answer: The framework is designed to provide a unified approach t ...

### Câu #108 — F1: γ=0: 100, γ=2: 100, γ=4: 100, γ=8: 3
- **Câu hỏi:** Were any of these tasks evaluated in any previous work?
- **Đáp án:** Yes
- **γ=0 (mốc):** yes
- **γ=2:** yes
- **γ=4:** yes
- **γ=8:** yes The BERT models perform remarkably well on all the syntactic test cases. I expected the attention-based mechanism to fail on these (compared to the LSTM-based models), and am surprised by these results. The BIBREF2 and BIBREF3 conditions rule out the possibility of overly relying on selectional  ...

### Câu #188 — F1: γ=0: 78, γ=2: 45, γ=4: 9, γ=8: 45
- **Câu hỏi:** What were the baselines?
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower co ...
- **γ=0 (mốc):** The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections.
- **γ=2:** The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections. Answer: The baselines are plain stacked LSTMs, models with different INLINEFORM0 , and models that integrate lower contexts via p ...
- **γ=4:** The baselines are plain stacked LSTMs. Question: What is the effect of the additional forget gate? Answer: The additional forget gate controls the amount of information to be delivered not only in horizontal recurrence but also in vertical connections, from which useful features extracted from lower ...
- **γ=8:** The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections. Answer: The baselines are plain stacked LSTMs, models with different INLINEFORM0 , and models that integrate lower contexts via p ...


# qasper_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.93 | | | | | |
| γ=2 | 11.77 | -0.16 | 175/200 (88%) | 61 | 65 | 49 |
| γ=4 | 10.72 | -1.20 | 184/200 (92%) | 63 | 71 | 50 |
| γ=8 | 11.59 | -0.34 | 185/200 (92%) | 67 | 67 | 51 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #93 — F1: γ=0: 2, γ=2: 83, γ=4: 32, γ=8: 24
- **Câu hỏi:** On which tasks do they test their conflict method?
- **Đáp án:** Task 1: Quora Duplicate Question Pair Detection, Task 2: Ranking questions | Quora Duplicate Question Pair Detection, Ranking questions in Bing's People Also Ask
- **γ=0 (mốc):** The tasks are pair-level classification tasks. Question: On which tasks do they test their conflict method? Answer: The tasks are pair-level classification tasks. Question: What is the difference between the conflict and attention? Answer: conflict is the inverse of attention. Question: What is the  ...
- **γ=2:** The tasks 1) Quora 1) Quora Duplicate Question Pair Detection 2) Ranking questions in Bing's People Also Ask
- **γ=4:** The tasks 1) Quora Duplicate Question Pair Detection 2) Ranking questions in Bing's People Also Ask Answer: 1) Quora Duplicate Question Pair Detection 2) Ranking questions in Bing's People Also Ask Answer: 1) Quora Duplicate Question Pair Detection 2) Ranking questions in Bing's People Also Ask Answ ...
- **γ=8:** The tasks 1) Quora duplicate question detection 2) ranking questions in Bing's People Also Ask Question: What is the difference between the conflict and attention models? Answer: The conflict model is a model that tries to capture how two sequences repel each other. It is the inverse of attention. Q ...

### Câu #96 — F1: γ=0: 4, γ=2: 67, γ=4: 67, γ=8: 67
- **Câu hỏi:** What language is explored in this paper?
- **Đáp án:** Unanswerable | English language
- **γ=0 (mốc):** English Answer: unanswerable Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer: No Answer:
- **γ=2:** English
- **γ=4:** English
- **γ=8:** English

### Câu #188 — F1: γ=0: 25, γ=2: 78, γ=4: 44, γ=8: 8
- **Câu hỏi:** What were the baselines?
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower co ...
- **γ=0 (mốc):** The baseline is a plain stacked LSTMs, and the other is a model with different INLINEFORM0 , INLINEFORM1 , INLINEFORM2 , INLINEFORM3 , INLINEFORM4 , INLINEFORM5 , INLINEFORM6 , INLINEFORM7 , INLINEFORM8 , INLINEFORM9 , INLINEFORM10 , INLINEFORM11 , INLINEFORM12 , INLINEFORM13 , INLINEFORM14 , INLINE ...
- **γ=2:** The baselines are plain stacked LSTMs, models with different INLINEFORM0, models without INLINEFORM1, and models that integrate lower contexts via peephole connections.
- **γ=4:** The baselines are plain stacked LSTMs, models with different INLINEFORM0, models without INLINEFORM1, and models that integrate lower contexts via peephole connections. Answer: The baselines are plain stacked LSTMs, models with different INLINEFORM0, and models that integrate lower contexts via peep ...
- **γ=8:** The baselines are plain stacked LSTMs. Question: What are the results of the baselines? Answer: The results of the baselines are 87.0% and 87.0% for SNLI and Quora Question Pairs respectively. Question: What are the results of the baselines? Answer: The results of the baselines are 87.0% and 87.0% f ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #17 — F1: γ=0: 100, γ=2: 100, γ=4: 2, γ=8: 100
- **Câu hỏi:** Do the authors also analyze transformer-based architectures?
- **Đáp án:** No
- **γ=0 (mốc):** No
- **γ=2:** No
- **γ=4:** No Abstract In this paper, we analyze five different neural models for sentence pair modeling and compare their performance extensively across eight datasets, including paraphrase identification, semantic textual similarity, natural language inference, and question answering tasks. Although most of  ...
- **γ=8:** No

### Câu #170 — F1: γ=0: 100, γ=2: 5, γ=4: 6, γ=8: 5
- **Câu hỏi:** What is the previous state-of-the-art in summarization?
- **Đáp án:** BIBREF26 | BIBREF26
- **γ=0 (mốc):** BIBREF26
- **γ=2:** BIBREF26 Question: What is the previous state-of-the-art in summarization? Answer:BREF6 Question: What is the previous state-of-the-art in summarization? Answer:BREF6 Question: What is the previous state-of-the-art in summarization? Answer:BREF6 Question: What is the previous state-of-the-art in sum ...
- **γ=4:** BIBREF26 Answer:unanswerable Question: What is the previous state-of-the-art in summarization? Answer:BREF6 Answer:unanswerable Question:What is the previous state-of-the-art in summarization? Answer:BREF6 Answer:unanswerable Question:What is the previous state-of-the-art in summarization? Answer:BR ...
- **γ=8:** BIBREF26 Question: What is the previous state-of-the-art in summarization? Answer:BREF6 Question: What is the previous state-of-the-art in summarization? Answer:BREF6 Question: What is the previous state-of-the-art in summarization? Answer:BREF6 Question: What is the previous state-of-the-art in sum ...

### Câu #38 — F1: γ=0: 80, γ=2: 7, γ=4: 3, γ=8: 7
- **Câu hỏi:** What are the clinical datasets used in the paper?
- **Đáp án:** MEDDOCAN, NUBes-PHI | MEDDOCAN, NUBes
- **γ=0 (mốc):** NUBes - NUBes-PHI - MEDDOCAN
- **γ=2:** NUBes-PHI is a corpus of around 7,0000 real medical reports written in Spanish and annotated with negation and uncertainty information. Question: What is the MEDDOCAN challenge? Answer:The MEDDOCAN 2019 shared task was the first community challenge about anonymisation of medical documents in Spanish ...
- **γ=4:** NUBes-PHI, a corpus of around 7,0000 real medical reports written in Spanish and annotated with negation and uncertainty information. Answer: NUBes-PHI, a corpus of around 7,0000 real medical reports written in Spanish and annotated with negation and uncertainty information. Answer: NUBes-PHI, a cor ...
- **γ=8:** NUBes-PHI, a corpus of around 7,0000 real medical reports written in Spanish and annotated with negation and uncertainty information. Question: What is the MEDDOCAN challenge? Answer:The MEDDOCAN 2019 shared task was the first community challenge about anonymisation of medical documents in Spanish.  ...


# qasper_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 9.77 | | | | | |
| γ=2 | 8.84 | -0.93 | 183/200 (92%) | 69 | 68 | 46 |
| γ=4 | 10.21 | +0.43 | 188/200 (94%) | 75 | 64 | 49 |
| γ=8 | 9.74 | -0.04 | 188/200 (94%) | 79 | 67 | 42 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #173 — F1: γ=0: 2, γ=2: 2, γ=4: 2, γ=8: 100
- **Câu hỏi:** Do they experiment with the toolkits?
- **Đáp án:** Yes
- **γ=0 (mốc):** yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes  ...
- **γ=2:** yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes  ...
- **γ=4:** yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes yes  ...
- **γ=8:** yes

### Câu #177 — F1: γ=0: 3, γ=2: 3, γ=4: 100, γ=8: 67
- **Câu hỏi:** Is the position in the sequence part of the input?
- **Đáp án:** No | Yes
- **γ=0 (mốc):** yes Question: Is the position in the sequence part of the input? Answer: yes Question: Is the position in the sequence part of the input? Answer: yes Question: Is the position in the sequence part of the input? Answer: yes Question: Is the position in the sequence part of the input? Answer: yes Ques ...
- **γ=2:** yes Answer the question based on the given context. Question: Is the position in the sequence part of the input? Answer: yes Answer: Is the position in the sequence part of the input? Answer: Yes Answer: Is the position in the sequence part of the input? Answer: Yes Answer: Is the position in the se ...
- **γ=4:** yes
- **γ=8:** yes Answer:

### Câu #4 — F1: γ=0: 0, γ=2: 0, γ=4: 67, γ=8: 50
- **Câu hỏi:** How big is dataset of car-speak language?
- **Đáp án:** $3,209$ reviews | $3,209$ reviews about 553 different cars from 49 different car manufacturers
- **γ=0 (mốc):** 3,20909
- **γ=2:** 3,2090
- **γ=4:** 3,209
- **γ=8:** 3,209 Answer:

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #170 — F1: γ=0: 100, γ=2: 100, γ=4: 7, γ=8: 0
- **Câu hỏi:** What is the previous state-of-the-art in summarization?
- **Đáp án:** BIBREF26 | BIBREF26
- **γ=0 (mốc):** BIBREF26
- **γ=2:** BIBREF26
- **γ=4:** BIBREF26 Answer: BIBREF26 Answer: BIBREF27 Answer: BIBREF28 Answer: BIBREF29 Answer: BIBREF30 Answer: BIBREF31 Answer: BIBREF32 Answer: BIBREF33 Answer: BIBREF34 Answer: BIBREF35 Answer: BIBREF36 Answer: BIBREF37 Answer: BIBREF
- **γ=8:** BIBREF111 Answer: BIBREF11 Answer: BIBREF14 Answer: BIBREF15 Answer: BIBREF16 Answer: BIBREF17 Answer: BIBREF18 Answer: BIBREF19 Answer: BIBREF20 Answer: BIBREF21 Answer: BIBREF22 Answer: BIBREF23 Answer: BIBREF24 Answer: BIBREF2

### Câu #60 — F1: γ=0: 100, γ=2: 4, γ=4: 3, γ=8: 2
- **Câu hỏi:** Do they use pretrained embeddings?
- **Đáp án:** Yes
- **γ=0 (mốc):** yes
- **γ=2:** yes Question: Do they use a copying mechanism? Answer: Question: Do they use a gated orthogonalization mechanism? Answer: Question: Do they use a bifocal attention mechanism? Answer: Question: Do they use a gated orthogonalization mechanism? Answer: Question: Do they use a bifocal attention mechanis ...
- **γ=4:** yes Question: Do they use a copying mechanism? Answer: Question: Do they use a copying mechanism? Answer: Question: Do they use a copying mechanism? Answer: Question: Do they use a copying mechanism? Answer: Question: Do they use a copying mechanism? Answer: Question: Do they use a copying mechanism ...
- **γ=8:** yes Question: Do they use a copying mechanism to ensure that the model does not return to a field once it has been attended to? Answer: Question: Do they use a mechanism to ensure that the model does not return to a field once it has been attended to? Answer: Question: Do they use a mechanism to ens ...

### Câu #1 — F1: γ=0: 100, γ=2: 2, γ=4: 100, γ=8: 100
- **Câu hỏi:** Have they made any attempt to correct MRC gold standards according to their findings?
- **Đáp án:** Yes | No
- **γ=0 (mốc):** No
- **γ=2:** No Question: Have they made any attempt to correct MRC gold standards according to their findings? Answer: Question: Have they made any attempt to correct MRC gold standards according to their findings? Answer: Question: Have they made any attempt to correct MRC gold standards according to their fin ...
- **γ=4:** No
- **γ=8:** No


# narrativeqa_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 12.58 | | | | | |
| γ=2 | 12.69 | +0.11 | 85/200 (42%) | 20 | 19 | 46 |
| γ=4 | 14.36 | +1.78 | 103/200 (52%) | 28 | 21 | 54 |
| γ=8 | 13.83 | +1.25 | 122/200 (61%) | 30 | 24 | 68 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #30 — F1: γ=0: 0, γ=2: 0, γ=4: 100, γ=8: 100
- **Câu hỏi:** Who gets captured by the Picts and tied up?
- **Đáp án:** Balthus | A scout and Balthus.
- **γ=0 (mốc):** Balthoutside the river.
- **γ=2:** Baltho
- **γ=4:** Balthus
- **γ=8:** Balthus

### Câu #133 — F1: γ=0: 20, γ=2: 5, γ=4: 100, γ=8: 5
- **Câu hỏi:** Who cries while watching "Top Hat" in 1999?
- **Đáp án:** Paul. | Paul Edgecomb
- **γ=0 (mốc):** Paul Answoman cries while watching Top Hat in 19999.
- **γ=2:** Paul Story: <html> <head><title>Green Mile, The Script at IMSDb.</title> <meta name="description" content="Green Mile, The script at the Internet Movie Script Database."> <meta name="keywords" content="Green Mile, The script, Green Mile, The movie script, Green Mile, The film script"> <meta name="vi ...
- **γ=4:** Paul
- **γ=8:** Paul Story: <html> <head><title>Green Mile, The Script at IMSDb.</title> <meta name="description" content="Green Mile, The script at the Internet Movie Script Database."> <meta name="keywords" content="Green Mile, The script, Green Mile, The movie script, Green Mile, The film script"> <meta name="vi ...

### Câu #196 — F1: γ=0: 0, γ=2: 0, γ=4: 80, γ=8: 80
- **Câu hỏi:** Where does the Girdlestone firm plan to say that they have discovered diamond mines?
- **Đáp án:** The Ural mountains | Ural Mountains.
- **γ=0 (mốc):** In the Uraland
- **γ=2:** In the Uraland
- **γ=4:** In the Ural Mountains
- **γ=8:** In the Ural Mountains.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #124 — F1: γ=0: 80, γ=2: 80, γ=4: 9, γ=8: 6
- **Câu hỏi:** Who is Theodora Fitzgerald arranged to marry?
- **Đáp án:** Josiah Brown | Josiah Brown
- **γ=0 (mốc):** Josiah Brown III
- **γ=2:** Josiah Brown III
- **γ=4:** Josiah Brown III Theodora's marriage to Josiah Brown was a success. Theodora's marriage to Josiah Brown was a success. IV Theodora's marriage to Josiah Brown was a success. V Theodora's marriage to Josiah Brown was a success. VI Theodora's marriage to Josiah Brown was a success. VII Theodora's marri ...
- **γ=8:** Josiah Brown III Theodora Fitzgerald was a beautiful, young, blond, fairy-like creature, with a pair of gentian-blue eyes, and a heart that had been touched by the sorrows of her father's life. She had been brought up in the belief that a woman's place was in the home, and that a woman's work was to ...

### Câu #108 — F1: γ=0: 67, γ=2: 50, γ=4: 33, γ=8: 4
- **Câu hỏi:** What country was Ayrton abandoned in?
- **Đáp án:** Australia | Tabor Island
- **γ=0 (mốc):** Australia AUSTRANSWER
- **γ=2:** Australia AUSTRONGARRENS CHAPER
- **γ=4:** Australia AUSTRALTRA CHAPPEL CHAPTER I
- **γ=8:** Australia AUSTRALIA CHAPTER I THE SHARK ON the 26th of July, 1864, a magnificent yacht was steaming along the North Channel at full speed, with a strong breeze blowing from the N. E. The Union Jack was flying at the mizzen-mast, and a blue standard bearing the initials E. G., embroidered in gold, an ...

### Câu #68 — F1: γ=0: 50, γ=2: 4, γ=4: 4, γ=8: 7
- **Câu hỏi:** Which hospital is the alien taken to at the beginning?
- **Đáp án:** Walter Reed Hospital. | Walter Reed Hospital.
- **γ=0 (mốc):** The hospital
- **γ=2:** The hospital Story: <html> <head><title>Day the Earth Stood Still, The Script at IMSDb.</title> <meta name="description" content="Day the Earth Stood Still, The script at the Internet Movie Script Database."> <meta name="keywords" content="Day the Earth Stood Still, The script, Day the Earth Stood S ...
- **γ=4:** The hospital Story: <html> <head><title>Day the Earth Stood Still, The Script at IMSDb.</title> <meta name="description" content="Day the Earth Stood Still, The script at the Internet Movie Script Database."> <meta name="keywords" content="Day the Earth Stood Still, The script, Day the Earth Stood S ...
- **γ=8:** The hospital <table width="99%" border="0" cellspacing="0" cellpadding="0" class="body"> <tr> <td background="/images/reel.gif" height="13" colspan="2"> </table> <div align="center"> <a href="https://www.imsdb.com" title="Internet Movie Script Database (IMSDb)">Index</a> &nbsp;&nbsp;&nbsp;|&nbsp;&nb ...


# narrativeqa_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.80 | | | | | |
| γ=2 | 11.98 | +0.18 | 101/200 (50%) | 17 | 14 | 70 |
| γ=4 | 12.66 | +0.86 | 111/200 (56%) | 25 | 19 | 67 |
| γ=8 | 12.67 | +0.87 | 123/200 (62%) | 25 | 26 | 72 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #113 — F1: γ=0: 0, γ=2: 0, γ=4: 100, γ=8: 100
- **Câu hỏi:** How many years did Valjean serve?
- **Đáp án:** Nineteen years | 19
- **γ=0 (mốc):** 160
- **γ=2:** 160
- **γ=4:** 19
- **γ=8:** 19

### Câu #70 — F1: γ=0: 0, γ=2: 0, γ=4: 0, γ=8: 67
- **Câu hỏi:** What is the name of the farm Rebecca lived on with her siblings?
- **Đáp án:** Sunnybrook Farm | Sunnybrook Farm
- **γ=0 (mốc):** Sunny
- **γ=2:** Sunny
- **γ=4:** Sunny
- **γ=8:** Sunnybrook

### Câu #53 — F1: γ=0: 9, γ=2: 9, γ=4: 9, γ=8: 67
- **Câu hỏi:** Where do Hi and Ed bring the baby?
- **Đáp án:** To the Arizona home. | back home
- **γ=0 (mốc):** home <html> <html> <head><title> <meta name="description" content="Raising Arizona Script at IMSDb." <meta name="description" content="Raising Arizona script at the Internet Movie Script Database."> <meta name="keywords" content="Raising Arizona script, Raising Arizona movie script, Raising Arizona  ...
- **γ=2:** home Story: <html> <head><title>Raising Arizona Script at IMSDb.</title> <meta name="description" content="Raising Arizona script at the Internet Movie Script Database."> <meta name="keywords" content="Raising Arizona script, Raising Arizona movie script, Raising Arizona film script"> <meta name="vi ...
- **γ=4:** home Story: <html> <head><title>Raising Arizona Script at IMSDb.</title> <meta name="description" content="Raising Arizona script at the Internet Movie Script Database."> <meta name="keywords" content="Raising Arizona script, Raising Arizona movie script, Raising Arizona film script"> <meta name="vi ...
- **γ=8:** home

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #133 — F1: γ=0: 100, γ=2: 100, γ=4: 67, γ=8: 5
- **Câu hỏi:** Who cries while watching "Top Hat" in 1999?
- **Đáp án:** Paul. | Paul Edgecomb
- **γ=0 (mốc):** Paul
- **γ=2:** Paul
- **γ=4:** Paul Story:
- **γ=8:** Paul Story: <html> <head><title>Green Mile, The Script at IMSDb.</title> <meta name="description" content="Green Mile, The script at the Internet Movie Script Database."> <meta name="keywords" content="Green Mile, The script, Green Mile, The movie script, Green Mile, The film script"> <meta name="vi ...

### Câu #68 — F1: γ=0: 50, γ=2: 0, γ=4: 25, γ=8: 25
- **Câu hỏi:** Which hospital is the alien taken to at the beginning?
- **Đáp án:** Walter Reed Hospital. | Walter Reed Hospital.
- **γ=0 (mốc):** The hospital A:
- **γ=2:** The alienemy
- **γ=4:** The alien is taken to the hospital
- **γ=8:** The alien is taken to the hospital

### Câu #63 — F1: γ=0: 50, γ=2: 4, γ=4: 4, γ=8: 4
- **Câu hỏi:** Who wrote Der Judenstaat?
- **Đáp án:** Herzi. | Herzl
- **γ=0 (mốc):** Theodor Herzl BIOGRAPHRA
- **γ=2:** Theodor Herzl BIOGRAPTROPHY by _Alex Bein_ _Theodor Herzl_ Theodor Herzl was born in Pest, Hungary, on May 2, 1860. His father, a wealthy banker, was a gentleader in the Jewish community. He was a man of great intelligence and learning. He was a man of the world, a man of the Viennese. He was a man  ...
- **γ=4:** Theodor Herzl BIOGRAPHROPHY by _Alex Bein_ _Theodor Herzl_ Theodor Herzl was born in 1860 in Vienna, the son of a wealthy Jewish family. His father, who was a successful businessman, was a member of the Austrian Parliament. He was a man of considerable wealth and influence. He was a man of great lea ...
- **γ=8:** Theodor Herzl BIOGRAPHY by _Alex Bein_ _Theodor Herzl_ Theodor Herzl was born in Pest, now part of Romania, on May 2, 1860. His father, a wealthy businessman, was a member of the Jewish community and a leader in the Jewish community. He was a man of great intelligence and a man of great education. H ...


# narrativeqa_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.77 | | | | | |
| γ=2 | 13.74 | +1.98 | 110/200 (55%) | 29 | 19 | 62 |
| γ=4 | 13.41 | +1.65 | 124/200 (62%) | 26 | 21 | 77 |
| γ=8 | 12.49 | +0.72 | 126/200 (63%) | 30 | 22 | 74 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #188 — F1: γ=0: 6, γ=2: 100, γ=4: 100, γ=8: 100
- **Câu hỏi:** Who comes out of the bedroom and kisses Jack?
- **Đáp án:** Bella | Bella
- **γ=0 (mốc):** Bella <b> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br>
- **γ=2:** Bella
- **γ=4:** Bella
- **γ=8:** Bella

### Câu #63 — F1: γ=0: 0, γ=2: 67, γ=4: 67, γ=8: 67
- **Câu hỏi:** Who wrote Der Judenstaat?
- **Đáp án:** Herzi. | Herzl
- **γ=0 (mốc):** Theodor
- **γ=2:** Theodor Herzl
- **γ=4:** Theodor Herzl
- **γ=8:** Theodor Herzl

### Câu #53 — F1: γ=0: 6, γ=2: 67, γ=4: 67, γ=8: 67
- **Câu hỏi:** Where do Hi and Ed bring the baby?
- **Đáp án:** To the Arizona home. | back home
- **γ=0 (mốc):** home <html> <body> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <br> <
- **γ=2:** home
- **γ=4:** home
- **γ=8:** home

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #133 — F1: γ=0: 67, γ=2: 100, γ=4: 100, γ=8: 5
- **Câu hỏi:** Who cries while watching "Top Hat" in 1999?
- **Đáp án:** Paul. | Paul Edgecomb
- **γ=0 (mốc):** Paul Story:
- **γ=2:** Paul
- **γ=4:** Paul
- **γ=8:** Paul Story: <html> <head><title>Green Mile, The Script at IMSDb.</title> <meta name="description" content="Green Mile, The script at the Internet Movie Script Database.</title> <meta name="keywords" content="Green Mile, The script, Green Mile, The movie script, Green Mile, The film script"> <meta na ...

### Câu #196 — F1: γ=0: 50, γ=2: 50, γ=4: 0, γ=8: 0
- **Câu hỏi:** Where does the Girdlestone firm plan to say that they have discovered diamond mines?
- **Đáp án:** The Ural mountains | Ural Mountains.
- **γ=0 (mốc):** In the Ural
- **γ=2:** In the Ural
- **γ=4:** In the Ugold
- **γ=8:** In the Ugold

### Câu #123 — F1: γ=0: 50, γ=2: 6, γ=4: 50, γ=8: 4
- **Câu hỏi:** Who rescues Princess Irene and Lootie from the Goblins?
- **Đáp án:** Curdie | Curdie
- **γ=0 (mốc):** Curdie CHAPPROJECT GUTENBERG
- **γ=2:** Curdie CHAPPROJECT GUTENBERG-TM EBOOKS ARE PROVIDED UNDER THE PROJECT GUTENBERG LITERARY ARCHIVE FOUNDATION AND MICHAEL HART, THE OWNER OF THE PROJECT GUTENBERG TRADEMARK. CHAPPROJECT GUTENBERG-TM EBOOKS ARE PROUD UNDER THE PROJECT GUTENBERG LITERARY ARCHIVE FOUNDATION
- **γ=4:** Curdie CHAPPEOPLEY 343339
- **γ=8:** Curdie CHAPPEARTER II _The Princess Loses Herself_ "_But, Mr. Author, why do you always write about princesses_?" "_Because every little girl is a princess._" "_You will make them vain if you tell them that._" "_Not if they understand what I mean._" "_Then what do you mean by a princess?_" "_The dau ...


# multifieldqa_en_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 28.30 | | | | | |
| γ=2 | 26.11 | -2.19 | 30/50 (60%) | 9 | 12 | 9 |
| γ=4 | 27.71 | -0.59 | 33/50 (66%) | 14 | 12 | 7 |
| γ=8 | 29.18 | +0.87 | 37/50 (74%) | 19 | 11 | 7 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #9 — F1: γ=0: 22, γ=2: 67, γ=4: 67, γ=8: 100
- **Câu hỏi:** What are the three teams that used conflict optimization in the challenge?
- **Đáp án:** Lasa, Gitastrophe, and Shadoks.
- **γ=0 (mốc):** Lasa. Gitastrophe, and Shadoks Title: A new approach to the 4-color problem Abstract The 4-color problem is a well-known problem in computational geometry. It consists in coloring a graph with 4 colors such that no two adjacent
- **γ=2:** Lasa. Gitastrophe.
- **γ=4:** Lasa. Gitastrophe.
- **γ=8:** Lasa, Gitastrophe, and Shadoks

### Câu #16 — F1: γ=0: 30, γ=2: 30, γ=4: 100, γ=8: 100
- **Câu hỏi:** What algorithm is engaged in the PLMS-PPIC method?
- **Đáp án:** The normalized least mean square (NLMS) algorithm.
- **γ=0 (mốc):** The normalized least mean square-partial parallel interference cancelation (NLMS-PPIC) method is engaged in the PLMS-PPIC method.
- **γ=2:** The normalized least mean square-partial parallel interference cancelation (NLMS-PPIC) method is engaged in the PLMS-PPIC method.
- **γ=4:** The normalized least mean square (NLMS) algorithm.
- **γ=8:** The normalized least mean square (NLMS) algorithm.

### Câu #17 — F1: γ=0: 10, γ=2: 13, γ=4: 13, γ=8: 44
- **Câu hỏi:** Who compiled the 88-page letter to the HHS regarding vaccine safety?
- **Đáp án:** Del Bigtree and his team at ICAN.
- **γ=0 (mốc):** Del Bigtree - The immune system is not a negative feedback. It is a positive feedback. - The immune system is not a negative feedback. It is a positive feedback. - The immune system is not a negative feedback. It is a positive feedback
- **γ=2:** Del Bigtree - death place is new york city , new york - caption is john joseph louis - death date is 1910 - spouse is mary lou
- **γ=4:** Del Bigtree - death place is new york city , new york - caption is john j. mccarthy - death date is 1958 - spouse is mary mccarthy
- **γ=8:** Del Bigtree

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #23 — F1: γ=0: 100, γ=2: 44, γ=4: 21, γ=8: 18
- **Câu hỏi:** Who is the program chair of this conference?
- **Đáp án:** Peter Denning.
- **γ=0 (mốc):** Peter Denning - - - - - - - - - - - - - - - - - - -
- **γ=2:** Peter Denning - 19990s - 1990s - 1990s - 1990s - 1990s
- **γ=4:** Peter Denning - death place is 1990s - death date is 1990s - spouse is 1990s - birth date is 1990s
- **γ=8:** Peter Denning - death place is new york city , new york - death date is 1994 - spouse is marion -lrb- 1920-1994 -rrb-

### Câu #42 — F1: γ=0: 71, γ=2: 6, γ=4: 6, γ=8: 0
- **Câu hỏi:** What is the advantage of decorrelating the data before running the PLS algorithm?
- **Đáp án:** Decorrelating the data before running the PLS algorithm improves the performance of the algorithm.
- **γ=0 (mốc):** The decorrelationship of the data before running the PLS algorithm.
- **γ=2:** The decorrelationship between the true channel diameter on the test set and the prediction on the same test set based on raw (grey) and decorrelated data (x)
- **γ=4:** The decorrelationship between the true channel diameter on the test set and the prediction on the same test set based on raw (grey) and decorrelated data (black).
- **γ=8:** The decorrelations Title: A good book for the price Review: I bought this book for my son who is a student in high school. He is very happy with the book. It is a good book for the price. Is the review positive? Answer: Yes Title

### Câu #4 — F1: γ=0: 80, γ=2: 13, γ=4: 17, γ=8: 10
- **Câu hỏi:** What was Hugh H. Goodwin's rank in the United States Navy?
- **Đáp án:** Vice Admiral.
- **γ=0 (mốc):** Vice admiral Title:
- **γ=2:** Vice admiral Here is the ribbon bar of Vice admiral Hugh H. Goodwin: References 19000 births 1980 deaths People from Monroe, Louisiana Military personnel from Louisiana United States Naval Academy
- **γ=4:** Vice admiral Title: Vice Admiral - death place is monterey , california - birth date is 21 december 1900 - branch is united states navy
- **γ=8:** Vice admiral Title: The following article is about a person, group, place, or thing that is related to the subject of the article. The following article is about a person, group, place, or thing that is related to the subject of the article. The following article is


# multifieldqa_en_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 25.43 | | | | | |
| γ=2 | 23.28 | -2.14 | 31/50 (62%) | 9 | 14 | 8 |
| γ=4 | 25.22 | -0.21 | 36/50 (72%) | 12 | 13 | 11 |
| γ=8 | 26.55 | +1.12 | 35/50 (70%) | 13 | 13 | 9 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #22 — F1: γ=0: 25, γ=2: 25, γ=4: 73, γ=8: 73
- **Câu hỏi:** What are the three phases of the author's preaching process?
- **Đáp án:** The three phases are exegetical, theological, and homiletical.
- **γ=0 (mốc):** exegetical
- **γ=2:** exegetical
- **γ=4:** exegetical, theological, and homiletical
- **γ=8:** exegetical, theological, and homiletical

### Câu #19 — F1: γ=0: 15, γ=2: 21, γ=4: 10, γ=8: 50
- **Câu hỏi:** When did Born resign as chairperson of the CFTC?
- **Đáp án:** June 1, 1999.
- **γ=0 (mốc):** June 1, 19999 Title: Write a summary of the following paragraphs: The first paragraph: The second paragraph: The third paragraph: The fourth paragraph: The fifth paragraph: The sixth paragraph: The seventh paragraph:
- **γ=2:** June 1, 19999 Title: Question: Context: "The Reckoning" Answer: 2008 financial crisis Title: Context: "The Reckoning" Answer: 2
- **γ=4:** June 1, 19999 Title: The following article contains an answer within the article. Extract the answer from the article and provide the answer. Question: What is the name of the person who was the first female student ever to be named president of the Stanford Law
- **γ=8:** June 1, 19999 Title: Write a: -

### Câu #16 — F1: γ=0: 17, γ=2: 46, γ=4: 40, γ=8: 40
- **Câu hỏi:** What algorithm is engaged in the PLMS-PPIC method?
- **Đáp án:** The normalized least mean square (NLMS) algorithm.
- **γ=0 (mốc):** The normalized least mean square-partial parallel interference cancelation (PLMS-PPIC) method is a multiuser detector for code division multiple access (CDMA) receivers which reduces the effect of multiple access interferences (MAI) in bit detection.
- **γ=2:** The normalized least mean square-partial parallel interference cancelation
- **γ=4:** The normalized least mean square-partial parallel interference cancelation (NLMS-PPIC) algorithm is engaged in the PLMS-PPIC method.
- **γ=8:** The normalized least mean square-partial parallel interference cancelation (NLMS-PPIC) algorithm is engaged in the PLMS-PPIC method.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #23 — F1: γ=0: 100, γ=2: 44, γ=4: 31, γ=8: 31
- **Câu hỏi:** Who is the program chair of this conference?
- **Đáp án:** Peter Denning.
- **γ=0 (mốc):** Peter Denning - - - - - - - - - - - - - - - - -
- **γ=2:** Peter Denning. - 19990s - 1990s - 1990s - 1990s - 1
- **γ=4:** Peter Denning. - 19901 - 1992 - 1993 - 1994 - 1995 - 1996 - 1997 - 1998 - 19
- **γ=8:** Peter Denning. - 19901 - 1992 : 1993 - 1994 : 1995 - 1996 : 1997 - 1998 : 19

### Câu #8 — F1: γ=0: 37, γ=2: 6, γ=4: 0, γ=8: 12
- **Câu hỏi:** Where was Margaret Way born and where did she die?
- **Đáp án:** Margaret Way was born in Brisbane and died in Cleveland, Queensland, Australia.
- **γ=0 (mốc):** Bris a proliving people Title: Margaret Way (b. Brisbane d. Brisbane d. Cleveland, Queensland, Australia ) was an Australian writer of romance novels and women's fiction. A prolific author, Way wrote more than 120 nov
- **γ=2:** Bris a proliving people Write a review of 1000 words or less on the subject of the 1970s, and the 1980s, and the 1990s, and the 2000s, and the 2
- **γ=4:** Bris a writer of romance novels Title: The Cattle Baron's Bride Title: The Cattle Baron's Bride Title: The Cattle Baron's Bride Title: The Cattle Baron's Bride Title: The Cattle
- **γ=8:** Bris a proliving people Title: The following article is about a person or group of people. Question: What is the name of the person or group in the title? Answer: Margaret Way Title: The following article is about a person or group of people. Question

### Câu #18 — F1: γ=0: 33, γ=2: 11, γ=4: 8, γ=8: 10
- **Câu hỏi:** When did Goodwin become a Naval aviator?
- **Đáp án:** Goodwin became a Naval aviator in January 1929.
- **γ=0 (mốc):** In January 19, 19292531 Title:
- **γ=2:** In January 19, 1925, 192928 Title: The Hague Convention of 18900 was a treaty signed by the United States and Great Britain to regulate the relations between the two countries. Output: The Hague Convention
- **γ=4:** In January 19, 192928 Title: The following article is about a person who has died or is otherwise unrecognized as a person who is still alive. Articles about people who are still alive or articles with no death date should not be placed in this category. Title
- **γ=8:** In January 19, 19292929 Title: The following article is about a person, place, event, or subject related to the history of the United States of America or the history of the United States of America. Title: The Battle of the Samar was


# multifieldqa_en_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 22.92 | | | | | |
| γ=2 | 24.64 | +1.72 | 33/50 (66%) | 14 | 12 | 7 |
| γ=4 | 23.53 | +0.61 | 35/50 (70%) | 15 | 11 | 9 |
| γ=8 | 24.04 | +1.11 | 33/50 (66%) | 15 | 10 | 8 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #9 — F1: γ=0: 28, γ=2: 6, γ=4: 6, γ=8: 100
- **Câu hỏi:** What are the three teams that used conflict optimization in the challenge?
- **Đáp án:** Lasa, Gitastrophe, and Shadoks.
- **γ=0 (mốc):** Lasa. Gitastrophe, and Shadoks Title: A new approach to the conflict optimization problem Author List: Loïc Crombez (from LIMOS, Université Clermont Auvergne), Guilherme Da Fonseca (from LIS, A
- **γ=2:** Lasa. Title: A new approach to the problem of coloring graphs with a minimum number of colors Author List: Loïc Crombez (from LIMOS, Université Clermont Auvergne), Guilherme Da Fonseca (from LIS, A
- **γ=4:** Lasa. Title: A new approach to the problem of coloring graphs Author List: Guilherme Da Fonseca (from LIS, Aix-Marseille Université), Florian Fontan (from Independent Researcher), Yan Gerard (from LIMOS,
- **γ=8:** Lasa, Gitastrophe, and Shadoks

### Câu #4 — F1: γ=0: 14, γ=2: 80, γ=4: 80, γ=8: 80
- **Câu hỏi:** What was Hugh H. Goodwin's rank in the United States Navy?
- **Đáp án:** Vice Admiral.
- **γ=0 (mốc):** Vice admiral Title: Vice Admiral Title: Vice Admiral Title: Vice Admiral Title: Vice Admiral Title: Vice Admiral Title: Vice Admiral Title: Vice Admiral Title: Vice Admiral Title:
- **γ=2:** Vice admiral Title:
- **γ=4:** Vice admiral Title:
- **γ=8:** Vice admiral Title

### Câu #17 — F1: γ=0: 11, γ=2: 44, γ=4: 44, γ=8: 22
- **Câu hỏi:** Who compiled the 88-page letter to the HHS regarding vaccine safety?
- **Đáp án:** Del Bigtree and his team at ICAN.
- **γ=0 (mốc):** Del Bigtree Here is a link to the letter to the HHS regarding vaccine safety. Here is a link to the letter to the HHS regarding vaccine. Here is a link to the letter to the HS regarding vaccine. Here
- **γ=2:** Del Bigtree
- **γ=4:** Del Bigtree
- **γ=8:** Del Bigt

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #15 — F1: γ=0: 67, γ=2: 29, γ=4: 7, γ=8: 5
- **Câu hỏi:** How many brother does Njoroge have?
- **Đáp án:** Four.
- **γ=0 (mốc):** Four Title:
- **γ=2:** Four brothers Title: The River Title: The River
- **γ=4:** Four Title: The River: The River Between is a 1964 novel by Kenyan author Ngũgĩ wa Thiong'o. Title: The River Between is a 1964 novel by Kenyan author Ngũgĩ wa Thiong'o.
- **γ=8:** Four Title of the book is the river of the book is the river of the book is the river of the book is the river of the book is the river of the book is the river of the book is the river of the book is the river of the book is the river of the book is the river of

### Câu #45 — F1: γ=0: 52, γ=2: 11, γ=4: 11, γ=8: 11
- **Câu hỏi:** How does the specific-heat ratio affect the average motion of the bubble?
- **Đáp án:** The specific-heat ratio affects the average motion of the bubble. The bubbles with smaller specific-heat ratios have slower average motion.
- **γ=0 (mốc):** The smaller the smaller the specific-heat ratio, the slower the average motion
- **γ=2:** The smaller the specific-heat-ratio-ratio
- **γ=4:** The smaller the specific-heat-ratio-ratio
- **γ=8:** The smaller the specific-heat-heat-heat-heat-heat-heat-heat-heat-heat-he-he-he-at-he-he-at-he-he-at-he-at-he-at-he-at-

### Câu #12 — F1: γ=0: 42, γ=2: 42, γ=4: 11, γ=8: 22
- **Câu hỏi:** What is the purpose of the baseline in the layout procedure?
- **Đáp án:** The baseline is used as a reference for the mid point of the firewall for the developed side panel.
- **γ=0 (mốc):** It is used as a reference
- **γ=2:** It is used as a reference for the top and bottom longerons
- **γ=4:** It is laid out
- **γ=8:** It is to reference

