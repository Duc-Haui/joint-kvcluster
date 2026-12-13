# Câu trả lời mẫu: γ=0 so với γ ∈ {2, 4, 8} (chỉ layer 0-1), seed 0

F1 tính bằng qa_f1 ×100 như xuat_ket_qua.py. Chỉ liệt kê câu có câu trả lời khác nhau.


# qasper — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.88 | | | | | |
| γ=2 | 12.24 | +0.36 | 171/200 (86%) | 53 | 57 | 61 |
| γ=4 | 11.02 | -0.86 | 179/200 (90%) | 57 | 64 | 58 |
| γ=8 | 10.18 | -1.69 | 186/200 (93%) | 62 | 68 | 56 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #65 — F1: γ=0: 6, γ=2: 18, γ=4: 100, γ=8: 3
- **Đáp án:** BERT
- **γ=0 (mốc):** BERT Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question
- **γ=2:** BERT Question: What is the best way to detect propaganda? Answer:
- **γ=4:** BERT
- **γ=8:** BERT Question: What is the best way to detect propaganda? Answer: Question: What is the best way to detect propaganda? Answer: Question: What is the best way to detect propaganda? Answer: Question: What is the best way to detect propaganda? Answer: Question: What is the best way to detect propaganda ...

### Câu #27 — F1: γ=0: 6, γ=2: 67, γ=4: 5, γ=8: 6
- **Đáp án:** Unanswerable | Yes
- **γ=0 (mốc):** yes Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:
- **γ=2:** yes Answer:
- **γ=4:** yes Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:  ...
- **γ=8:** yes Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:

### Câu #162 — F1: γ=0: 6, γ=2: 67, γ=4: 6, γ=8: 6
- **Đáp án:** Unanswerable | Paraphrase Database (PPDB) , book corpus | Unanswerable
- **γ=0 (mốc):** unanswerable Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:
- **γ=2:** unanswerable Answer:
- **γ=4:** unanswerable Answer: Answer: Answer: Answer: Question: What is the motivation behind the modeling of inter-tweet relationships? Answer:unanswerable Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:  ...
- **γ=8:** unanswerable Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #194 — F1: γ=0: 100, γ=2: 100, γ=4: 3, γ=8: 3
- **Đáp án:** Yes | Yes
- **γ=0 (mốc):** yes
- **γ=2:** yes
- **γ=4:** yes Answer: The proposed model learns NER from both text and images. Answer: The proposed model learns NER from both text and images. Answer: The proposed model learns NER from both text and images. Answer: The proposed model learns NER from both text and images. Answer: The proposed model learns NE ...
- **γ=8:** yes Question: What is the difference between the proposed model and the text-only model? Answer: The proposed model takes as input both text and images, while the text-only model takes as input only text. Question: What is the difference between the proposed model and the text-only model? Answer: Th ...

### Câu #114 — F1: γ=0: 100, γ=2: 100, γ=4: 3, γ=8: 3
- **Đáp án:** Yes | Unanswerable
- **γ=0 (mốc):** yes
- **γ=2:** yes
- **γ=4:** yes Answer: Is SemCor3.0 reflective of English language data in general? Answer: yes Answer: Is SemCor3.0 reflective of English language data in general? Answer: yes Answer: Is SemCor3.0 reflective of English language data in general? Answer: yes Answer: Is SemCor3.0 reflective of English language d ...
- **γ=8:** yes Answer: Is SemCor3.0 reflective of English language data in general? Answer: yes Answer: Is SemCor3.0 reflective of English language data in general? Answer: yes Answer: Is SemCor3.0 reflective of English language data in general? Answer: yes Answer: Is SemCor3.0 reflective of English language d ...

### Câu #176 — F1: γ=0: 67, γ=2: 6, γ=4: 6, γ=8: 6
- **Đáp án:** MEDDOCAN, NUBes-PHI | MEDDOCAN, NUBes
- **γ=0 (mốc):** NUBes-PHI and MEDDOCAN. Answer:
- **γ=2:** NUBes-PHI and MEDDOCAN. Question: What is the main conclusion of the paper? Answer: The BERT-based model outperforms the other systems without requiring any adaptation or domain-specific feature engineering, just by being trained on the provided labelled data. Question: What is the main conclusion o ...
- **γ=4:** NUBes-PHI and MEDDOCAN. Question: What is the main conclusion of the paper? Answer: The BERT-based model outperforms other systems in the detection and classification of sensitive information in Spanish clinical text. Question: What is the main conclusion of the paper? Answer: The BERT-based model o ...
- **γ=8:** NUBes-PHI and MEDDOCAN. Question: What is the main conclusion of the paper? Answer: The BERT-based model outperforms the other systems without requiring any adaptation or domain-specific feature engineering, just by being trained on the provided labelled data. Question: What is the main conclusion o ...


# qasper — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.70 | | | | | |
| γ=2 | 13.44 | +1.74 | 161/200 (80%) | 55 | 55 | 51 |
| γ=4 | 11.72 | +0.02 | 176/200 (88%) | 54 | 62 | 60 |
| γ=8 | 13.81 | +2.11 | 174/200 (87%) | 67 | 53 | 54 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #92 — F1: γ=0: 4, γ=2: 5, γ=4: 6, γ=8: 100
- **Đáp án:** Yes | Yes
- **γ=0 (mốc):** yes Question: Do they use attention? Answer: Question: Do they use attention? Answer: Question: Do they use attention? Answer: Question: Do they use attention? Answer: Question: Do they use attention? Answer: Question: Do they use attention? Answer: Question: Do they use attention? Answer: Question: ...
- **γ=2:** yes Question: Do they use a pre-trained language model? Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Qu ...
- **γ=4:** yes Question: Do they use a pre-trained language model? Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer: Question: Answer:
- **γ=8:** yes

### Câu #12 — F1: γ=0: 7, γ=2: 4, γ=4: 4, γ=8: 100
- **Đáp án:** IMDb dataset of movie reviews | IMDb
- **γ=0 (mốc):** IMDb Question: What is the objective of the BW corpus? Answer: unanswerable Question: unanswerable Question: What is the objective of the BW corpus? Answer: Question: What is the optimal combination of word2vec hyper-parameters for intrinsic and extrinsic NLP purposes? Answer: Question: What is the  ...
- **γ=2:** IMDb Question: What is the corpus used for the downstream tasks? Answer: Question: What is the corpus used for the downstream tasks? Answer: Question: What is the corpus used for the downstream tasks? Answer: Question: What is the corpus used for the downstream tasks? Answer: Question: What is the c ...
- **γ=4:** IMDb Question: What is the corpus used for NER? Answer: Question: What is the corpus used for NER? Answer: Question: What is the corpus used for NER? Answer: Question: What is the corpus used for NER? Answer: Question: What is the corpus used for NER? Answer: Question: What is the corpus used for NE ...
- **γ=8:** IMDb

### Câu #11 — F1: γ=0: 29, γ=2: 100, γ=4: 11, γ=8: 6
- **Đáp án:** English | Simple English
- **γ=0 (mốc):** English unanswerable Answer: Question: Answer: Question:
- **γ=2:** English
- **γ=4:** English Answer: Answer: Answer: Answer: Question: what is the main limitation of the aforementioned nmt models for text simplification? Answer:
- **γ=8:** English Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #194 — F1: γ=0: 100, γ=2: 100, γ=4: 18, γ=8: 100
- **Đáp án:** Yes | Yes
- **γ=0 (mốc):** yes
- **γ=2:** yes
- **γ=4:** yes Answer: The model learns NER from both text and images.
- **γ=8:** yes

### Câu #156 — F1: γ=0: 78, γ=2: 78, γ=4: 0, γ=8: 0
- **Đáp án:** Bulgarian, Croatian, Czech, Danish, English, French, German, Indonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedi ... | Bulgarian, Croatian, Czech, Danish, English, French, German, Indonesian, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish , Swedish
- **γ=0 (mốc):** The languages are explored by MElt and MarMoT are Bulgarian, Croatian, Czech, Danish, English, French, German, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish.
- **γ=2:** The languages are explored by MElt and MarMoT are Bulgarian, Croatian, Czech, Danish, English, French, German, Italian, Norwegian, Persian, Polish, Portuguese, Slovenian, Spanish and Swedish.
- **γ=4:** The 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16
- **γ=8:** The 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16 Answer: 16

### Câu #18 — F1: γ=0: 82, γ=2: 45, γ=4: 44, γ=8: 44
- **Đáp án:** a regularization term associated with neutral features, the maximum entropy of class distribution regularization term, the KL divergence between refer ... | a regularization term associated with neutral features, the maximum entropy of class distribution, KL divergence between reference and predicted class ...
- **γ=0 (mốc):** The three regularization terms are: (1) a regularization term associated with neutral features; (2) the maximum entropy of class distribution regularization term; and (3) the KL divergence between reference and predicted class distribution. Answer:
- **γ=2:** The three regularization terms are: (1) a regularization term associated with neutral features; (2) the maximum entropy of class distribution regularization term; and (3) the KL divergence between reference and predicted class distribution. Answer: The three regularization terms are: (1) a regulariz ...
- **γ=4:** The three regularization terms are: (1) a regularization term associated with neutral features; (2) the maximum entropy of class distribution regularization term; and (3) the KL divergence between reference and predicted class distribution. Question: What is the difference between the maximum entrop ...
- **γ=8:** The three regularization terms are: (1) a regularization term associated with neutral features; (2) the maximum entropy of class distribution regularization term; and (3) the KL divergence between reference and predicted class distribution. Question: What is the difference between the maximum entrop ...


# qasper — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 12.95 | | | | | |
| γ=2 | 13.56 | +0.61 | 163/200 (82%) | 59 | 56 | 48 |
| γ=4 | 13.93 | +0.98 | 175/200 (88%) | 65 | 53 | 57 |
| γ=8 | 12.11 | -0.84 | 175/200 (88%) | 70 | 54 | 51 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #12 — F1: γ=0: 5, γ=2: 100, γ=4: 100, γ=8: 4
- **Đáp án:** IMDb dataset of movie reviews | IMDb
- **γ=0 (mốc):** IMDb Question: What is the corpus used for the downstream tasks? Answer: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Question: Questio ...
- **γ=2:** IMDb
- **γ=4:** IMDb
- **γ=8:** IMDb Question: What is the corpus used for the downstream tasks? Answer: Question: What is the corpus used for the downstream tasks? Answer: Question: What is the corpus used for the downstream tasks? Answer: Question: What is the corpus used for the downstream tasks? Answer: Question: What is the c ...

### Câu #158 — F1: γ=0: 6, γ=2: 100, γ=4: 100, γ=8: 67
- **Đáp án:** Yes | Yes
- **γ=0 (mốc):** yes Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable Answer: unanswerable An ...
- **γ=2:** yes
- **γ=4:** yes
- **γ=8:** yes Answer:

### Câu #80 — F1: γ=0: 11, γ=2: 10, γ=4: 67, γ=8: 6
- **Đáp án:** Yes | Yes
- **γ=0 (mốc):** yes Answer: Question: Do the authors hypothesize that humans' robustness to noise is due to their general knowledge? Answer:
- **γ=2:** yes Answer: Question: Do the authors hypothesize that humans' robustness to noise is due to their general knowledge? Answer: Answer:
- **γ=4:** yes Answer:
- **γ=8:** yes Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer:

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #95 — F1: γ=0: 100, γ=2: 3, γ=4: 100, γ=8: 2
- **Đáp án:** Yes | Yes
- **γ=0 (mốc):** yes
- **γ=2:** yes Question: Were any of the tasks evaluated in any previous work? Answer: yes Question: Were any of the tasks evaluated in any previous work? Answer: yes Question: What is the answer to the question? Answer: unanswerable Question: What is the answer to the question? Answer: unanswerable Question:  ...
- **γ=4:** yes
- **γ=8:** yes Question: Were any of these tasks evaluated in any previous work? Answer: yes Question: Were any of these tasks evaluated in any previous work? Answer: yes Question: Were any of these tasks evaluated in any previous work? Answer: yes Question: Were any of these tasks evaluated in any previous wo ...

### Câu #51 — F1: γ=0: 100, γ=2: 100, γ=4: 4, γ=8: 4
- **Đáp án:** Yes | Yes
- **γ=0 (mốc):** yes
- **γ=2:** yes
- **γ=4:** yes Question: Do they use a bifocal attention? Answer: Question: Do they use a bifocal attention? Answer: Question: Do they use a gated orthogonalization? Answer: Question: Do they use a gated orthogonalization? Answer: Question: Do they use a fused bifocal attention? Answer: Question: Do they use a ...
- **γ=8:** yes Answer: Answer: Question: Do they use a bifocal attention mechanism? Answer: Answer: Question: Do they use a gated orthogonalization mechanism? Answer: Answer: Question: Do they use a copying mechanism? Answer: Question: Do they use a copying mechanism? Answer: Question: Do they use a gated orth ...

### Câu #16 — F1: γ=0: 100, γ=2: 5, γ=4: 67, γ=8: 67
- **Đáp án:** Energy with accuracy of 0.538 | Energy
- **γ=0 (mốc):** Energy
- **γ=2:** Energy Answer: Energy Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer ...
- **γ=4:** Energy Answer:
- **γ=8:** Energy Answer:


# narrativeqa — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 13.92 | | | | | |
| γ=2 | 14.72 | +0.80 | 128/200 (64%) | 28 | 28 | 72 |
| γ=4 | 12.78 | -1.14 | 143/200 (72%) | 32 | 38 | 73 |
| γ=8 | 13.05 | -0.88 | 153/200 (76%) | 35 | 40 | 78 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #100 — F1: γ=0: 0, γ=2: 67, γ=4: 67, γ=8: 67
- **Đáp án:** Ruth Honeywill
- **γ=0 (mốc):** RUTHis wife
- **γ=2:** RUTH
- **γ=4:** RUTH
- **γ=8:** RUTH

### Câu #92 — F1: γ=0: 0, γ=2: 57, γ=4: 57, γ=8: 57
- **Đáp án:** It's her son
- **γ=0 (mốc):** He is a very cute nine-month old boy
- **γ=2:** He is her son
- **γ=4:** He is her son
- **γ=8:** He is her son.

### Câu #132 — F1: γ=0: 44, γ=2: 36, γ=4: 25, γ=8: 100
- **Đáp án:** Wyoming Valley
- **γ=0 (mốc):** Wyoming Valley End of the Project Gutenberg etext
- **γ=2:** Wyoming Valley End of the Project Gutenberg etext, Armageddon--2419 A.D.
- **γ=4:** Wyoming Valley End of the Project Gutenberg Etext of Armageddon--2419 A.D., by Philip Francis Nowlan ***
- **γ=8:** Wyoming Valley

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #68 — F1: γ=0: 80, γ=2: 80, γ=4: 5, γ=8: 6
- **Đáp án:** Her mother.
- **γ=0 (mốc):** To her mother.
- **γ=2:** To her mother.
- **γ=4:** To her mother. Answers to the following questions based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation. Question: What is the name of the person who was bound to make William Platt write? Answer: Miranda Question: What is the name of the person ...
- **γ=8:** To her mother. CHAPTER III FROM MISS MIRANDA MOPE, IN PARIS, TO MRS. ABRAHAM C. MOPE, AT BANGOR. November 12th, 1879. My dear mother--I have kept you posted as far as Tuesday week last, and although my letter will not have reached you yet, I will begin another before my news accumulates too much. I  ...

### Câu #165 — F1: γ=0: 67, γ=2: 40, γ=4: 11, γ=8: 6
- **Đáp án:** Auld Lang Saye
- **γ=0 (mốc):** Auld lang syne
- **γ=2:** Auld Lang Syne Title: The Witches's Curse Author:
- **γ=4:** Auld Lang Syne Title: The Ghostbusters II A: The Ghostbusters II Title: The Ghostbusters II A: The Ghostbusters II Title: The Ghostbusters II A: The Ghostbusters II Title: The Ghostbusters II A: The Ghostbusters II Title: The Ghostbusters II A: The Ghostbusters II Title: The Ghostbusters II A: The G ...
- **γ=8:** Auld Lang Syne Title: The Ghostbusters II Question: What is the name of the song that the people are singing when the Ghostbusters go to the museum on New Years' Eve? Answer: Auld Lang Syne Title: The Ghostbusters II Question: What is the name of the song that the people are singing when the Ghostbu ...

### Câu #162 — F1: γ=0: 86, γ=2: 86, γ=4: 32, γ=8: 32
- **Đáp án:** That artists laugh at and ridicule his work.
- **γ=0 (mốc):** That artists laugh at his work.
- **γ=2:** That artists laugh at his work.
- **γ=4:** That artists laugh at his work; that his name is a term of contempt in the studios; and that the feuilletons take no notice of his pictures. End of the Project Gutenberg EBook of Pierre Grassou, by Honore de Balzac
- **γ=8:** That artists laugh at his work; that his name is a term of contempt in the studios; and that the feuilletons take no notice of his pictures. End of the Project Gutenberg EBook of Pierre Grassou, by Honore de Balzac


# narrativeqa — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 14.72 | | | | | |
| γ=2 | 14.75 | +0.03 | 129/200 (64%) | 21 | 30 | 78 |
| γ=4 | 14.38 | -0.34 | 133/200 (66%) | 26 | 29 | 78 |
| γ=8 | 14.36 | -0.36 | 138/200 (69%) | 30 | 28 | 80 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #110 — F1: γ=0: 3, γ=2: 67, γ=4: 67, γ=8: 3
- **Đáp án:** American
- **γ=0 (mốc):** American III IV I I’VE been thinking of you, and I’ve been thinking of you, and I’ve been thinking of you, and I’ve been thinking of you, and I’ve been thinking of you, and I’ve been thinking of you, and I’ve been thinking of you, and I’ve been thinking of you, and I’ve been thinking of you, and I’v ...
- **γ=2:** American III
- **γ=4:** American III
- **γ=8:** American III I I’ve been thinking of the Mulvilles, and I’ve been thinking of George Gravener, and I’ve beenjoyed the luxury of thinking of them both together. I’ve been thinking of them both together, and I’ve been thinking of them both together, and I’ve been thinking of them both together, and I’ ...

### Câu #132 — F1: γ=0: 44, γ=2: 27, γ=4: 11, γ=8: 100
- **Đáp án:** Wyoming Valley
- **γ=0 (mốc):** Wyoming the abandoned coal mines near the Wyoming Valley.
- **γ=2:** Wyoming the abandoned coal mines near the Wyoming Valley. End of Project Gutenberg's Armageddon--2419 A.D.
- **γ=4:** Wyoming Valley. End of the Project Gutenberg etext of Armageddon--2419 A.D. End of the Project Gutenberg etext of Armageddon--2419 A.D. End of the Project Gutenberg etext of Armageddon--2419 A.D. End of the Project Gutenberg etext of Armageddon--2419 A.D. End of
- **γ=8:** Wyoming Valley.

### Câu #15 — F1: γ=0: 25, γ=2: 59, γ=4: 56, γ=8: 56
- **Đáp án:** The slime gets into Dana's apartment from the bathtub.
- **γ=0 (mốc):** The slime
- **γ=2:** The slime gets into Dana's apartment when she is not looking
- **γ=4:** The slime gets into Dana's apartment when she is chasing the baby buggy.
- **γ=8:** The slime gets into Dana's apartment when she is chasing the baby buggy.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #76 — F1: γ=0: 100, γ=2: 100, γ=4: 100, γ=8: 3
- **Đáp án:** Brenda.
- **γ=0 (mốc):** Brenda
- **γ=2:** Brenda
- **γ=4:** Brenda
- **γ=8:** Brenda The Adventure of the Dying Detective By Sir Arthur Conan Doyle In recording from time to time some of the curious experiences and interestting recollections which I associate with my long and intimate friendship with Mr. Sherlock Holmes, I have continually been faced by difficulties caused by ...

### Câu #165 — F1: γ=0: 57, γ=2: 57, γ=4: 5, γ=8: 57
- **Đáp án:** Auld Lang Saye
- **γ=0 (mốc):** Auld lang syne Title:
- **γ=2:** Auld Lang Syne Title:
- **γ=4:** Auld Lang Syne Write a title for this sentence: The two-time defending champion New York Giants will be looking to win their third straight Super Bowl title when they take on the New England Patriots in the 43rd Super Bowl on Sunday. Title: Giants looking to win third straight Super Bowl title again ...
- **γ=8:** Auld Lang Syne Title:

### Câu #173 — F1: γ=0: 60, γ=2: 80, γ=4: 10, γ=8: 80
- **Đáp án:** he was killed by the police
- **γ=0 (mốc):** He was shot by Blackie
- **γ=2:** He was shot by police
- **γ=4:** He was shot by police Title: The story is set in Texas just before the First World War. Question: What is the story set in? Answer: Texas Title: The story is set in Texas just before the First World War. Question: What is the story set in? Answer: Texas Question: What is the story set in? Answer: Te ...
- **γ=8:** He was shot by police


# narrativeqa — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 12.88 | | | | | |
| γ=2 | 13.62 | +0.74 | 133/200 (66%) | 33 | 21 | 79 |
| γ=4 | 14.06 | +1.18 | 143/200 (72%) | 38 | 24 | 81 |
| γ=8 | 13.61 | +0.72 | 146/200 (73%) | 33 | 30 | 83 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #87 — F1: γ=0: 0, γ=2: 0, γ=4: 100, γ=8: 67
- **Đáp án:** Dana
- **γ=0 (mốc):** DANSWEN <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b> <b>
- **γ=2:** DANSW
- **γ=4:** Dana
- **γ=8:** DANA BARRETT

### Câu #80 — F1: γ=0: 0, γ=2: 50, γ=4: 0, γ=8: 67
- **Đáp án:** Radioactive gas
- **γ=0 (mốc):** radioactiveity
- **γ=2:** radioactive phenomena
- **γ=4:** radioactiveity had been keeping me busy investigating reports of unusual phenomena observed in certain abandoned coal mines near the wyoming valley, in pennsylvania.
- **γ=8:** radioactive

### Câu #92 — F1: γ=0: 0, γ=2: 57, γ=4: 57, γ=8: 57
- **Đáp án:** It's her son
- **γ=0 (mốc):** He is a very cute
- **γ=2:** He is her son.
- **γ=4:** He is her son.
- **γ=8:** He is her son.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #176 — F1: γ=0: 100, γ=2: 8, γ=4: 7, γ=8: 7
- **Đáp án:** Abby
- **γ=0 (mốc):** Abby
- **γ=2:** Abby Story: <html> <head> <LINK LINK rel="stylesheet" type="text/css" href="style.css" title="style1"> <b> </b><META> </b><META> </b><META> </b><META> </b><META> </b><META> </b><META> </b><META> </b><META> </b><META> </b><META> </b><
- **γ=4:** Abby Story: <html> <head> <LINK rel="stylesheet" type="text/css" href="style.css" title="style1"> <b> </b><META http-equiv="Content-Type" content="text/html; charset=iso-88859-1"> <script> <b><!-- </b>if (window!= top) top.location.href=location.href <b>// --> </script> </HEAD> <title>DAYS OF HEAV
- **γ=8:** Abby Story: <html> <head> <LINK rel="stylesheet" type="text/css" href="style.css" title="style1"> <b> </b><META http-equiv="Content-Type" content="text/html; charset=iso-88559-1"> <script> <b><!-- </b>if (window!= top) top.location.href=location.href <b>// --> </script> </HEAD> <title>DAYS OF HEAVEN

### Câu #165 — F1: γ=0: 57, γ=2: 6, γ=4: 6, γ=8: 7
- **Đáp án:** Auld Lang Saye
- **γ=0 (mốc):** Auld Lang Syne Question:
- **γ=2:** Auld Lang Syne Question: What is the name of the painting that the Ghostbusters are looking at? Answer:The painting is of the four of them as archangels. Question: What is the name of the painting that the Ghostbusters are looking at? Answer:The painting is of the four of them as archangels. Questio ...
- **γ=4:** Auld Lang Syne Now, answer the following question based on the story asconcisely as you can, using a single phrase if possible. Do not provide any explanation. Question: What is the name of the woman who is the Ghostbusters' client? Answer:DANA BARRETT Now, answer the following question based on the ...
- **γ=8:** Auld Lang Syne Question: What is the name of the woman who is having a terrible screaming arguement with a parking enforcement officer? Answer:DANA BARRETT Question: What is the name of the woman who is having a terrible screaming arguement with a parking enforcement officer? Answer:DANA BARRETT Que ...

### Câu #181 — F1: γ=0: 50, γ=2: 50, γ=4: 2, γ=8: 7
- **Đáp án:** In the hotel.
- **γ=0 (mốc):** In the hospital
- **γ=2:** In the hospital
- **γ=4:** In the movie Extract from zip format and formatted in text format by Kale Whorton. Extract from zip format and formatted in text format by Kale Whorton. Extract from zip format and formatted in text format by Kale Whorton. Extract from zip format and formatted in text format by Kale Whorton. Extract ...
- **γ=8:** In the movie Story: <b><HTML> <HEAD> <TITLE>TRUE ROMANCE</TITLE> </b><LINK rel="stylesheet" type="text/css"> <META http-equiv="Content-Type" content="text/html; charset=iso-8859-1"> <style type="text/css"> BODY { background-color: "#FFFFFF"; font-family: Courier New, Helvetica, sans-serif; font-size ...


# multifieldqa_en_test — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 20.66 | | | | | |
| γ=2 | 20.99 | +0.33 | 66/100 (66%) | 23 | 23 | 20 |
| γ=4 | 23.00 | +2.33 | 73/100 (73%) | 29 | 20 | 24 |
| γ=8 | 21.43 | +0.77 | 75/100 (75%) | 25 | 23 | 27 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #28 — F1: γ=0: 16, γ=2: 15, γ=4: 91, γ=8: 91
- **Câu hỏi:** What factors control the reliance of artificial organisms on plasticity?
- **Đáp án:** Environmental fluctuation and uncertainty control the reliance of artificial organisms on plasticity.
- **γ=0 (mốc):** environmental variability to adapt to their environment and the task they are trying to solve
- **γ=2:** environmental variability
- **γ=4:** environmental variability and uncertainty control the reliance of artificial organisms on plasticity.
- **γ=8:** environmental variability and uncertainty control the reliance of artificial organisms on plasticity.

### Câu #49 — F1: γ=0: 12, γ=2: 0, γ=4: 73, γ=8: 73
- **Câu hỏi:** What is Professor Tulis's forthcoming book?
- **Đáp án:** Legacies of Losing in American Politics and an expanded edition of The Rhetorical Presidency in the Princeton Classics series.
- **γ=0 (mốc):** Lega - death place is 1918 - known for is the rhetorical presidency - death date is 1987 - birth date is 1918
- **γ=2:** Lega - residence is austin , texas - birth date is 1964 - birth date is 1964
- **γ=4:** Legacies of Losing in American Politics, with Nicole Mellow (University of Chicago Press, Fall 2017), and an expanded edition of The Rhetorical Presidency in the Princeton Classics series (Princeton, Fall 2017).
- **γ=8:** Legacies of Losing in American Politics, with Nicole Mellow (University of Chicago Press, Fall 2017), and an expanded edition of The Rhetorical Presidency in the Princeton Classics series (Princeton, Fall 2017).

### Câu #80 — F1: γ=0: 6, γ=2: 67, γ=4: 67, γ=8: 5
- **Câu hỏi:** What type of distribution do the tail distributions of price returns follow?
- **Đáp án:** Power-law functions.
- **γ=0 (mốc):** power-law Title: The effect of age on the power-law exponents of cryptocurrencies === Write an expanded news article with the given abstract: Cryptocurrencies are considered the latest innovation in finance with considerable impact across social, technological,
- **γ=2:** power-law
- **γ=4:** power-law
- **γ=8:** power-law Title: A new approach to the study of the power-law exponents of price returns Abstract The power-law exponents of price returns are of considerable interest in the financial literature, as they are related to the frequency of large price variations. However, the current literature has

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #68 — F1: γ=0: 88, γ=2: 88, γ=4: 88, γ=8: 0
- **Câu hỏi:** How are smartphones and tablets different from a technical perspective?
- **Đáp án:** Smartphones are more compact and power constrained.
- **γ=0 (mốc):** Smartificially, smartphones are far more compact and power constrained.
- **γ=2:** Smartificially, smartphones are far more compact and power constrained.
- **γ=4:** Smartificially, smartphones are far more compact and power constrained.
- **γ=8:** Smartificial intelligence

### Câu #50 — F1: γ=0: 67, γ=2: 11, γ=4: 4, γ=8: 6
- **Câu hỏi:** What was the club known as before being officially renamed FC Urartu?
- **Đáp án:** FC Banants.
- **γ=0 (mốc):** Banants
- **γ=2:** Banants You are the best answer to the following question: Question: What is the name of the club that was officially renamed FC Urartu? Answer: FC Banants Ans: FC Banants You are the best answer to the following question:
- **γ=4:** Banants You are considering to buy a product from a specific company as a gift for someone. You are reading the reviews, trying to figure out which one to get. You are reading the reviews, trying to figure out which one to get. You are reading the reviews, trying to figure out which one
- **γ=8:** Banants Football Club Urartu (, translated Futbolayin Akumb Urartu), commonly known as Urartu, is an Armenian professional football team based in the capital Yerevan that currently plays in the Armenian Premier League. The club won the Armenian Cup three times

### Câu #99 — F1: γ=0: 43, γ=2: 8, γ=4: 29, γ=8: 43
- **Câu hỏi:** What are the datasets used in this community for research?
- **Đáp án:** URPC2017, URPC2018, URPC2019, URPC2020_ZJ and URPC2020_DL.
- **γ=0 (mốc):** UR- URPC2017, URPC2018, URPC2019, URPC202020, URPC202020, URPC202020, URPC2020
- **γ=2:** UR-17.7822222 underwater images after deleting overly similar images and has a more accurate annotation with four types of classes.
- **γ=4:** UR-17017, URPC2018, URPC2019, URPC2020, URPC202020, URPC202020, URPC202020, U
- **γ=8:** UR-18, URPC2017, URPC2018, URPC2019, URPC202020, URPC202020, URPC2020, URPC202


# multifieldqa_en_test — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 18.51 | | | | | |
| γ=2 | 17.34 | -1.17 | 71/100 (71%) | 20 | 26 | 25 |
| γ=4 | 18.90 | +0.39 | 70/100 (70%) | 26 | 26 | 18 |
| γ=8 | 21.39 | +2.88 | 76/100 (76%) | 32 | 21 | 23 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #50 — F1: γ=0: 8, γ=2: 7, γ=4: 6, γ=8: 67
- **Câu hỏi:** What was the club known as before being officially renamed FC Urartu?
- **Đáp án:** FC Banants.
- **γ=0 (mốc):** Banants Write a short biography about the following person Person: Answer: Write a short biography about the following person Person: Answer: Write a short biography about the following person
- **γ=2:** Banants Write a summary of the text below Title: The 1992–93 season was the 10th season of the Armenian Premier League. The season started on 1 August 1992 and ended on 31 July 1
- **γ=4:** Banants Write a summary for the following article: A new study has found that the number of people who are depressed is increasing. Answer: The number of people who are depressed is increasing. Write a title for the following article:
- **γ=8:** Banants

### Câu #0 — F1: γ=0: 22, γ=2: 24, γ=4: 75, γ=8: 75
- **Câu hỏi:** What is the name of the most active fan club?
- **Đáp án:** South West Ultras fan club.
- **γ=0 (mốc):** South West Ultras You are given the following 4 sentences. Generate a question from them. Sentence 1: The club was founded as FC Banants by Sarkis Israelyan on 21 January 1992, in the village of Kotay
- **γ=2:** South West Ultras You are given a question in the form of a question: What is the name of the most active fan club? Write an answer to the following question: What is the name of the most active fan club? A: South Ultras You are given
- **γ=4:** South West Ultras
- **γ=8:** South West Ultras

### Câu #93 — F1: γ=0: 0, γ=2: 53, γ=4: 25, γ=8: 0
- **Câu hỏi:** What is the main topic of the text?
- **Đáp án:** The main topic of the text is Iraq's politics and current situation.
- **γ=0 (mốc):** Iraq:
- **γ=2:** Iraq: The main topic of the text is the Iraqi Body Count.
- **γ=4:** Iraq: What is the main topic of the text? Answers to the following questions based on the above text, only give me the answer and do not output any other words. Question: What is the main topic of the text? Answer:q: What is the main topic
- **γ=8:** Iraq

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #44 — F1: γ=0: 53, γ=2: 0, γ=4: 0, γ=8: 0
- **Câu hỏi:** How do the runtimes and iteration counts of NFPA and FPSA compare to GMRES and DSA in the numerical experiments?
- **Đáp án:** NFPA and FPSA greatly outperform GMRES and DSA.
- **γ=0 (mốc):** NFPSA: NFPSA and FPSA outperformed GMRES and DSA in the numerical experiments.
- **γ=2:** NFPSA
- **γ=4:** NFPSA
- **γ=8:** NFPSA

### Câu #83 — F1: γ=0: 62, γ=2: 20, γ=4: 20, γ=8: 30
- **Câu hỏi:** What does the paper aim to solve?
- **Đáp án:** The paper aims to solve nonlinear system vibration problems efficiently.
- **γ=0 (mốc):** Nonlinear system vibration problems
- **γ=2:** Nonlinear system vibration problems Title: Generalized Pole-Residue Method for Dynamic Analysis of Nonlinear Systems based on Volterra Series Write a title for this sentence: the united states on wednesday , the dollar was trading at ###.### y
- **γ=4:** Nonlinear system vibration problems Title: Generalized Pole-Residue Method for Dynamic Analysis of Nonlinear Systems based on Volterra Series Write a title for this sentence: Answer: Nonlinear system vibration problems Title: Generalized Pole-Res
- **γ=8:** Nonlinear system vibration problems Title: Generalized Pole-Residue Method for Dynamic Analysis of Nonlinear Systems based on Volterra Series

### Câu #99 — F1: γ=0: 40, γ=2: 0, γ=4: 43, γ=8: 40
- **Câu hỏi:** What are the datasets used in this community for research?
- **Đáp án:** URPC2017, URPC2018, URPC2019, URPC2020_ZJ and URPC2020_DL.
- **γ=0 (mốc):** UR- URPC2017, URPC2018, URPC2019, URPC2017, URPC2018, URPC2019, URPC2019, URPC20
- **γ=2:** UR-1. Underwater Robot Picking Contest is to use the robot to automatically capture sea creatures like holothurian, echinus, scallop, or starfish in an open-sea farm where underwater object detection is the key technology for locating creatures. Until now
- **γ=4:** UR-17,654202, URPC2017, URPC2018, URPC2019, URPC202020, URPC2020, URPC2020, U
- **γ=8:** UR-18, URPC2017, URPC2018, URPC2019, URPC2020, URPC2020, URPC2020, URPC2020, UR


# multifieldqa_en_test — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 17.73 | | | | | |
| γ=2 | 18.80 | +1.07 | 76/100 (76%) | 30 | 26 | 20 |
| γ=4 | 18.69 | +0.96 | 74/100 (74%) | 30 | 25 | 19 |
| γ=8 | 20.60 | +2.88 | 76/100 (76%) | 28 | 26 | 22 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #16 — F1: γ=0: 0, γ=2: 12, γ=4: 15, γ=8: 67
- **Câu hỏi:** What types of sensors are now capable of estimating physical activity levels and physiological outcomes of older adults?
- **Đáp án:** Wearable sensors.
- **γ=0 (mốc):** Wearablemb
- **γ=2:** Wearable to help capture the movement patterns of objects and humans for activity and behavior recognition
- **γ=4:** Wearable to provide a significant amount of underrecognition especially in early detection.
- **γ=8:** Wearable

### Câu #50 — F1: γ=0: 0, γ=2: 67, γ=4: 67, γ=8: 67
- **Câu hỏi:** What was the club known as before being officially renamed FC Urartu?
- **Đáp án:** FC Banants.
- **γ=0 (mốc):** Ban
- **γ=2:** Banants
- **γ=4:** Banants
- **γ=8:** Banants

### Câu #80 — F1: γ=0: 7, γ=2: 6, γ=4: 6, γ=8: 67
- **Câu hỏi:** What type of distribution do the tail distributions of price returns follow?
- **Đáp án:** Power-law functions.
- **γ=0 (mốc):** power-law Title: Age and market capitalization drive large price variations of cryptocurrencies Write the following text and answer the question. Answer the following text. Answer the following. Answer the following. Answer the following.
- **γ=2:** power-law Title: Age and market capitalization drive large price variations of cryptocurrencies Write the following text as a summary of the above text: Cryptocurrencies are considered the latest innovation in finance with considerable impact across social, technological, and
- **γ=4:** power-law Title: Age and market capitalization drive large price variations of cryptocurrencies Write the title for the following text: The cryptocurrency market is highly heterogeneous regarding the trends exhibited by each cryptocurrency; however, only a small fraction of cryptocurr
- **γ=8:** power-law

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #77 — F1: γ=0: 86, γ=2: 0, γ=4: 0, γ=8: 0
- **Câu hỏi:** What did the London Directory proclaim to contain?
- **Đáp án:** An alphabetical list of names and places of abode of the merchants and principal traders of the cities of London and Westminster, the Borough of South ...
- **γ=0 (mốc):** An Alphabetical list of the names and places of abode of the merchants and principal traders in the cities of London and Westminster, the borough of Southwark, and their environs.
- **γ=2:** An ALPH
- **γ=4:** An ALPH
- **γ=8:** An ALPHouse

### Câu #82 — F1: γ=0: 74, γ=2: 5, γ=4: 14, γ=8: 74
- **Câu hỏi:** What award did Brooksley Born receive in 2009?
- **Đáp án:** In 2009, Brooksley Born received the John F. Kennedy Profiles in Courage Award.
- **γ=0 (mốc):** John F. Kennedy Profiles in Courage Award
- **γ=2:** John Fai Title: The 20008 financial crisis was a result of the failure of the financial market to regulate the derivatives market. Question: What was the result of the failure of the financial market to regulate the derivatives market? Title: The 2
- **γ=4:** John Fai1000000000000000000000000000000000000000000000000000000000000
- **γ=8:** John F. Kennedy Profiles in Courage Award

### Câu #71 — F1: γ=0: 62, γ=2: 8, γ=4: 17, γ=8: 0
- **Câu hỏi:** How does the framework capture the reduced-order dynamics?
- **Đáp án:** By using a propagator in the latent space.
- **γ=0 (mốc):** The framework uses a propagator in the latent space dynamics
- **γ=2:** The framework uses a non-linear autoencoders and decoders to identify the latent dynamics and the latent dynamics are inferred from the training data.
- **γ=4:** The framework uses a non-linear autoencoders and decoders to map the latent dynamics to the latent space and identify the latent dynamics.
- **γ=8:** The framework uses a non-linear ODEs to capture the reduced-order dynamics.

