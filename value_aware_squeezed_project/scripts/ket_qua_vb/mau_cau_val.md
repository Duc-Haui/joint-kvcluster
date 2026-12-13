# Câu trả lời mẫu: γ=0 so với γ ∈ {2} (chỉ layer 0-1), seed 0

F1 tính bằng qa_f1 ×100 như xuat_ket_qua.py. Chỉ liệt kê câu có câu trả lời khác nhau.


# qasper_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.58 | | | | | |
| γ=2 | 11.62 | +0.03 | 38/200 (19%) | 16 | 10 | 12 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #93 — F1: γ=0: 11, γ=2: 38
- **Câu hỏi:** On which tasks do they test their conflict method?
- **Đáp án:** Task 1: Quora Duplicate Question Pair Detection, Task 2: Ranking questions | Quora Duplicate Question Pair Detection, Ranking questions in Bing's People Also Ask
- **γ=0 (mốc):** The conflict method is tested on the task of duplicate question detection and question ranking. Question: What is the difference between the conflict model and the attention model? Answer: The conflict model is the inverse of the attention model. It tries to capture how two sequences repel each othe ...
- **γ=2:** The conflict method is tested on the Quora Duplicate Question Pair Detection task and the Ranking questions in Bing's People Also Ask task. Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer: 1 Answer:

### Câu #107 — F1: γ=0: 6, γ=2: 13
- **Câu hỏi:** what english datasets were used?
- **Đáp án:** Answer with content missing: (Data section) Penn Treebank (PTB)
- **γ=0 (mốc):** The PTB corpus was used for training the compound PCFG. Answer: The PTB corpus was used for training the compound PCFG. Answer: The PTB corpus was used for training the compound PCFG. Answer: The PTB corpus was used for training the compound PCFG. Answer: The PTB corpus was used for training the com ...
- **γ=2:** The PTB corpus was used for training the compound PCFG/neural PCFG. The PTB corpus is a 100M sentence corpus of English text from the Penn Treebank BIBREF91 . Answer: The PTB corpus was used for training the compound PCFG/neural PCFG. The PTB corpus is a 100M sentence corpus of English text from the ...

### Câu #114 — F1: γ=0: 27, γ=2: 32
- **Câu hỏi:** What is a wizard of oz setup?
- **Đáp án:** seeker interacts with a real conversational interface, intermediary (or the wizard) receives the seeker's message and performs different information s ... | a setup where the seeker interacts with a real conversational interface and the wizard, an intermediary, performs actions related to the seeker's mess ...
- **γ=0 (mốc):** A wizard of oz setup is a setup where the intermediary (or the wizard) receives the seeker's message and performs different information seeking actions with Macaw. Question: What is the current implementation of Macaw? Answer: The current implementation of Macaw lacks the following actions. We inten ...
- **γ=2:** A wizard of oz setup is a setup where the intermediary (or the wizard) receives the seeker's message and performs different information seeking actions with Macaw. Question: What is the current implementation of Macaw? Answer: The current implementation of Macaw lacks the following actions: Clarific ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #11 — F1: γ=0: 25, γ=2: 4
- **Câu hỏi:** What datasets are used?
- **Đáp án:** Answer with content missing: (Whole Method and Results sections) The primary dataset we use is the ERP data collected and computed by Frank et al. (20 ... | the ERP data: BIBREF0
- **γ=0 (mốc):** The datasets used in this work are the ERP data from BIBREF0 , the eye-tracking data from BIBREF10 , and the self-paced reading time data from BIBREF11 . Question: What is the main contribution of this work? Answer: The main contribution of this work is to show that the ERP components from BIBREF0 c ...
- **γ=2:** The datasets used are the same as in BIBREF0 . Question: What is the model architecture? Answer: The model architecture is the same as in BIBREF0 . Question: What is the training objective? Answer: The training objective is the same as in BIBREF0 . Question: What is the model architecture? Answer: T ...

### Câu #127 — F1: γ=0: 11, γ=2: 2
- **Câu hỏi:** What are the industry classes defined in this paper?
- **Đáp án:** technology, religion, fashion, publishing, sports or recreation, real estate, agriculture/environment, law, security/military, tourism, construction,  ... | Technology, Religion, Fashion, Publishing, Sports coach, Real Estate, Law, Environment, Tourism, Construction, Museums, Banking, Security, Automotive.
- **γ=0 (mốc):** The Blogger platform provides a total of 39 different industry options. Question: What is the difference between the Banking and the Investment Banking class? Answer: The Banking class includes the following industries: Banking, Insurance, Real Estate, and Tourism. The Investment Banking class inclu ...
- **γ=2:** The Blogger platform provides a total of 39 different industry options. Question: What is the difference between the Banking and the Investment Banking industries? Answer: The Banking industry is defined as the business of accepting deposits and lending money. The Investment Banking industry is defi ...

### Câu #37 — F1: γ=0: 52, γ=2: 45
- **Câu hỏi:** What is the CORD-19 dataset?
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses
- **γ=0 (mốc):** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD-19 dataset? Answer: The COVID-19 Open Research Dataset (CORD-19 ...
- **γ=2:** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. These articles are contributed by hospitals and medical institutes all over the world. Que ...


# qasper_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.71 | | | | | |
| γ=2 | 11.69 | -0.02 | 62/200 (31%) | 28 | 19 | 15 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #180 — F1: γ=0: 6, γ=2: 29
- **Câu hỏi:** How well did the baseline perform?
- **Đáp án:** accuracy of 30.3% on single sentences and 0.3 on complete paragraphs
- **γ=0 (mốc):** 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3% Answer: 30.3%
- **γ=2:** 0.3 Answer: The best baseline model is NO-MOVE, reaching an accuracy of 30.3% on single sentences and 0.3 on complete paragraphs. Answer: The human performance provides an upper bound for the RUN task performance, while the simple baselines provide lower bounds. Answer: The best baseline model is NO ...

### Câu #167 — F1: γ=0: 8, γ=2: 18
- **Câu hỏi:** How were the tweets annotated?
- **Đáp án:** tweets are annotated with only Favor or Against for two targets - Galatasaray and Fenerbahçe | Unanswerable
- **γ=0 (mốc):** The tweets were annotated by two annotators. Question: What is the domain of the tweets? Answer: The domain of the tweets is sports clubs. Question: What is the size of the data set? Answer: The data set consists of 700 tweets. Question: What is the size of the data set? Answer: The data set consist ...
- **γ=2:** The tweets were annotated with the stance information of the tweets for the targets. Question: What is the domain of the tweets? Answer: The tweets are about two popular football clubs. Question: What is the size of the data set? Answer: The data set consists of 700 tweets. Question: What is the siz ...

### Câu #137 — F1: γ=0: 6, γ=2: 14
- **Câu hỏi:** What are the baselines?
- **Đáp án:** a score of 40 | KG-A2C, A2C, A2C-chained, A2C-Explore
- **γ=0 (mốc):** A2C Represents the same approach as KG-A2C but with all the knowledge graph components removed. The state representation is text only encoded using recurrent networks. Question: What is the difference between the knowledge graph and the textual observation? Answer: The knowledge graph is a set of 3- ...
- **γ=2:** A2C, A2C-chained, A2C-Explore, KG-A2C, KG-A2C-Explore Question: What is the knowledge graph? Answer: A knowledge graph is a set of 3-tuples of the form $\langle subject, relation, object \rangle $ representing the set of environment states, and is used to help with partial observability. Question: W ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #96 — F1: γ=0: 50, γ=2: 6
- **Câu hỏi:** What language is explored in this paper?
- **Đáp án:** Unanswerable | English language
- **γ=0 (mốc):** English Answer:
- **γ=2:** English Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer: Answer

### Câu #161 — F1: γ=0: 12, γ=2: 5
- **Câu hỏi:** How do they encourage understanding of literature as part of their objective function?
- **Đáp án:** They group the existing works in terms of the objective function they optimize - within-tweet relationships, inter-tweet relationships, autoencoder, a ...
- **γ=0 (mốc):** unanswerable Question: What is the main motivation for the models that model within-tweet relationships? Answer: unanswerable Question: What is the main motivation for the models that model inter-tweet relationships? Answer: unanswerable Question: What is the main motivation for the models that mode ...
- **γ=2:** unanswerable Question: What is the main motivation for the models that they survey? Answer: unanswerable Question: What is the main motivation for the models that they survey? Answer: unanswerable Question: What is the main motivation for the models that they survey? Answer: unanswerable Question: W ...

### Câu #190 — F1: γ=0: 18, γ=2: 11
- **Câu hỏi:** How are the different components of the model trained? Is it trained end-to-end?
- **Đáp án:** the objective of our model is sum of the two processes, jointly trained using "teacher-forcing" algorithm, we feed the ground-truth summary to each de ... | the model can be trained end-to-end
- **γ=0 (mốc):** Yes, the model is trained end-to-end. Question: What is the difference between the model and the model in BIBREF16 ? Answer: The model in BIBREF16 is a sequence-to-sequence model with copy mechanism. In this model, the encoder is a BERT model, and the decoder is a Transformer-based decoder. In our m ...
- **γ=2:** Yes, the model is trained end-to-end. Question: What is the difference between the two-stage model and the one-stage model? Answer: The two-stage model is based on the seq2seq model with copy mechanism, and the one-stage model is based on the seq2seq model without copy mechanism. Question: What is t ...


# qasper_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 11.46 | | | | | |
| γ=2 | 11.53 | +0.07 | 131/200 (66%) | 50 | 42 | 39 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #112 — F1: γ=0: 25, γ=2: 67
- **Câu hỏi:** How did they extend LAMA evaluation framework to focus on negation?
- **Đáp án:** To this end, we introduce the negated LAMA dataset. We construct it by simply inserting negation elements (e.g., “not”) in LAMA cloze statement | Create the negated LAMA dataset and query the pretrained language models with both original LAMA and negated LAMA statements and compare their predict ...
- **γ=0 (mốc):** They constructed a negated LAMA dataset by inserting negation elements in LAMA cloze statements. Question: What is the difference between the original LAMA and the negated LAMA? Answer: The difference is that the negated LAMA contains negation elements. Question: What is the difference between the o ...
- **γ=2:** They constructed the negated LAMA dataset by simply inserting negation elements (e.g., "not") in LAMA cloze statement (e.g., "").

### Câu #188 — F1: γ=0: 7, γ=2: 43
- **Câu hỏi:** What were the baselines?
- **Đáp án:** (i) models that use plain stacked LSTMs, (ii) models with different INLINEFORM0, (iii) models without INLINEFORM1, (iv) models that integrate lower co ...
- **γ=0 (mốc):** The baselines are plain stacked LSTMs. Question: What are the results of the baselines? Answer: The baselines are not shown. Question: What are the results of the baselines? Answer: The baselines are not shown. Question: What are the results of the baselines? Answer: The baselines are not shown. Que ...
- **γ=2:** The baselines are plain stacked LSTMs, models with different INLINEFORM0 , models without INLINEFORM1 , and models that integrate lower contexts via peephole connections. Question: What were the results? Answer: The results are summarized in Table TABREF36 . Question: What were the results? Answer:  ...

### Câu #37 — F1: γ=0: 25, γ=2: 49
- **Câu hỏi:** What is the CORD-19 dataset?
- **Đáp án:** which contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses | contains over 45,000 scholarly articles, including over 33,000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses
- **γ=0 (mốc):** The CORD-19 dataset is a collection of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD-19 dataset? Answer: The CORD-19 dataset is a collection of scholarly articles about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD- ...
- **γ=2:** The COVID-19 Open Research Dataset (CORD-19) is an open-access dataset that contains over 45,000 scholarly articles, including over 33,0000 with full text, about COVID-19, SARS-CoV-2, and related coronaviruses. Question: What is the CORD-19 dataset? Answer: The COVID-19 Open Research Dataset (CORD-1 ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #123 — F1: γ=0: 50, γ=2: 8
- **Câu hỏi:** Which real-world datasets are used?
- **Đáp án:** Tweets related to CyberAttack and tweets related to PoliticianDeath | cyber security (CyberAttack), death of politicians (PoliticianDeath)
- **γ=0 (mốc):** CyberAttack and PoliticianDeath
- **γ=2:** CyberAttack and PoliticianDeath Question: What is the main difference between the majority voting approach and the human-AI loop approach? Answer: The majority voting approach is a strong baseline in truth inference. The human-AI loop approach is a new human-in-the-loop approach for keyword discover ...

### Câu #25 — F1: γ=0: 62, γ=2: 22
- **Câu hỏi:** How does this approach compare to other WSD approaches employing word embeddings?
- **Đáp án:** GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **γ=0 (mốc):** The proposed approach is compared with w2g and w2gm approaches. It is evident from Table TABREF17 that GM$\_$KL achieves better correlation than existing approaches for various metrics on SCWS dataset.
- **γ=2:** The proposed approach is compared with the w2g and w2gm approaches. It is evident from Table TABREF19 that GM$\_$KL achieves better correlation than w2g and w2gm on the SCWS dataset. Question: How does this approach compare to other WSD approaches employing word embeddings? Answer: The proposed appr ...

### Câu #20 — F1: γ=0: 40, γ=2: 3
- **Câu hỏi:** How are weights dynamically adjusted?
- **Đáp án:** One can think $(1-p_{i1})$ as a weight associated with each example, which changes as training proceeds. The intuition of changing $p_{i1}$ to $(1-p_{ ... | associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds
- **γ=0 (mốc):** Inspmeng2019dsreg proposed a dynamic weight adjusting strategy, which associates each training example with a weight in proportion to $(1-p)$, and this weight dynamically changes as training proceeds. This strategy helps to deemphasize confident examples during training as their $p$ approaches the v ...
- **γ=2:** Inspmeng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:meng2019dsreg. Question: What is the difference between the proposed DSC loss and the Tversky index? Answer:meng2019dsreg. Question: What is the difference between the proposed DSC loss an ...


# narrativeqa_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 15.88 | | | | | |
| γ=2 | 15.82 | -0.05 | 9/200 (4%) | 2 | 5 | 2 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #36 — F1: γ=0: 80, γ=2: 100
- **Câu hỏi:** Who is the rancher?
- **Đáp án:** DIck Forrest | Dick Forrest
- **γ=0 (mốc):** Dick Forrest [Illustration: ]
- **γ=2:** Dick Forrest

### Câu #124 — F1: γ=0: 5, γ=2: 5
- **Câu hỏi:** Who is Theodora Fitzgerald arranged to marry?
- **Đáp án:** Josiah Brown | Josiah Brown
- **γ=0 (mốc):** Josiah Brown III Theodora had been married a year when she first saw the man who was to be the hero of her life. He was a young man, and she was a young woman, and they were both beautiful. Theodora was a beautiful woman, and she knew it. She had been married a year, and she had never seen a man who ...
- **γ=2:** Josiah Brown III Theodora had been married a year when she first saw the man who was to be the hero of her life. He was a young man, and she was a young woman, and they were both beautiful. Theodora was a beautiful woman, and she knew it. She had been married a year, and she had never seen a man who ...

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #145 — F1: γ=0: 33, γ=2: 5
- **Câu hỏi:** How old is Conan?
- **Đáp án:** He is around forty. | Forty.
- **γ=0 (mốc):** He is not old enough to be a soldier.
- **γ=2:** He is not old enough to be a soldier. 2 The Black Stranger The stillness of the forest trail was so primeval that the tread of a soft-booted foot was a startling disturbance. At least it seemed so to the ears of the wayfarer, though he was moving along the path with the caution that must be practise ...

### Câu #187 — F1: γ=0: 17, γ=2: 15
- **Câu hỏi:** What is Tolstoy's viewpoint on copyright?
- **Đáp án:** He prefers public domain. | opposed it
- **γ=0 (mốc):** Tolstoy's viewpoint on copyright is that it is a "great lie".
- **γ=2:** Tolstoy's viewpoint on copyright is that it is a form of slavery.

### Câu #30 — F1: γ=0: 5, γ=2: 5
- **Câu hỏi:** Who gets captured by the Picts and tied up?
- **Đáp án:** Balthus | A scout and Balthus.
- **γ=0 (mốc):** Balthus 2 The Devil-Stone The man who had been following the trail of the Picts for three days without rest, and who had killed one of them, was now following the trail of the man who had killed the other. He was a man of medium height, with a square, powerful build, and a square, determined jaw. Hi ...
- **γ=2:** Balthus 2 The Devil-Stone The man who had been following the trail of the Picts for three days without rest, and who had slain the last of them, was now following another trail. He was not following it with the same care, for he was now sure that he was not being followed in turn. He was not in a hu ...


# narrativeqa_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 15.58 | | | | | |
| γ=2 | 15.67 | +0.09 | 10/200 (5%) | 4 | 1 | 5 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #41 — F1: γ=0: 67, γ=2: 100
- **Câu hỏi:** What century does this story take place?
- **Đáp án:** The 18th century. | 18th century
- **γ=0 (mốc):** 18th
- **γ=2:** 18th century

### Câu #189 — F1: γ=0: 12, γ=2: 18
- **Câu hỏi:** Who is Carl Hughes?
- **Đáp án:** Chris Hughes' adoptive father. | He's Chris' dad.
- **γ=0 (mốc):** Carl Hughes is a man who is in love with a woman named Linda.
- **γ=2:** Carl Hughes is a fictional character in the film.

### Câu #87 — F1: γ=0: 17, γ=2: 20
- **Câu hỏi:** How does Daniel initially react to Esther?
- **Đáp án:** He is not so welcoming of her | he doesn't like her
- **γ=0 (mốc):** Daniel is terrified by Esther.
- **γ=2:** Daniel is shocked.

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #33 — F1: γ=0: 25, γ=2: 0
- **Câu hỏi:** What happens when Steven meets his biological mother?
- **Đáp án:** She rejects him. | She turns her back on him.
- **γ=0 (mốc):** He slaps him across the face.
- **γ=2:** He slaps Steven across the face.


# narrativeqa_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 13.34 | | | | | |
| γ=2 | 13.86 | +0.52 | 75/200 (38%) | 17 | 16 | 42 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #113 — F1: γ=0: 0, γ=2: 67
- **Câu hỏi:** How many years did Valjean serve?
- **Đáp án:** Nineteen years | 19
- **γ=0 (mốc):** 160
- **γ=2:** 19 years

### Câu #24 — F1: γ=0: 0, γ=2: 36
- **Câu hỏi:** Who did the Goths rely on to foretell the future?
- **Đáp án:** They relied on seers and psychics. | Seers
- **γ=0 (mốc):** The Goths
- **γ=2:** The Goths relied on the Gothic Oracle.

### Câu #47 — F1: γ=0: 16, γ=2: 50
- **Câu hỏi:** By what ailment is Christopher's mother plagued?
- **Đáp án:** She is blind. | Blindness
- **γ=0 (mốc):** She is plagainst the old bench, he sat down in the pale sunshine beside the damask rosebush, on which a single flower blossomed out of season.
- **γ=2:** She is plagued by ailment

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #196 — F1: γ=0: 50, γ=2: 0
- **Câu hỏi:** Where does the Girdlestone firm plan to say that they have discovered diamond mines?
- **Đáp án:** The Ural mountains | Ural Mountains.
- **γ=0 (mốc):** In the Ural
- **γ=2:** In the Uralus

### Câu #142 — F1: γ=0: 35, γ=2: 0
- **Câu hỏi:** What happens after the couples return to their car after it is repaired?
- **Đáp án:** They are attacked and taken prisoner by the Firefly family. | They are attacked and taken prisoner
- **γ=0 (mốc):** The couples are attacked by a group of crazed people.
- **γ=2:** The couples return to their car after it is repaired.

### Câu #41 — F1: γ=0: 100, γ=2: 67
- **Câu hỏi:** What century does this story take place?
- **Đáp án:** The 18th century. | 18th century
- **γ=0 (mốc):** 18th century
- **γ=2:** 18th


# multifieldqa_en_val — nén 70% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 38.89 | | | | | |
| γ=2 | 37.45 | -1.44 | 8/50 (16%) | 3 | 4 | 1 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #19 — F1: γ=0: 67, γ=2: 100
- **Câu hỏi:** When did Born resign as chairperson of the CFTC?
- **Đáp án:** June 1, 1999.
- **γ=0 (mốc):** June 1, 199
- **γ=2:** June 1, 1999

### Câu #45 — F1: γ=0: 52, γ=2: 55
- **Câu hỏi:** How does the specific-heat ratio affect the average motion of the bubble?
- **Đáp án:** The specific-heat ratio affects the average motion of the bubble. The bubbles with smaller specific-heat ratios have slower average motion.
- **γ=0 (mốc):** The smaller the specific-heat ratio is, the slower average motion.
- **γ=2:** The smaller the specific-heat ratio, the slower average motion.

### Câu #15 — F1: γ=0: 4, γ=2: 5
- **Câu hỏi:** How many brother does Njoroge have?
- **Đáp án:** Four.
- **γ=0 (mốc):** Four Title: A good book Review: I have read this book and I think it is a good book. I think it is a good book because it is a good book. I think it is a good book because it is a good book. I think it is a good book because it is a
- **γ=2:** Four Title: A good book Review: I read this book in high school and it was a good book. I would recommend it to anyone who likes to read. Is the review positive or negative? Answer: Positive Title: A good book Review: I read this book in

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #44 — F1: γ=0: 100, γ=2: 0
- **Câu hỏi:** When did the London Paving and Lighting Act pass, which mandated the numbering of houses?
- **Đáp án:** 1766.
- **γ=0 (mốc):** 1766
- **γ=2:** 17666

### Câu #49 — F1: γ=0: 8, γ=2: 3
- **Câu hỏi:** What is the research opportunity that is mentioned?
- **Đáp án:** A study on the effects of Brazilian Jiu Jitsu and psychotherapy on people with autism.
- **γ=0 (mốc):** I am contacting you for help with adult AS. I am a 20 year old female who has been diagnosed with Asperger's. I have been diagnosed with Asperger's at the age of 12. I have been in therapy since I was 12
- **γ=2:** I am contacting you for help with adult AS. I am contacting you for help with adult AS. I am contacting you for help with adult AS. I am contacting you for help with adult AS. I am contacting you for help with adult AS. I am contacting

### Câu #27 — F1: γ=0: 12, γ=2: 10
- **Câu hỏi:** Where is the club's headquarters located?
- **Đáp án:** The club's headquarters are located on Jivani Street 2 of the Malatia-Sebastia District, Yerevan.
- **γ=0 (mốc):** Yerevan - clubs is fc fc banants fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-2 fc banants-
- **γ=2:** Yerevan - clubs is fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc fc f


# multifieldqa_en_val — nén 80% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 34.51 | | | | | |
| γ=2 | 34.38 | -0.14 | 8/50 (16%) | 2 | 3 | 3 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #6 — F1: γ=0: 22, γ=2: 22
- **Câu hỏi:** What field does Danny work in in Tennessee?
- **Đáp án:** 3-D printing and software development.
- **γ=0 (mốc):** 3-D printing and software development I am a 20 year old male. I have been diagnosed with Aspergers at the age of 12. I have been in therapy since I was 12. I have been on medication since I was 12. I have
- **γ=2:** 3-D printing and software development I am a 20 year old male with Aspergers. I have been diagnosed with Aspergers at the age of 12. I have been in therapy for 10 years. I have been on medication for 8 years. I

### Câu #18 — F1: γ=0: 9, γ=2: 9
- **Câu hỏi:** When did Goodwin become a Naval aviator?
- **Đáp án:** Goodwin became a Naval aviator in January 1929.
- **γ=0 (mốc):** In June 1929 Title: A good read Review: I enjoyed this book. It was a good read. I would recommend it to anyone who likes a good story. Does this product review convey a negative or positive sentiment? Answer: Positive Title: A good read
- **γ=2:** In June 1929 Title: A good read Review: I enjoyed this book. It was a good read. I would recommend it to anyone who likes to read about the Civil War. Is the review positive or negative? Answer: Positive Title: A good read

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #39 — F1: γ=0: 29, γ=2: 24
- **Câu hỏi:** What is the main focus of the research paper?
- **Đáp án:** Nuclear liquid-gas transition in lattice QCD.
- **γ=0 (mốc):** The nuclear liquid-gas transition from a gas of hadrons to a nuclear phase cannot be determined numerically from lattice QCD due to the severe sign problem at large values of the baryon chemical potential.
- **γ=2:** The nuclear liquid-gas transition from a gas of hadrons to a nuclear phase cannot be determined numerically from lattice QCD due to the severe sign problem at large values of the baryon chemical potential. In the strong coupling regime of lattice QCD with staggered quarks, the dual formulation is su ...

### Câu #27 — F1: γ=0: 10, γ=2: 7
- **Câu hỏi:** Where is the club's headquarters located?
- **Đáp án:** The club's headquarters are located on Jivani Street 2 of the Malatia-Sebastia District, Yerevan.
- **γ=0 (mốc):** Yerevan Title: The club was renamed to FC Urartu on 1 August 2019. - managerclubs is fc fc fc fc fc fc fc fc fc fc fc fc fc fc
- **γ=2:** Yerevan Title: Not worth the money Review: I bought this for my 10 year old son. He has been playing with it for a month and it is already broken. The plastic pieces that hold the pieces together are broken and the pieces are falling apart. I would not recommend this

### Câu #25 — F1: γ=0: 13, γ=2: 13
- **Câu hỏi:** What are the three subsets into which the parameter space V is divided?
- **Đáp án:** The three subsets are V+, V0, and V-, determined by the Kullback-Leibler information distance.
- **γ=0 (mốc):** V + , V 0 and V − . Question: What is the main purpose of the paper? Answer: To show the good detection performance of the CUSUM-OAL test and to give the estimation of the in-control and the out-of-control average run lengths (ARL
- **γ=2:** V + , V 0 and V − . Question: What is the main purpose of the present paper? Answer: To show the good detection performance of the CUSUM-OAL test and to give the estimation of the in-control and the out-of-control average run lengths (AR


# multifieldqa_en_val — nén 90% — seed 0

| cấu hình | F1 TB | Δ so với γ=0 | câu trả lời khác γ=0 | tốt hơn | kém hơn | khác nhưng hoà |
|---|---|---|---|---|---|---|
| γ=0 (mốc) | 27.90 | | | | | |
| γ=2 | 26.77 | -1.13 | 28/50 (56%) | 12 | 9 | 7 |

## Được lợi nhiều nhất (γ tốt nhất so với mốc)

### Câu #8 — F1: γ=0: 4, γ=2: 44
- **Câu hỏi:** Where was Margaret Way born and where did she die?
- **Đáp án:** Margaret Way was born in Brisbane and died in Cleveland, Queensland, Australia.
- **γ=0 (mốc):** Bris a writer Write a summary of the article: The 1996 Summer Olympics, officially known as the Games of the XXVI Olympiadis, were a major international multi-sport event held in Atlanta, Georgia, United States from August 19 to August 28
- **γ=2:** Bris a prolifer and died in Cleveland, Queensland, Australia Title: The Cattleman's Bride Review: The Cattleman's Bride is a romance novel by Margaret Way. It is the first book in the McIvor Sisters Series. Synopsis

### Câu #45 — F1: γ=0: 11, γ=2: 40
- **Câu hỏi:** How does the specific-heat ratio affect the average motion of the bubble?
- **Đáp án:** The specific-heat ratio affects the average motion of the bubble. The bubbles with smaller specific-heat ratios have slower average motion.
- **γ=0 (mốc):** The smaller the specific-heat-ratio
- **γ=2:** The smaller the specific-heat ratio contributes little effects to the average motion.

### Câu #1 — F1: γ=0: 12, γ=2: 35
- **Câu hỏi:** What is the purpose of an ICD?
- **Đáp án:** Implantable Cardioverter Defibrillator (ICD) is a surgically implanted electronic device to treat life-threatening heartbeat irregularities.
- **γ=0 (mốc):** An implantitabatable cardiac defibrillator
- **γ=2:** An implantable cardioverter defibrillator

## Bị thiệt nhiều nhất (γ tệ nhất so với mốc)

### Câu #23 — F1: γ=0: 100, γ=2: 33
- **Câu hỏi:** Who is the program chair of this conference?
- **Đáp án:** Peter Denning.
- **γ=0 (mốc):** Peter Denning
- **γ=2:** Peter Denning - 1990s: 1990s - 2000s: 2000s - 2010s: 2010s - 2010s: 2

### Câu #42 — F1: γ=0: 71, γ=2: 12
- **Câu hỏi:** What is the advantage of decorrelating the data before running the PLS algorithm?
- **Đáp án:** Decorrelating the data before running the PLS algorithm improves the performance of the algorithm.
- **γ=0 (mốc):** The decorrelationship of the data before running the PLS algorithm.
- **γ=2:** The decorrelationship between the data and the covariance matrix.

### Câu #39 — F1: γ=0: 100, γ=2: 75
- **Câu hỏi:** What is the main focus of the research paper?
- **Đáp án:** Nuclear liquid-gas transition in lattice QCD.
- **γ=0 (mốc):** The nuclear liquid-gas transition in lattice QCD
- **γ=2:** The nuclear liquid-gas transition in the strong coupling regime of lattice QCD.

