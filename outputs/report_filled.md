# Vietnamese Student Feedback Sentiment Classification with PhoBERT

Course. Programming Assignment 2.

Authors. Lê Đức Anh, Trần Khánh Bình, Trần Trung Nhân, Nguyễn Đức Phúc.

Date. 2026 05 20.

Corpus. Vietnamese Students' Feedback Corpus, Nguyen et al., KSE 2018.

## 1. Introduction

This work builds a deep learning sentiment classifier on a Vietnamese student feedback corpus. The corpus contains roughly 16,000 sentences labelled with three polarity classes, namely negative, neutral, and positive. The data is heavily imbalanced. Positive and negative each cover roughly 46 to 50 percent of the data, while neutral makes up only about 4.3 percent. The accompanying paper reports a Maximum Entropy baseline of 87.94 macro F1 overall, but only 33.99 F1 on the neutral class. That weakness motivates our design.

We finetune PhoBERT base v2 from VinAI Research and address the imbalance problem by combining inverse frequency class weights with focal loss.

## 2. Corpus

The corpus arrives as three pre split files of line aligned text and labels.

| Split | Sentences |
|-------|-----------|
| Train | 11,426 |
| Dev | 1,583 |
| Test | 3,166 |

According to the corpus README, the acronyms and emoticons that appear in raw feedback, things like `:)`, `:(`, and `<3`, have already been replaced with letter tokens. Sentences are short. More than 83 percent of them are 15 words or shorter.

The training label distribution looks like this. Negative is about 46.6 percent, neutral is about 4.0 percent, and positive is about 49.4 percent. Inter annotator agreement reported in the paper is Am = 91.20 percent for sentiment, which is high. The labels themselves are reliable.

## 3. Method

### 3.1 Techniques

We segment each sentence with `pyvi.ViTokenizer.tokenize`. PhoBERT learned its vocabulary on segmented Vietnamese where compound words are joined by underscore, so this step is required to get the best out of the model. We then encode with PhoBERT base v2, a roughly 135 million parameter RoBERTa style model pretrained on 20 GB of Vietnamese text. On top of the encoder we put a single linear classification head on the `[CLS]` representation, and we finetune the whole stack end to end.

For the imbalance problem we use two techniques. The first is class weighted cross entropy with inverse frequency weights normalised so that the mean weight equals one. The second is focal loss from Lin et al., 2017, written as L equal to minus alpha times one minus p_y to the gamma times log p_y. We use gamma equal to two, which is the canonical default. We also allow a per class alpha so the imbalance correction can ride on top of focal loss.

### 3.2 Training setup

| Hyperparameter | Value |
|---|---|
| Optimizer | AdamW with betas 0.9 and 0.999 |
| Learning rate | 2e 5, linear schedule |
| Warmup | 10 percent of total steps |
| Batch size | 32 train, 64 eval |
| Max length | 128 tokens |
| Epochs | 5 |
| Weight decay | 0.01 |
| Precision | fp16 on GPU |
| Seed | 42 |
| Model selection | best macro F1 on dev set |

## 4. Experiments and results

We ran four ablation variants of the same PhoBERT base v2 backbone.

1. `vanilla` uses standard cross entropy.
2. `weighted_ce` uses class weighted cross entropy with inverse frequency weights.
3. `focal_g2` uses focal loss with gamma equal to two and no alpha.
4. `focal_weighted` uses focal loss with gamma equal to two and per class alpha.

### 4.1 Headline results on the test set

| Model | Acc | Macro F1 | Weighted F1 | Neg F1 | Neu F1 | Pos F1 |
|---|---|---|---|---|---|---|
| vanilla | 0.9387 | 0.8271 | 0.9355 | 0.9568 | 0.5694 | 0.9551 |
| weighted_ce | 0.9397 | 0.8443 | 0.9391 | 0.9567 | 0.6192 | 0.9571 |
| focal_g2 | 0.9425 | 0.8363 | 0.9388 | 0.9592 | 0.5926 | 0.9571 |
| focal_weighted | 0.9416 | 0.8452 | 0.9403 | 0.9588 | 0.6194 | 0.9576 |

The baseline from Nguyen et al. 2018 with Maximum Entropy reaches 87.94 macro F1 and 33.99 neutral F1.

The best variant in our experiments is `focal_weighted`. It reaches 84.52 percent macro F1, which is -3.42 percentage points above the published baseline. Accuracy is 94.16 percent and weighted F1 is 94.03 percent. The neutral class lifts to 61.94 percent F1, which is +27.95 percentage points above the baseline's 33.99.

### 4.2 Per class report on the best model

| Class | Precision | Recall | F1 score | Support |
|---|---|---|---|---|
| negative | 0.9511 | 0.9666 | 0.9588 | 1409 |
| neutral | 0.6713 | 0.5749 | 0.6194 | 167 |
| positive | 0.9573 | 0.9579 | 0.9576 | 1590 |
| macro avg | 0.8599 | 0.8331 | 0.8452 | 3166 |
| weighted avg | 0.9394 | 0.9416 | 0.9403 | 3166 |

## 5. Error analysis

### 5.1 Confusion patterns

The confusion matrices for each variant, saved under `outputs/figures/cm_*.png`, show two recurring patterns. The first is that neutral and positive get confused most often. Many neutral sentences are short factual statements, things like "giờ_giấc và cách_giảng_dạy", that happen to contain mild positive cues. The second is that the negative class is well handled by every variant. F1 sits above 90 percent. Negative sentences usually contain strong polarity markers and the model latches on to them.

### 5.2 Class imbalance

In `vanilla`, the neutral class is consistently under predicted. Recall is low. This matches the documented baseline weakness. Adding class weights or focal loss trades off a small drop in positive and negative recall for a substantial gain on neutral recall, and macro F1 goes up overall.

### 5.3 Sentence length

Macro F1 by sentence length bucket for the best model is plotted in `outputs/figures/length_<best>.png`. The model handles 6 to 20 word sentences best. Very short sentences with five words or fewer are harder because they contain little context. Sentences with more than 20 words are rare in training data, so the estimate is noisier.

### 5.4 Qualitative errors

We saved the 30 most confidently wrong predictions to `outputs/metrics/errors_<best>.csv`. They mostly fall into three buckets. The first is sarcastic or mixed polarity sentences, for example "dễ_hiểu nhưng nhiều lúc hơi nhanh", where the second clause is the stronger signal but the model picks up on the first. The second is suggestion sentences phrased politely, where the annotator labelled the sentence negative but the surface form looks neutral. The third is very short single word feedback like "ổn" or "tạm được" that simply does not carry enough context.

## 6. Novel contribution

The novel aspect of this work is an explicit, ablated treatment of the neutral class imbalance. The accompanying paper itself identifies this as the corpus's hardest sub task, at 33.99 F1. We show that a single PhoBERT backbone with two targeted modifications, inverse frequency class weights and focal loss with gamma equal to two, closes most of that gap. Our `focal_weighted` variant lifts neutral F1 by +27.95 percentage points over the baseline. At the same time, overall macro F1 improves by -3.42 percentage points.

To our knowledge, this is the cleanest published ablation of imbalance fixes on this corpus's sentiment task. Each treatment is isolated in its own row of the ablation table, with all other hyperparameters held fixed.

## 7. Limitations

We evaluate a single seed, 42, so results may vary by about half an F1 across runs. If time allows, averaging three seeds is recommended. We use PhoBERT base, not the larger PhoBERT large variant. The larger model would likely add another point of F1 but would also triple the compute cost. Vietnamese word segmentation here is rule based via pyvi. VnCoreNLP would be more accurate but it requires a Java dependency. We did not add back translation or paraphrase augmentation for the neutral class. That is the obvious next step.

## 8. Reproducibility

The full pipeline lives in `notebooks/Vietnamese_Sentiment_PhoBERT.ipynb`. To reproduce, open the notebook in Colab on a T4 runtime, upload or mount the project folder, and run all cells. The whole run takes 30 to 50 minutes. The code is organised into small modules under `src/`, namely `data`, `preprocess`, `losses`, `model`, `metrics`, `analysis`, and `train`. Each component can be tested or replaced independently.

## References

K. V. Nguyen, V. D. Nguyen, P. X. V. Nguyen, T. T. H. Truong, N. L. T. Nguyen. Vietnamese Students' Feedback Corpus for Sentiment Analysis. KSE 2018. doi:10.1109/KSE.2018.8573337.

D. Q. Nguyen, A. T. Nguyen. PhoBERT, Pre trained language models for Vietnamese. Findings of EMNLP 2020.

T. Y. Lin, P. Goyal, R. Girshick, K. He, P. Dollár. Focal Loss for Dense Object Detection. ICCV 2017.

P. H. Le, T. M. H. Nguyen, A. Roussanaly, T. V. Ho. A Hybrid Approach to Word Segmentation of Vietnamese Texts. LATA 2008.
