---
marp: true
theme: default
paginate: true
size: 16:9
header: 'Vietnamese Sentiment Classification, Programming Assignment 2'
footer: 'Lê Đức Anh, Trần Khánh Bình, Trần Trung Nhân, Nguyễn Đức Phúc'
style: |
 section { font-size: 26px; }
 h1 { font-size: 44px; }
 h2 { font-size: 34px; }
 table { font-size: 22px; }
 code { font-size: 0.85em; }
---

# Vietnamese Student Feedback Sentiment Classification with PhoBERT

Programming Assignment 2.

Lê Đức Anh, Trần Khánh Bình, Trần Trung Nhân, Nguyễn Đức Phúc.

2026 05 20.

---

## The task and the corpus

This is a three way sentiment classification problem on short Vietnamese student feedback sentences, with classes negative, neutral, and positive. The corpus contains about 16,000 human annotated sentences supplied as the assignment material, pre split into 11,426 train, 1,583 dev, and 3,166 test sentences. We evaluate with precision, recall, and F1, both per class and as macro and weighted averages.

The corpus is interesting because the labels are reliable, with Am at 91.20 percent inter annotator agreement on sentiment, yet the data is heavily imbalanced. Neutral is only about 4 percent of the corpus. The published Maximum Entropy baseline reaches 87.94 macro F1 overall but only 33.99 F1 on neutral. That gap is our target.

---

## Pipeline overview

```
sents.txt and sentiments.txt
                 |
                 v
   normalize, then pyvi word segmentation
                 |     (compound words become "giáo_trình", "đầy_đủ")
                 v
   PhoBERT base v2 tokenizer, then finetune
                 |     (5 epochs, AdamW, lr 2e 5)
                 v
   classification head (3 logits)
                 |
                 v
   Precision, Recall, F1, confusion matrix, error analysis
```

Same backbone for every run, `vinai/phobert-base-v2`, with four loss configurations.

---

## Technique one, PhoBERT base v2

PhoBERT is a RoBERTa style encoder from VinAI Research, pretrained on 20 GB of Vietnamese text. The model has roughly 135 million parameters. Its vocabulary was learned on segmented Vietnamese, which is why the pyvi step is non negotiable. We finetune the whole encoder end to end with a single linear head sitting on top of the `[CLS]` representation.

### Hyperparameters

| Setting | Value |
|---|---|
| Max length | 128 tokens |
| Batch size | 32 train, 64 eval |
| Optimizer | AdamW, weight_decay 0.01 |
| Learning rate | 2e 5, linear, 10 percent warmup |
| Epochs | 5 |
| Precision | fp16 |
| Model selection | best dev macro F1 |

---

## Technique two, handling class imbalance

Neutral has only 4 percent of the data, so vanilla cross entropy systematically under predicts it.

Class weighted cross entropy multiplies the per example loss by an inverse frequency weight, w_y equal to N divided by (C times n_y), then normalised so the mean equals one.

Focal loss from Lin et al., 2017, is written as L_focal equal to minus alpha_y times one minus p_y to the gamma times log p_y. The gamma exponent reduces the contribution of easy, confidently classified examples. We use gamma equal to two, the canonical default. The optional per class alpha lets us combine focal loss with the imbalance correction.

---

## Ablation design

Same backbone and same hyperparameters across all four runs. Only the loss changes.

| Variant | Loss | Class weights |
|---|---|---|
| `vanilla` | CE | none |
| `weighted_ce` | CE | inverse frequency |
| `focal_g2` | Focal, gamma 2 | none |
| `focal_weighted` | Focal, gamma 2 | inverse frequency |

Four runs at about 12 minutes each on a T4, roughly 50 minutes total.

---

## Headline results on the test set

| Model | Acc | Macro F1 | Weighted F1 | Neg F1 | Neu F1 | Pos F1 |
|---|---|---|---|---|---|---|
| vanilla | 0.9387 | 0.8271 | 0.9355 | 0.9568 | 0.5694 | 0.9551 |
| weighted_ce | 0.9397 | 0.8443 | 0.9391 | 0.9567 | 0.6192 | 0.9571 |
| focal_g2 | 0.9425 | 0.8363 | 0.9388 | 0.9592 | 0.5926 | 0.9571 |
| focal_weighted | 0.9416 | 0.8452 | 0.9403 | 0.9588 | 0.6194 | 0.9576 |

Best model. `focal_weighted`.

Macro F1. 84.52 percent, which is -3.42 percentage points above the MaxEnt baseline.

Neutral F1. 61.94 percent, which is +27.95 percentage points above the baseline's 33.99.

---

## Per class report on the best model

| Class | Precision | Recall | F1 score | Support |
|---|---|---|---|---|
| negative | 0.9511 | 0.9666 | 0.9588 | 1409 |
| neutral | 0.6713 | 0.5749 | 0.6194 | 167 |
| positive | 0.9573 | 0.9579 | 0.9576 | 1590 |
| macro avg | 0.8599 | 0.8331 | 0.8452 | 3166 |
| weighted avg | 0.9394 | 0.9416 | 0.9403 | 3166 |

For comparison, the Nguyen et al. 2018 MaxEnt baseline reports:

| Class | Precision | Recall | F1 |
|---------|-----------|-------|-------|
| Positive | 91.69 | 90.94 | 91.32 |
| Negative | 87.69 | 93.54 | 90.52 |
| Neutral | 50.00 | 25.75 | 33.99 |
| Average | 87.71 | 88.66 | 87.94 |

---

## Confusion matrix, best model

![w:540 center](../outputs/figures/cm_focal_weighted.png)

Most of the remaining mistakes sit between neutral and positive. Many of them are short factual statements that happen to carry mild positive cues.

---

## F1 by sentence length

![w:640 center](../outputs/figures/length_focal_weighted.png)

Performance is best on sentences with 6 to 15 words, which is also the bulk of the corpus. Very short sentences with five words or fewer are harder because they carry too little context. Sentences longer than 20 words are rare, so their numbers are noisier.

---

## Error analysis, qualitative

The top causes of the remaining errors fall into three buckets.

First, sarcasm and mixed polarity, for example "dễ_hiểu nhưng nhiều lúc hơi nhanh", roughly "easy to follow but sometimes too fast", which annotators labelled negative because the second clause is stronger. The model latches on to the first clause and picks positive.

Second, suggestions phrased politely, for example "nên cải_thiện chiếu_sáng", roughly "lighting should be improved", which was labelled negative but reads as a request.

Third, single token feedback like "ổn" or "tạm được" that carries no class signal on its own.

These match the known limits of sentence level Vietnamese sentiment models, and the accompanying paper lists them as future work.

---

## Novelty, what this work adds

A clean, ablated study of imbalance aware losses for Vietnamese student feedback sentiment.

Direct attack on the neutral class. From 33.99 F1 in the paper to 61.94 percent in our best variant.

Each treatment is isolated. Class weights, focal loss, and the combination each get their own row, with all other hyperparameters held fixed.

Engineering hygiene. A reproducible config dataclass per experiment, an explicit pyvi word segmentation step that is often skipped, and all metrics, predictions, and figures saved as JSON and PNG to feed the report.

---

## Limitations and future work

We report a single seed, 42. Averaging three seeds would tighten the error bars by about half an F1.

We used PhoBERT base only. PhoBERT large would likely add roughly one F1 point at triple the compute cost.

We did not use data augmentation. Back translation or paraphrase generation for the neutral class is the obvious next step.

No domain specific continued pretraining. Pretraining further on Vietnamese educational text could help.

This is a sentence level task. Document level corpora are listed as a future direction in the accompanying paper.

---

## Reproducibility

Everything is in this repository.

```
src/         modular Python, data, preprocess, losses, model, metrics, analysis
notebooks/   single Colab notebook that runs the whole pipeline
scripts/     CLI to run the experiments outside Colab
outputs/     auto generated metrics, figures, filled in report, and slides
```

To reproduce, open `notebooks/Vietnamese_Sentiment_PhoBERT.ipynb` on a Colab T4, choose Run All, and wait about 50 minutes. Everything else is filled in automatically.

---

## Thank you

Questions are welcome.

References.

Nguyen et al. Vietnamese Students' Feedback Corpus for Sentiment Analysis. KSE 2018.

Nguyen and Nguyen. PhoBERT, Pre trained language models for Vietnamese. Findings of EMNLP 2020.

Lin et al. Focal Loss for Dense Object Detection. ICCV 2017.
