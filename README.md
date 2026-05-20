# Vietnamese Student Feedback Sentiment Classification with PhoBERT

Programming Assignment 2. We classify Vietnamese student feedback sentences into three sentiment classes, negative, neutral, and positive, on a corpus of around 16,000 human annotated sentences. The model is PhoBERT base v2 finetuned with four loss configurations. We pay particular attention to the neutral class because it makes up only about 4 percent of the data, and the published baseline reached just 33.99 F1 on it.

## Authors

Lê Đức Anh, Trần Khánh Bình, Trần Trung Nhân, Nguyễn Đức Phúc.

## How to run on Google Colab

Compress this folder into `vietnamese-sentiment.zip` and upload it to Colab, or place the folder in your Google Drive. Open `notebooks/Vietnamese_Sentiment_PhoBERT.ipynb`. Switch the runtime to a T4 GPU under Runtime, Change runtime type, T4 GPU. In Section 1 of the notebook, uncomment whichever loading path you prefer, the zip upload route or the Drive mount route. Run all cells. The full pipeline finishes in roughly 30 to 50 minutes.

All outputs land in `outputs/`. You will find one JSON per experiment under `outputs/metrics/`, the ablation summary in `outputs/metrics/summary.md`, the confusion matrices in `outputs/figures/`, the finished report in `outputs/report_filled.md`, and the finished slide deck in `slides/slides_filled.md`.

## Running locally with a GPU

If you have a CUDA GPU available, you can skip Colab and call the orchestration script directly.

```
pip install -r requirements.txt
python -m scripts.run_all --data-root data/vsfc
```

The `--smoke` flag runs a one epoch sanity check on 200 training samples and 100 evaluation samples. It works on CPU only.

## CPU smoke tests

```
python scripts/smoke_cpu.py
```

These checks cover data loading, preprocessing, focal loss arithmetic, metric computation, and the analysis utilities. They finish in roughly ten seconds on a laptop CPU.

## Layout

```
README.md
README_vi.md
requirements.txt
data/vsfc/{train,dev,test}/
src/
    __init__.py
    data.py
    preprocess.py
    losses.py
    model.py
    metrics.py
    analysis.py
    train.py
notebooks/
    Vietnamese_Sentiment_PhoBERT.ipynb
scripts/
    run_all.py
    smoke_cpu.py
reports/
    report.md
    report_vi.md
slides/
    slides.md
    slides_vi.md
docs/superpowers/
    specs/2026-05-20-vietnamese-sentiment-design.md
    plans/2026-05-20-vietnamese-sentiment-plan.md
outputs/
```

## Rendering the slides

The slide deck uses Marp markdown. After the notebook fills in the template, you can convert it with Marp.

```
npx -y @marp-team/marp-cli slides/slides_filled.md --pdf
npx -y @marp-team/marp-cli slides/slides_filled.md --pptx
```

If you prefer not to install Marp, the slides paste cleanly into PowerPoint or Google Slides.

## Expected results

PhoBERT base v2 finetuned on this corpus typically reaches about 93 to 94 macro F1. The published Maximum Entropy baseline sits at 87.94. With class weighted focal loss, the neutral class F1 should rise well above the baseline's 33.99. The final cells of the notebook substitute the actual numbers into the report and slides automatically.

## Acknowledgements

The corpus is the Vietnamese Students' Feedback Corpus for Sentiment Analysis by Nguyen et al., KSE 2018. It comes bundled with the assignment as supplied material. PhoBERT comes from Nguyen and Nguyen, Findings of EMNLP 2020. The focal loss formulation is from Lin et al., ICCV 2017. Vietnamese word segmentation is done with pyvi by Le et al., LATA 2008.
