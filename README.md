# CED-III-IT2-Rapture

Sentiment analysis of Reddit comments (GoEmotions) with supervised learning.
Integrative Task 2 — *Computación y Estructuras Discretas III*, 2026-2, Universidad del Valle.

We classify comments as **positive** or **negative** and compare a `DummyClassifier` baseline, a **Dense NN**, a **vanilla RNN** and an **LSTM**, plus a Transformer extension (**DistilBERT**). The results are connected to Turing-machine concepts (memory, sequence processing, computability). The full discussion is in [`docs/report.pdf`](docs/report.pdf).

## Team

| Member | GitHub |
|---|---|
| Maria Juliana Marin Shek | [@Majumashe](https://github.com/Majumashe) |
| Juan Pablo <!-- TODO: surname --> | [@JuanPabloGam](https://github.com/JuanPabloGam) |
| Emmanuel <!-- TODO: surname --> | [@emmanue1909](https://github.com/emmanue1909) |

## Repository structure

```
CED-III-IT2-Rapture/
├── README.md
├── requirements.txt
├── environment.yml            # optional, for conda users
├── data/
│   ├── raw/                   # GoEmotions train/dev/test .tsv (filtered version)
│   ├── processed/             # cleaned/tokenized data and the balanced 500/500 dataset
│   └── README.md              # dataset source, schema and preprocessing
├── notebooks/
│   ├── 01_eda.ipynb                    # EDA + preprocessing
│   ├── 02_baseline_model.ipynb         # sentiment mapping, balanced dataset, DummyClassifier
│   ├── 03_dense_rnn_lstm.ipynb         # Dense NN, vanilla RNN, LSTM
│   └── 04_transformer_extension.ipynb  # DistilBERT  
├── src/
│   ├── preprocessing.py       # cleaning, emoji handling, tokenization, stopwords
│   ├── models.py              # Dense, RNN, LSTM architectures
│   ├── train.py               # training routine (early stopping, LR schedule)
│   ├── evaluate.py            # metrics (accuracy, precision, recall, F1, kappa)
│   └── visualize.py           # learning curves, confusion matrices
├── outputs/
│   ├── figures/               # plots used in the report
│   ├── metrics/               # CSV metrics
│   └── saved_models/          # trained weights (.keras)
├── docs/
│   ├── report.pdf             # final report (English, 4 pages max)
│   ├── presentation.pdf       # 10-minute technical presentation
│   └── references.bib
├── prompts/                   # generative-AI usage log (prompt_logs.txt, AIGen_Interactions.md)
└── logs/                      # training_logs.txt, experiment_notes.md
```

## How to run

Python 3.12 is recommended.

```bash
# 1) clone and enter the repository (it is private; you need access)
git clone https://github.com/Majumashe/CED-III-IT2-Rapture.git
cd CED-III-IT2-Rapture

# 2) create the environment (choose one)
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
#   or
conda env create -f environment.yml && conda activate ced3-it2

# 3) launch Jupyter and run the notebooks in order
jupyter lab
```

Run the notebooks **in numeric order**: `01` writes `data/processed/{train,dev,test}_processed.csv`, `02` writes `data/processed/balanced_{train,test}.csv`, and `03`/`04` read those files. Notebooks import helper code with `sys.path.append('../src')`, so launch them from inside `notebooks/`.

## Reproducibility

- Random seed **42** everywhere (balanced sampling, train/test split, validation split, TensorFlow).
- Test set: 200 comments (100 positive / 100 negative), never used for tuning.
- Hyperparameters were selected with 3-fold `GridSearchCV` (F1) on the LSTM and reused for Dense and RNN.
- Neural results can vary slightly between machines and TensorFlow versions; the training set is small (680 comments after validation split), so re-running with several seeds is recommended.

## Main results

See Table 1 in the report. Source files: `outputs/metrics/neural_models_comparison.csv` and `outputs/metrics/lstm_stopwords_ablation.csv`.

## Additional notes

- Dataset: GoEmotions (Demszky et al., ACL 2020), filtered version from [Kaggle](https://www.kaggle.com/datasets/debarshichanda/goemotions). Details in [`data/README.md`](data/README.md).
- Generative-AI usage (level 3, collaboration) is documented in [`prompts/`](prompts/).
- Comments and markdown in the notebooks are written in Spanish; the report and the presentation are in English.
