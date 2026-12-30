# Classifying Other-Initiated Repair in Parent-Child Interaction

Exam project for Natural Language Processing (MSc Cognitive Science, Aarhus University) by Anne Skamris Holm, Nanna Klitgaard Damgaard and Frederikke Lykke Korreborg. Fall 2026.

We investigate whether a supervised classifier can identify other-initiated repair (OIR) initiations in transcribed conversations between parents and their typically developing (TD) or autistic (ASD) children. Each turn is classified as *repair* or *no repair*.

| Research question | Trained on | Tested on |
|---|---|---|
| RQ1: In-domain TD, sentence embeddings compared with a TF-IDF baseline | TD train | TD test |
| RQ2: Out-of-domain generalisation | TD train | All ASD data, and ASD test only |
| RQ3: In-domain ASD | ASD train | ASD test |

## Data availability

**The data is not included and cannot be published.** The repair annotations are part of an ongoing PhD project whose results are not yet published. The transcripts come from the corpus described in Fusaroli et al. (2019).

The code therefore cannot be rerun without access to the data. The `data/` folder and the trained models are left out of this repository.

Also, the trained classifyer models are too big to be uploaded on Github, however, all material, except the data, is on github so that they can be trained locally.

## Repository structure

```text
NFA/
├── data/                              # not included
│   ├── full_dataset.csv               # annotated corpus (input to preprocessing)
│   ├── {td,asd}_{train,test}.csv      # preprocessed splits
│   └── *.npz                          # embeddings and TF-IDF matrices
├── out/
│   ├── choosing_and_tuning_classifier/
│   ├── error_analysis/
│   ├── models/                        # not included
│   └── predictions/
├── src/
│   ├── data_preprocessing.R
│   ├── data_preprocessing_inspection.Rmd
│   ├── embeddings.py
│   ├── tfidf.py
│   ├── classification.py
│   ├── out_of_domain.py
│   └── error_analysis.py
├── README.md
├── requirements.txt
└── setup.sh
```

## Preprocessing (R)

`src/data_preprocessing.R` turns `data/full_dataset.csv` into the four train and test files. It does not need to be rerun if those files already exist.

1. Keeps only turns by the child (`CHI`) and the caregiver (`MOT`).
2. Keeps the labels `T-1`, `T0` and `T+1`.
3. Resolves duplicate annotations (priority: Jessica, Gaia, Lotta) and merges rows where one turn has several roles.
4. Labels a turn as repair if it is annotated `T0`.
5. Cleans the text: actions written between asterisks become `gesture`, underscores and plus signs become spaces, and other special characters except apostrophes are removed.
6. Builds a context window of three turns (previous, current, next) within each visit.
7. Splits TD and ASD separately into about 80 % training and 20 % test visits, so that no visit is split into both.

Run it from `NFA/src/`. It uses the R packages `pacman`, `dplyr` and `tidyverse`.

`src/data_preprocessing_inspection.Rmd` contains sanity checks of the preprocessing and the counts reported in the paper.

## Rerunning the analysis (Python)

We used Python 3.12.3. Run all commands from the `NFA/` folder.

1. Create the environment and activate it:

```bash
bash setup.sh
source .venv/bin/activate
```

2. Run the scripts in this order:

```bash
# Features
python src/embeddings.py --group td
python src/embeddings.py --group asd
python src/tfidf.py --group td

# Compare, tune and test classifiers
python src/classification.py --group td --features embeddings
python src/classification.py --group td --features tfidf
python src/classification.py --group asd --features embeddings

# Out-of-domain test: the TD model on all ASD data, then on the ASD test set only
python src/out_of_domain.py --train_group td --test_group asd
python src/out_of_domain.py --train_group td --test_group asd --test_only

# Error analysis for all three research questions
python src/error_analysis.py
```

The first run of `embeddings.py` downloads `sentence-transformers/all-mpnet-base-v2` from the Hugging Face Hub.

## Scripts

| Script | What it does | Arguments |
|---|---|---|
| `embeddings.py` | Encodes each context window as a 768-dimensional sentence embedding | `--group {td,asd}` (required) |
| `tfidf.py` | Fits TF-IDF on the training windows and applies it to both splits | `--group {td,asd}` (required) |
| `classification.py` | Adds speaker as a feature, compares XGBoost, logistic regression and random forest with 5-fold cross-validation, hyperparameter tunes the best one, then fits and tests the best one | `--group {td,asd}`, `--features {embeddings,tfidf}` (both required) |
| `out_of_domain.py` | Tests a saved model on another group | `--train_group` (default `td`), `--test_group` (default `asd`), `--test_only` |
| `error_analysis.py` | Summarises true and false positives for RQ1 to RQ3 | none |

With embeddings, the best classifier is tuned by random search (60 combinations). The TF-IDF baseline keeps the default settings. All tuning uses training data only and optimises F1 for the repair class.

`out_of_domain.py` expects one saved model for the training group in `out/models/`. `error_analysis.py` needs the predictions for RQ1, RQ3 and the `--test_only` run of RQ2.

## Output

All paths are relative to `out/`.

| File | Content |
|---|---|
| `choosing_and_tuning_classifier/*.txt` | Cross-validation scores, the winning classifier and its parameters |
| `report_*.txt` | Classification report and confusion matrix on the test set |
| `confusion_matrix_*.png` | Confusion matrix plot |
| `ood_report_*.txt` | Out-of-domain classification report and confusion matrix |
| `predictions/*.csv` | True label, predicted label and probability of repair per turn |
| `models/*.joblib` | Trained classifiers |
| `error_analysis/*_TP_by_init_type.csv` | Repairs found per initiation type |
| `error_analysis/*_TP_FP_by_speaker.csv` | True and false positives per speaker |
| `error_analysis/*_FP.csv` | False positives with their context, for manual inspection |

## Main results (repair class, test data)

| Model | Test data | Precision | Recall | F1 |
|---|---|---|---|---|
| TD, embeddings + XGBoost | TD test | 0.31 | 0.27 | 0.29 |
| TD, TF-IDF + random forest | TD test | 0.32 | 0.15 | 0.20 |
| TD, embeddings + XGBoost | All ASD | 0.11 | 0.25 | 0.16 |
| TD, embeddings + XGBoost | ASD test | 0.13 | 0.25 | 0.18 |
| ASD, embeddings + XGBoost | ASD test | 0.13 | 0.22 | 0.16 |
