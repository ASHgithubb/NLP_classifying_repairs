# -------------------- IMPORT LIBRARIES --------------------
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import joblib

from scipy import sparse
from scipy.stats import loguniform, uniform
from sklearn.model_selection import (StratifiedKFold, cross_validate, RandomizedSearchCV)
from sklearn.preprocessing import OneHotEncoder

from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (classification_report, confusion_matrix, ConfusionMatrixDisplay)
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent #NFA/

DATA_DIR = PROJECT_ROOT / "data" #NFA/data

OUT_DIR = PROJECT_ROOT / "out" #NFA/out
OUT_DIR.mkdir(parents=True, exist_ok=True) #create folder if missing

CLAS_DIR = OUT_DIR / "choosing_and_tuning_classifier" #NFA/out/choosing_and_tuning_classifier
CLAS_DIR.mkdir(parents=True, exist_ok=True)

PRED_DIR = OUT_DIR / "predictions" #NFA/out/predictions
PRED_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DIR = OUT_DIR / "models" #NFA/out/models
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SEED = 1983
SCORING = "f1" #metric used to pick the winner and to tune
CLASSIFIERS = ["xgboost", "logreg", "rf"] #TODO: add svc in again if we want it

# Hyperparameter tuning (random search)
N_ITER = 60 #random combinations per search
PARAM_SPACES = {
    "xgboost": {
        "n_estimators": [100, 200, 400, 800], 
        "learning_rate": loguniform(0.01, 0.3),
        "max_depth": [2, 3, 4, 5, 6, 7, 8], 
        "subsample": uniform(0.8, 0.2), #0.8 to 1.0
        "colsample_bytree": uniform(0.5, 0.5), #0.5 to 1.0
    },
    "rf": {
        "n_estimators": [100, 200, 400, 800],
        "max_depth": [None, 5, 10, 20, 30],
        "min_samples_leaf": [1, 2, 4, 8],
        "max_features": ["sqrt", 0.3, 0.5, 0.8],
    },
    "logreg": {
        "C": loguniform(0.001, 100),
    },
}

# -------------------- MAIN FUNCTION --------------------
def main():
    """
    This script loads the input features (contextual embeddings or TF-IDF) and adds speaker,
    trains different default classifiers (with parameter for class imbalance) and picks the best performing one,
    the classifier with embeddings is hyperparameter tuned while the classifier with TF-IDF is just kept as default,
    then the classifier is tested on the held-out test set,
    and finally the trained classifier, predictions, classification report, confusion matrix + plot are saved.
    """
    # Command line argument - which group (td or asd) and which features (tfidf or embeddings)
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["td", "asd"], required=True)
    parser.add_argument("--features", choices=["embeddings", "tfidf"], required=True)
    args = parser.parse_args()

    # Load csv data
    train = load_csv(args.group, "train")
    test = load_csv(args.group, "test")

    # Load input features (X)
    if args.features == "embeddings":
        X_train = load_embeddings(args.group, "train", train)
        X_test = load_embeddings(args.group, "test", test)
    elif args.features == "tfidf":
        X_train = load_tfidf(args.group, "train", train)
        X_test = load_tfidf(args.group, "test", test)
    else:
        raise ValueError(f"Unknown features argument {args.features}")

    # Add speaker as a predictor
    X_train, X_test, speaker_encoder = add_speaker(X_train, X_test, train, test)

    # Get target class labels (y)
    y_train = train["repair_or_not"].to_numpy(dtype=int)
    y_test = test["repair_or_not"].to_numpy(dtype=int)

    # Compare defaults (training data only)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    best_name, results = compare_classifiers(X_train, y_train, cv)

    if args.features == "tfidf":
        # No tuning for TF-IDF: just fit the best default model on all training data
        clf = build_classifier(best_name, y_train)
        clf.fit(X_train, y_train)
        best_params = "defaults (no tuning)"
        cv_score = results[best_name][SCORING]  # CV score from the comparison step
        score_label = f"Default CV {SCORING}"
    else:
        # Tune the winner (training data only)
        clf, best_params, cv_score = tune_classifier(best_name, X_train, y_train, cv)
        score_label = f"Tuned CV {SCORING}"
        
    # Evaluate once on the test set
    tag = f"{args.group}_{args.features}_{best_name}"
    test_and_evaluate(clf, X_test, y_test, test["row_id"], tag)

    # Save the comparison and the chosen parameters
    summary = [f"{n}: {r}" for n, r in results.items()]
    summary += [f"\nWinner: {best_name}", f"Params: {best_params}",
                f"{score_label}: {cv_score:.3f}"]
    (CLAS_DIR / f"{tag}.txt").write_text("\n".join(summary))


# -------------------- SUBFUNCTIONS --------------------
def load_csv(group, split):
    """
    Load a csv file which includes the columns: 
    row_id, repair_or_not, child_id and speaker.

    Takes the path to the data folder, which group (td or asd), 
    and which split (train or test) as input.
    """ 
    csv = pd.read_csv(DATA_DIR / f"{group}_{split}.csv")
    # Sanity checks:
    assert csv["row_id"].is_unique, f"Duplicate row_id in {split} data"
    assert csv["repair_or_not"].isin([0, 1]).all(), f"repair_or_not must be 0 or 1 ({split} data)"
    assert csv["child_id"].notna().all(), f"Missing child_id in {split} data"
    csv["speaker"] = csv["speaker"].astype(str)
    return csv


def load_embeddings(group, split, csv):
    """
    Load contextual embeddings from an .npz file.
    """
    data = np.load(DATA_DIR / f"{group}_{split}_embeddings.npz")
    X = data["embeddings"] #shape (n_turns, n_features)

    # Make sure row_ids match between this file and the original csv file
    index = pd.Index(data["row_id"])
    assert index.is_unique and len(index) == X.shape[0], "row_id in the feature file is duplicated or incomplete"
    positions = index.get_indexer(csv["row_id"])
    assert len(index) == len(csv["row_id"]) and (positions >= 0).all(), "Feature file and csv have different row_ids"

    print(f"Loading contextual embeddings for {split} done!")
    return X[positions] #same row order as the csv


def load_tfidf(group, split, csv):
    """
    Load TF-IDF matrix from an .npz file.

    Takes the path to the data folder, which group (td or asd), 
    which split (train or test), and the csv as input.
    """
    data = np.load(DATA_DIR / f"{group}_{split}_tfidf.npz")
    X = sparse.csr_matrix((
        data["data"], 
        data["indices"], 
        data["indptr"]), 
        shape=data["shape"])

    # Make sure row_ids match between this file and the original csv file
    index = pd.Index(data["row_id"])
    assert index.is_unique and len(index) == X.shape[0], "row_id in the feature file is duplicated or incomplete"
    positions = index.get_indexer(csv["row_id"])
    assert len(index) == len(csv["row_id"]) and (positions >= 0).all(), "Feature file and csv have different row_ids"

    print(f"Loading TF-IDF for {split} done!")
    return X[positions] #same row order as the csv


def add_speaker(X_train, X_test, train, test):
    """
    Add one 0/1 column per speaker to the right of the features.
    The speaker categories are learned from the training data only.
    """
    encoder = OneHotEncoder(handle_unknown="ignore")
    S_train = encoder.fit_transform(train[["speaker"]])
    S_test = encoder.transform(test[["speaker"]])

    if sparse.issparse(X_train): #TF-IDF
        X_train = sparse.hstack([X_train, S_train], format="csr")
        X_test = sparse.hstack([X_test, S_test], format="csr")
    else: #embeddings
        X_train = np.hstack([X_train, S_train.toarray()])
        X_test = np.hstack([X_test, S_test.toarray()])

    print("Adding speaker to X done!")
    return X_train, X_test, encoder


def build_classifier(name, y_train):
    """
    Create an untrained classifier (with parameter for class imbalance).
   
    """
    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    if name == "xgboost":
        model = XGBClassifier(scale_pos_weight=pos_weight, random_state=SEED)
    elif name == "logreg":
        model = LogisticRegression(class_weight="balanced", max_iter=1000)
    elif name == "rf":
        model = RandomForestClassifier(class_weight="balanced", random_state=SEED)
    else:
        raise ValueError(f"Unknown classifier: {name}")

    return model


def compare_classifiers(X_train, y_train, cv):
    """
    Cross-validate each default classifier on the training data only.
    """
    print("Starting model comparison")
    results = {}
    # Loop through the different classifiers and store their cross-validated scores on the train data
    for name in CLASSIFIERS:
        scores = cross_validate(build_classifier(name, y_train), X_train, y_train,
                                cv=cv, scoring=[SCORING], n_jobs=-1)
        results[name] = {
            "f1": round(float(scores[f"test_{SCORING}"].mean()), 3),
            "std": round(float(scores[f"test_{SCORING}"].std()), 3),
        }
        print(f"{name}: {results[name]}")

    # Save the name of the best default classifier
    best_name = max(results, key=lambda n: results[n][SCORING])
    print(f"Best default classifier: {best_name}")
    return best_name, results


def tune_classifier(name, X_train, y_train, cv):
    """
    Random search over hyperparameters, using the training data only.
    """    
    print("Starting hyperparameter tuning")

    search = RandomizedSearchCV(
        build_classifier(name, y_train), PARAM_SPACES[name],
        n_iter=N_ITER, #number of random combinations to try
        scoring=SCORING, cv=cv, random_state=SEED, n_jobs=-1, verbose=2,
    )
    search.fit(X_train, y_train) #refits the best one on all of X_train

    print("Finished hyperparameter tuning")
    print(f"Best CV {SCORING}: {search.best_score_:.3f}")
    print(f"Best parameters: {search.best_params_}")
    best_model = search.best_estimator_
    return best_model, search.best_params_, search.best_score_


def test_and_evaluate(clf, X_test, y_test, row_id_test, tag):
    """
    Predict a label (0 or 1) for each test row, 
    then save the report, confusion matrix + plot, predictions and model.
    """
    y_pred = clf.predict(X_test)
    labels=["no repair", "repair"]
    clf_report = classification_report(y_test, y_pred, target_names=labels)
    cm = confusion_matrix(y_test, y_pred)

    # Save classification report and confusion matrix
    (OUT_DIR / f"report_{tag}.txt").write_text(f"{clf_report}\n{cm}\n")

    # Save confusion matrix plot
    disp = ConfusionMatrixDisplay(cm, display_labels=labels)
    disp.plot()
    disp.figure_.savefig(OUT_DIR / f"confusion_matrix_{tag}.png", dpi=300)
    plt.close(disp.figure_) #free the memory

    # Save predictions (one line per test row)
    pd.DataFrame({
        "row_id": row_id_test, #row in the original data
        "y_true": y_test, #true label
        "y_pred": y_pred, #predicted label
        "prob_repair": clf.predict_proba(X_test)[:, 1], #probability of repair
    }).to_csv(PRED_DIR / f"predictions_{tag}.csv", index=False, float_format="%.4f")

    # Save the trained model
    joblib.dump(clf, MODEL_DIR / f"model_{tag}.joblib")

    print("Finished saving files!")


# -------------------- RUN MAIN --------------------
if __name__=="__main__":
    main()