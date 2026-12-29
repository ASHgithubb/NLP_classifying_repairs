# -------------------- IMPORT LIBRARIES --------------------
import argparse
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder
from scipy import sparse
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent #NFA/
DATA_DIR = PROJECT_ROOT / "data" #NFA/data
OUT_DIR = PROJECT_ROOT / "out" #NFA/out
PRED_DIR = OUT_DIR / "predictions" #NFA/out/predictions
MODEL_DIR = OUT_DIR / "models" #NFA/out/models

# -------------------- MAIN FUNCTION --------------------
def main():
    """
    Out-of-domain testing.
    Test the saved embedding model of one group on the data of the other group. 
    Can choose to use either all the data of the other group (train + test) or just the test data.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_group", choices=["td", "asd"], default="td")
    parser.add_argument("--test_group", choices=["td", "asd"], default="asd")
    parser.add_argument("--test_only", action="store_true", help="only evaluate on the test split of the test group")
    args = parser.parse_args()

    # Find the saved model
    models = sorted(MODEL_DIR.glob(f"model_{args.train_group}_embeddings_*.joblib"))
    clf = joblib.load(models[0])
    model_name = models[0].stem.split("_")[-1]
    print("Model loaded in!")

    # Training data of the model's own group
    train = load_csv(args.train_group, "train")
    X_train = load_embeddings(args.train_group, "train", train)

    # All data of the other group: combine its train and test splits into one test set
    other_train = load_csv(args.test_group, "train")
    other_test = load_csv(args.test_group, "test")
    train_embeddings = load_embeddings(args.test_group, "train", other_train)
    test_embeddings = load_embeddings(args.test_group, "test", other_test)
    print("Test data loaded in!")

    if args.test_only:          #ood on only the test data of the test group
        test = other_test
        X_test = test_embeddings
        print("Performing OOD on only test data")
    else:                       #ood on all the data of the test group
        test = pd.concat([other_train, other_test], ignore_index=True)
        X_test = np.vstack([train_embeddings, test_embeddings]) #same row order as the combined csv
        print("Performing OOD on all data")

    assert test["row_id"].is_unique, "row_id is not unique across the train and test split"
    assert X_test.shape[0] == len(test)

    _, X_test, _ = add_speaker(X_train, X_test, train, test)
    assert X_test.shape[1] == clf.n_features_in_, "Features do not match the saved model"

    # Predict
    y_test = test["repair_or_not"].to_numpy(dtype=int)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    # Print and save results
    report = classification_report(y_test, y_pred, labels=[0, 1], target_names=["no repair", "repair"])
    report += f"\n{confusion_matrix(y_test, y_pred, labels=[0, 1])}\n"
    print(report)

    tag = f"{args.train_group}_model_{model_name}_tested_on_{args.test_group}"
    if args.test_only: #add text to the tag if only running on test data
        tag += "_only_test_set"
    
    (OUT_DIR / f"ood_report_{tag}.txt").write_text(report)
    pd.DataFrame({"row_id": test["row_id"], "y_true": y_test, "y_pred": y_pred, "prob_repair": y_prob}
                 ).to_csv(PRED_DIR / f"ood_predictions_{tag}.csv", index=False, float_format="%.4f")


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


# -------------------- RUN MAIN --------------------
if __name__=="__main__":
    main()