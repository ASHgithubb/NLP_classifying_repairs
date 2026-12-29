# -------------------- IMPORT LIBRARIES --------------------
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

PROJECT_ROOT = Path(__file__).resolve().parent.parent #NFA/
DATA_DIR = PROJECT_ROOT / "data" #NFA/data

# -------------------- MAIN FUNCTION --------------------
def main():
    """
    Take the text of the train and test sets 
    and create TF-IDF matrices.
    """
    # Command line argument
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["td", "asd"], required=True)
    group = parser.parse_args().group

    # Load data
    train, test = load_data(DATA_DIR, group)

    # Create TF-IDF
    X_train, X_test = tfidf(train["context"], test["context"])

    # Save TF-IDF matrices, so we can use them to train a classifier
    save_tfidf(DATA_DIR, group, X_train, X_test, train["row_id"], test["row_id"])


# -------------------- SUBFUNCTIONS --------------------
def load_data(DATA_DIR, group):
    """
    Load the train and test csv files. 
    Empty contexts become empty strings (not the word "nan").
    """
    train = pd.read_csv(DATA_DIR / f"{group}_train.csv")
    test = pd.read_csv(DATA_DIR / f"{group}_test.csv")

    print(f"Loading data done! {len(train)} train and {len(test)} test turns")
    return train, test


def tfidf(text_train, text_test):
    """
    Fit a TF-IDF vectorizer on the training text, then apply it to both sets.
    """
    vectorizer = TfidfVectorizer()
    X_train = vectorizer.fit_transform(text_train)
    X_test = vectorizer.transform(text_test)

    print(f"Creating TF-IDF matrices done! {X_train.shape[1]} features")
    return X_train, X_test


def save_tfidf(DATA_DIR, group, X_train, X_test, row_id_train, row_id_test):
    """
    Save one file per split (sparse matrix + row_id of each matrix row).
    """
    for split, X, row_id in [("train", X_train, row_id_train), ("test", X_test, row_id_test)]:
        # A sparse matrix is stored as its three arrays + shape, so row_id fits in the same file
        np.savez_compressed(DATA_DIR / f"{group}_{split}_tfidf.npz",
                            data=X.data, indices=X.indices, indptr=X.indptr, shape=X.shape,
                            row_id=np.array(row_id.tolist()))

    print("Finished saving files!")


# -------------------- RUN MAIN --------------------
if __name__=="__main__":
    main()