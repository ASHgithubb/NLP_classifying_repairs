# -------------------- IMPORT LIBRARIES --------------------
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent #NFA/
DATA_DIR = PROJECT_ROOT / "data" #NFA/data

SEED = 1983

# Specify model
MODEL_NAME = "sentence-transformers/all-mpnet-base-v2" 

BATCH_SIZE = 64 # the optimal one for the smallest GPU

# -------------------- MAIN FUNCTION --------------------
def main():
    """
    Take the text of the train and test sets and create sentence embeddings.
    """
    # Command line argument
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", choices=["td", "asd"], required=True)
    group = parser.parse_args().group

    # Load data
    train, test = load_data(DATA_DIR, group)

    # Create embeddings
    X_train, X_test = create_embeddings(train["context"], test["context"])

    # Save embeddings, so we can use them to train a classifier 
    save_embeddings(DATA_DIR, group, MODEL_NAME, X_train, X_test, train["row_id"], test["row_id"])


# -------------------- SUBFUNCTIONS --------------------
def load_data(DATA_DIR, group):
    """
    Load the train and test csv files. 
    """

    train = pd.read_csv(DATA_DIR / f"{group}_train.csv", usecols=["row_id", "context"]) #load only the columns we need
    test = pd.read_csv(DATA_DIR / f"{group}_test.csv", usecols=["row_id", "context"]) # load only the columns we need

    print(f"Loading data done! {len(train)} train and {len(test)} test turns")
    return train, test


def create_embeddings(context_train, context_test):
    """
    Create sentence embeddings for both test and train data
    """
    model = SentenceTransformer(MODEL_NAME) #load the model 
    X_train = model.encode(context_train.tolist(), batch_size=BATCH_SIZE, show_progress_bar=True) # make embeddings for train
    X_test = model.encode(context_test.tolist(), batch_size=BATCH_SIZE, show_progress_bar=True)  # make embeddings for test

    print(f"Creating embeddings done! {X_train.shape[1]} dimensions") 
    return X_train, X_test 
    

def save_embeddings(DATA_DIR, group, model_name, X_train, X_test, row_id_train, row_id_test):
    """
    Save one file per split (embedding matrix + row_id of each matrix row).
    """
    model_short = model_name.split("/")[-1] # the name of the model without "sentence-transformers"
    for split, X, row_id in [("train", X_train, row_id_train), ("test", X_test, row_id_test)]:
        output_file = DATA_DIR / f"{group}_{split}_embeddings.npz"
        np.savez_compressed(output_file,
                            embeddings=X,
                            row_id=np.array(row_id.tolist()))
        print(f"Saved {split}:", output_file) 
        print(f"Shape {split}:", X.shape) 
        print(f"First vector norm {split}:", np.linalg.norm(X[0])) 
    print("Finished saving files!")


# -------------------- RUN MAIN --------------------
if __name__=="__main__":
    main()
