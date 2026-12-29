# -------------------- IMPORT LIBRARIES --------------------
import argparse
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent #NFA/
DATA_DIR = PROJECT_ROOT / "data" #NFA/data
OUT_DIR = PROJECT_ROOT / "out" #NFA/out
PRED_DIR = OUT_DIR / "predictions" #NFA/out/predictions
ERROR_DIR = OUT_DIR / "error_analysis" #NFA/out/error_analysis
ERROR_DIR.mkdir(parents=True, exist_ok=True)

# -------------------- MAIN FUNCTION --------------------
def main():
    """
    Use the predictions from the models to inspect TP and FP. 
    Files saved for each of the three research questions:
        - a csv file with all the False Positives (FP), with the columns row_id, speaker, utterance, context, init_type, y_true, y_pred, outcome
        - a table as a csv, with the amount of TP and total amount of repair by initiation type
        - a table as a csv, with the amount of TP and FP per speaker
    """
    # Make dataframes with the columns: row_id, speaker, utterance, context, init_type, y_true, y_pred, outcome
    RQ1_full_df = load_outcomes(pred_file="predictions_td_embeddings_xgboost.csv", test_group="td")
    RQ2_full_df = load_outcomes(pred_file="ood_predictions_td_model_xgboost_tested_on_asd_only_test_set.csv", test_group="asd")
    RQ3_full_df = load_outcomes(pred_file="predictions_asd_embeddings_xgboost.csv", test_group="asd")
    print("Loaded dataframes with outcome column added")

    # Save csv files with FP for manual inspection
    RQ1_FP = RQ1_full_df[RQ1_full_df["outcome"] == "FP"]
    RQ1_FP.to_csv(ERROR_DIR / "RQ1_FP.csv", index=False)
    print(f"Saved RQ1_FP.csv to {ERROR_DIR}")

    RQ2_FP = RQ2_full_df[RQ2_full_df["outcome"] == "FP"]
    RQ2_FP.to_csv(ERROR_DIR / "RQ2_FP.csv", index=False)
    print(f"Saved RQ2_FP.csv to {ERROR_DIR}")

    RQ3_FP = RQ3_full_df[RQ3_full_df["outcome"] == "FP"]
    RQ3_FP.to_csv(ERROR_DIR / "RQ3_FP.csv", index=False)
    print(f"Saved RQ3_FP.csv to {ERROR_DIR}")

    # Count by initiation type and save the tables
    RQ1_type_table = count_by_init_type(RQ1_full_df)
    RQ1_type_table.to_csv(ERROR_DIR / "RQ1_TP_by_init_type.csv", index=False)
    print(f"Saved RQ1_TP_by_init_type.csv to {ERROR_DIR}")

    RQ2_type_table = count_by_init_type(RQ2_full_df)
    RQ2_type_table.to_csv(ERROR_DIR / "RQ2_TP_by_init_type.csv", index=False)
    print(f"Saved RQ2_TP_by_init_type.csv to {ERROR_DIR}")

    RQ3_type_table = count_by_init_type(RQ3_full_df)
    RQ3_type_table.to_csv(ERROR_DIR / "RQ3_TP_by_init_type.csv", index=False)
    print(f"Saved RQ3_TP_by_init_type.csv to {ERROR_DIR}")

    # Count by speaker and save the table
    RQ1_speaker_table = count_by_speaker(RQ1_full_df)
    RQ1_speaker_table.to_csv(ERROR_DIR / "RQ1_TP_FP_by_speaker.csv", index=False)
    print(f"Saved RQ1_TP_FP_by_speaker.csv to {ERROR_DIR}")

    RQ2_speaker_table = count_by_speaker(RQ2_full_df)
    RQ2_speaker_table.to_csv(ERROR_DIR / "RQ2_TP_FP_by_speaker.csv", index=False)
    print(f"Saved RQ2_TP_FP_by_speaker.csv to {ERROR_DIR}")

    RQ3_speaker_table = count_by_speaker(RQ3_full_df)
    RQ3_speaker_table.to_csv(ERROR_DIR / "RQ3_TP_FP_by_speaker.csv", index=False)
    print(f"Saved RQ3_TP_FP_by_speaker.csv to {ERROR_DIR}")


# -------------------- SUBFUNCTIONS --------------------
def load_outcomes(pred_file, test_group):
    """
    Load predictions and test to make "outcomes" column in a dataframe.
    """
    # Load prediction file
    pred = pd.read_csv(PRED_DIR / f"{pred_file}")
    # Load test file
    test = pd.read_csv(DATA_DIR / f"{test_group}_test.csv")

    # Merge on row_id, so each test row gets its prediction
    test = test.rename(columns={"repair_or_not": "y_true"})
    df = test[["row_id", "speaker", "utterance", "context", "init_type", "y_true"]].merge(
        pred[["row_id", "y_pred"]],
        on="row_id",
        how="inner",
        validate="one_to_one",  #error if a row_id occurs twice in either file
    )
    # Check that no rows were lost during inner merge
    if not len(df) == len(test) == len(pred):
        raise ValueError(f"{pred_file} and {test_group}_test.csv have different rows")

    # Create outcome column: (y_true, y_pred) -> TP, FP, FN, TN
    outcomes = {(1, 1): "TP", (0, 1): "FP", (1, 0): "FN", (0, 0): "TN"}
    df["outcome"] = [outcomes[pair] for pair in zip(df["y_true"], df["y_pred"])]

    return df


def count_by_init_type(df):
    """
    For each initiation type show
    the amount of correct repairs found by the model (Amount found),
    the percentage correct repairs found out of total amount repairs in the test data (% found),
    and the total amount of repairs in the test data (Total amount).
    """
    # Keep only the true repairs (TP + FN)
    repairs = df[df["y_true"] == 1]

    # Amount found (TP) and total amount (TP + FN) per initiation type
    table = (
        repairs["outcome"].eq("TP")
        .groupby(repairs["init_type"], dropna=False)
        .agg(["sum", "size"])
        .reset_index()
    )
    table.columns = ["init_type", "Amount found", "Total amount"]

    # Add the total row at the bottom
    total = pd.DataFrame([{
        "init_type": "Total",
        "Amount found": table["Amount found"].sum(),
        "Total amount": table["Total amount"].sum(),
    }])
    table = pd.concat([table, total], ignore_index=True)

    # Percent found = TP / (TP + FN)
    percent = table["Amount found"] / table["Total amount"] * 100
    table["% found"] = percent.map("{:.1f} %".format)

    return table[["init_type", "Amount found", "% found", "Total amount"]]


def count_by_speaker(df):
    """
    Count TP and FP per speaker, plus a total row.
    """
    # Count every speaker/outcome combination
    table = pd.crosstab(df["speaker"], df["outcome"])
    # Keep TP and FP (filled with 0 if a model has none)
    table = table.reindex(columns=["TP", "FP"], fill_value=0)
    # Add the total row at the bottom
    table.loc["Total"] = table.sum()
    table.columns.name = None #remove the outcome column heading to make the table prettier

    return table.reset_index()


# -------------------- RUN MAIN --------------------
if __name__=="__main__":
    main()