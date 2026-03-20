import os
import sys
import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    RAW_DATA_PATH, PROCESSED_DATA_PATH, FEATURED_DATA_PATH,
    DROP_COLUMNS, MEDICATION_COLS, TARGET_COLUMN
)

AGE_MAP = {
    "[0-10)": 5, "[10-20)": 15, "[20-30)": 25, "[30-40)": 35,
    "[40-50)": 45, "[50-60)": 55, "[60-70)": 65, "[70-80)": 75,
    "[80-90)": 85, "[90-100)": 95,
}

MED_MAP = {"No": 0, "Steady": 1, "Up": 2, "Down": 3}


def load_data(path=RAW_DATA_PATH):
    df = pd.read_csv(path, na_values=["?"], low_memory=False)
    print(f"loaded data: {df.shape}")
    return df


def drop_irrelevant_columns(df):
    cols = [c for c in DROP_COLUMNS if c in df.columns]
    df = df.drop(columns=cols)
    return df


def handle_missing_values(df):
    # drop columns where more than 40% values are missing
    thresh = int(0.4 * len(df))
    df = df.dropna(thresh=thresh, axis=1)

    for col in df.columns:
        if df[col].dtype in [np.float64, np.int64]:
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    return df


def encode_age(df):
    if "age" in df.columns:
        df["age"] = df["age"].map(AGE_MAP)
    return df


def encode_medications(df):
    for col in MEDICATION_COLS:
        if col in df.columns:
            df[col] = df[col].map(MED_MAP).fillna(0).astype(int)
    return df


def encode_target(df):
    df[TARGET_COLUMN] = df[TARGET_COLUMN].map({"<30": 1, ">30": 0, "NO": 0})
    df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)
    print("target distribution:\n", df[TARGET_COLUMN].value_counts())
    return df


def encode_categoricals(df):
    le = LabelEncoder()
    for col in df.select_dtypes(include=["object", "str"]).columns:
        if col == TARGET_COLUMN:
            continue
        df[col] = le.fit_transform(df[col].astype(str))
    return df


def engineer_features(df):
    for col in ["number_outpatient", "number_emergency", "number_inpatient"]:
        if col not in df.columns:
            df[col] = 0

    df["total_visits"] = df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]

    if "num_medications" in df.columns and "time_in_hospital" in df.columns:
        df["meds_per_day"] = df["num_medications"] / (df["time_in_hospital"] + 1)

    if "num_lab_procedures" in df.columns:
        df["high_lab_flag"] = (df["num_lab_procedures"] > 50).astype(int)

    return df


def save_processed(df, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"saved to {path}")


def main():
    df = load_data()
    df = drop_irrelevant_columns(df)
    df = handle_missing_values(df)
    df = encode_age(df)
    df = encode_medications(df)
    df = encode_target(df)
    df = encode_categoricals(df)
    df = engineer_features(df)
    save_processed(df, PROCESSED_DATA_PATH)
    save_processed(df, FEATURED_DATA_PATH)
    return df


if __name__ == "__main__":
    main()