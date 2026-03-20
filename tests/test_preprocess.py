import sys
import os
import pandas as pd
import numpy as np
import pytest

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocess import handle_missing_values, encode_age, encode_target, engineer_features


def sample_df():
    return pd.DataFrame({
        "age":               ["[30-40)", "[50-60)", "[70-80)", np.nan],
        "time_in_hospital":  [3, 7, 2, 5],
        "num_medications":   [10, 20, 5, 15],
        "num_lab_procedures":[30, 60, 45, 80],
        "number_outpatient": [0, 1, 0, 2],
        "number_emergency":  [0, 0, 1, 0],
        "number_inpatient":  [1, 2, 0, 3],
        "readmitted":        ["<30", ">30", "NO", "<30"],
    })


def test_no_nulls_after_imputation():
    df = sample_df().dropna()
    result = handle_missing_values(df.copy())
    assert result.isnull().sum().sum() == 0


def test_age_is_numeric_after_encoding():
    df = sample_df()
    df["age"] = df["age"].fillna("[30-40)")
    result = encode_age(df.copy())
    assert pd.api.types.is_numeric_dtype(result["age"])
    assert result["age"].iloc[0] == 35


def test_target_is_binary():
    df = sample_df()
    result = encode_target(df.copy())
    assert set(result["readmitted"].unique()).issubset({0, 1})


def test_target_encoding_values():
    df = sample_df()
    result = encode_target(df.copy())
    assert result["readmitted"].iloc[0] == 1   # <30
    assert result["readmitted"].iloc[1] == 0   # >30
    assert result["readmitted"].iloc[2] == 0   # NO


def test_engineer_features_creates_expected_cols():
    df = sample_df()
    result = engineer_features(df.copy())
    assert "total_visits" in result.columns
    assert "meds_per_day" in result.columns
    assert "high_lab_flag" in result.columns


def test_high_lab_flag_is_binary():
    df = sample_df()
    result = engineer_features(df.copy())
    assert set(result["high_lab_flag"].unique()).issubset({0, 1})


if __name__ == "__main__":
    pytest.main([__file__, "-v"])