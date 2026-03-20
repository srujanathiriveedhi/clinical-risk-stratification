import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    PROCESSED_DATA_PATH, FIGURES_PATH,
    NUMERIC_COLS, CATEGORICAL_TEST_COLS, TARGET_COLUMN
)


def load_data():
    return pd.read_csv(PROCESSED_DATA_PATH)


def chi_square_test(df, feature):
    if feature not in df.columns:
        print(f"column {feature} not found, skipping")
        return None

    table = pd.crosstab(df[feature], df[TARGET_COLUMN])
    chi2, p, dof, _ = stats.chi2_contingency(table)

    return {
        "feature": feature,
        "chi2": round(chi2, 4),
        "p_value": round(p, 6),
        "dof": dof,
        "significant": p < 0.05
    }


def t_test_by_group(df, col):
    if col not in df.columns:
        return None

    grp0 = df[df[TARGET_COLUMN] == 0][col].dropna()
    grp1 = df[df[TARGET_COLUMN] == 1][col].dropna()
    t, p = stats.ttest_ind(grp0, grp1, equal_var=False)

    return {
        "feature": col,
        "mean_no_readmit": round(grp0.mean(), 4),
        "mean_readmit": round(grp1.mean(), 4),
        "t_stat": round(t, 4),
        "p_value": round(p, 6),
        "significant": p < 0.05
    }


def ab_test_insulin_readmission(df):
    # group A = no insulin (encoded as 0), group B = any insulin use
    grp_a = df[df["insulin"] == 0][TARGET_COLUMN]
    grp_b = df[df["insulin"] >= 1][TARGET_COLUMN]

    rate_a = grp_a.mean()
    rate_b = grp_b.mean()
    _, p = stats.ttest_ind(grp_a, grp_b, equal_var=False)

    print(f"no insulin readmission rate: {rate_a:.4f}")
    print(f"insulin readmission rate:    {rate_b:.4f}")
    print(f"difference: {rate_b - rate_a:.4f}  p={p:.4f}")

    os.makedirs(FIGURES_PATH, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(["No Insulin", "Any Insulin"], [rate_a, rate_b], color=["steelblue", "coral"])
    ax.set_ylabel("Early Readmission Rate")
    ax.set_title("A/B Test: Insulin vs Readmission")
    for i, v in enumerate([rate_a, rate_b]):
        ax.text(i, v + 0.001, f"{v:.3f}", ha="center")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "ab_test_insulin.png"), dpi=150)
    plt.close()

    return {"rate_no_insulin": rate_a, "rate_insulin": rate_b, "p_value": p}


def run_all_tests(df):
    print("\n--- chi-square tests ---")
    chi_results = []
    for col in CATEGORICAL_TEST_COLS:
        r = chi_square_test(df, col)
        if r:
            chi_results.append(r)
            sig = "YES" if r["significant"] else "no"
            print(f"  {col}: chi2={r['chi2']}  p={r['p_value']}  significant={sig}")

    print("\n--- t-tests ---")
    t_results = []
    for col in NUMERIC_COLS:
        r = t_test_by_group(df, col)
        if r:
            t_results.append(r)
            sig = "YES" if r["significant"] else "no"
            print(f"  {col}: t={r['t_stat']}  p={r['p_value']}  significant={sig}")

    print("\n--- A/B test: insulin ---")
    ab = ab_test_insulin_readmission(df)

    # save chi-square table as image for the report
    if chi_results:
        os.makedirs(FIGURES_PATH, exist_ok=True)
        cdf = pd.DataFrame(chi_results)[["feature", "chi2", "p_value", "significant"]]
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.axis("off")
        t = ax.table(cellText=cdf.values, colLabels=cdf.columns, loc="center", cellLoc="center")
        t.auto_set_font_size(True)
        plt.title("Chi-Square Results", pad=10)
        plt.tight_layout()
        plt.savefig(os.path.join(FIGURES_PATH, "chi_square_results.png"), dpi=150)
        plt.close()

    return chi_results, t_results, ab


def main():
    df = load_data()
    run_all_tests(df)


if __name__ == "__main__":
    main()