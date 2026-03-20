import os
import sys
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_OUTPUT_PATH, FIGURES_PATH


def load_model_and_data():
    model = joblib.load(os.path.join(MODEL_OUTPUT_PATH, "xgboost_model.joblib"))
    X_test = pd.read_csv(os.path.join(MODEL_OUTPUT_PATH, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(MODEL_OUTPUT_PATH, "y_test.csv")).squeeze()
    print(f"loaded model and test data: {X_test.shape}")
    return model, X_test, y_test


def compute_shap_values(model, X_test):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_test)
    return explainer, shap_values


def plot_summary_beeswarm(shap_values, X_test):
    os.makedirs(FIGURES_PATH, exist_ok=True)
    plt.figure(figsize=(10, 7))
    shap.summary_plot(shap_values, X_test, show=False)
    plt.title("SHAP Summary - Feature Impact")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "shap_beeswarm.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("beeswarm saved")


def plot_bar_importance(shap_values, X_test):
    os.makedirs(FIGURES_PATH, exist_ok=True)
    plt.figure(figsize=(9, 6))
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.title("SHAP Feature Importance")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "shap_bar.png"), dpi=150, bbox_inches="tight")
    plt.close()
    print("bar importance saved")


def plot_waterfall(shap_values, idx=0):
    os.makedirs(FIGURES_PATH, exist_ok=True)
    plt.figure(figsize=(9, 6))
    shap.waterfall_plot(shap_values[idx], show=False)
    plt.title(f"Patient #{idx} - Risk Explanation")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, f"shap_waterfall_patient{idx}.png"),
                dpi=150, bbox_inches="tight")
    plt.close()
    print(f"waterfall for patient {idx} saved")


def top_features(shap_values, X_test, n=10):
    mean_abs = np.abs(shap_values.values).mean(axis=0)
    imp = pd.DataFrame({
        "feature": X_test.columns,
        "mean_shap": mean_abs
    }).sort_values("mean_shap", ascending=False).head(n)
    print("\ntop features:\n", imp.to_string(index=False))
    return imp


def main():
    model, X_test, y_test = load_model_and_data()
    _, shap_values = compute_shap_values(model, X_test)
    plot_summary_beeswarm(shap_values, X_test)
    plot_bar_importance(shap_values, X_test)
    plot_waterfall(shap_values, idx=0)
    top_features(shap_values, X_test)


if __name__ == "__main__":
    main()