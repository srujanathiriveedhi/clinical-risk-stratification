import os
import sys
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, roc_curve
)

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_OUTPUT_PATH, FIGURES_PATH


def load_model(name):
    path = os.path.join(MODEL_OUTPUT_PATH, f"{name}.joblib")
    return joblib.load(path)


def load_test_split():
    X_test = pd.read_csv(os.path.join(MODEL_OUTPUT_PATH, "X_test.csv"))
    y_test = pd.read_csv(os.path.join(MODEL_OUTPUT_PATH, "y_test.csv")).squeeze()
    return X_test, y_test


def compute_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    return {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1":        round(f1_score(y_test, y_pred, zero_division=0), 4),
        "AUC-ROC":   round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else "N/A",
    }


def plot_confusion_matrix(model, X_test, y_test, model_name):
    os.makedirs(FIGURES_PATH, exist_ok=True)
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=["Not Readmitted", "Readmitted"],
                yticklabels=["Not Readmitted", "Readmitted"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    fname = f"confusion_matrix_{model_name.lower().replace(' ', '_')}.png"
    plt.savefig(os.path.join(FIGURES_PATH, fname), dpi=150)
    plt.close()
    print(f"saved confusion matrix for {model_name}")


def plot_roc_curves(models_dict, X_test, y_test):
    os.makedirs(FIGURES_PATH, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 5))

    colors = ["steelblue", "coral", "green"]
    for (name, model), color in zip(models_dict.items(), colors):
        if not hasattr(model, "predict_proba"):
            continue
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc = roc_auc_score(y_test, y_prob)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})", color=color)

    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_PATH, "roc_curves_all_models.png"), dpi=150)
    plt.close()
    print("saved roc curves")


def main():
    X_test, y_test = load_test_split()

    models = {
        "Logistic Regression": load_model("logistic_regression"),
        "Random Forest":       load_model("random_forest"),
        "XGBoost":             load_model("xgboost_model"),
    }

    results = {}
    for name, model in models.items():
        results[name] = compute_metrics(model, X_test, y_test)
        plot_confusion_matrix(model, X_test, y_test, name)

    results_df = pd.DataFrame(results).T
    print("\n", results_df.to_string())

    plot_roc_curves(models, X_test, y_test)
    return results


if __name__ == "__main__":
    main()