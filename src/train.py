import os
import sys
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROCESSED_DATA_PATH, MODEL_OUTPUT_PATH, TARGET_COLUMN, RANDOM_STATE, TEST_SIZE


def load_processed_data():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    print(f"X shape: {X.shape}")
    print("class counts:\n", y.value_counts())
    return X, y


def split_data(X, y):
    return train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)


def apply_smote(X_train, y_train):
    sm = SMOTE(random_state=RANDOM_STATE)
    X_res, y_res = sm.fit_resample(X_train, y_train)
    print("after smote:", pd.Series(y_res).value_counts().to_dict())
    return X_res, y_res


def train_logistic_regression(X_train, y_train):
    print("training logistic regression...")
    lr = LogisticRegression(max_iter=2000, solver="saga", random_state=RANDOM_STATE, class_weight="balanced")
    lr.fit(X_train, y_train)
    return lr


def train_random_forest(X_train, y_train):
    print("training random forest...")
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [6, 10],
        "min_samples_split": [5, 10],
    }
    rf = RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced")
    gs = GridSearchCV(rf, param_grid, cv=3, scoring="f1", n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    print("best rf params:", gs.best_params_)
    return gs.best_estimator_


def train_xgboost(X_train, y_train):
    print("training xgboost...")
    # handle imbalance with scale_pos_weight
    ratio = int((y_train == 0).sum() / (y_train == 1).sum())
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [4, 6],
        "learning_rate": [0.05, 0.1],
    }
    xgb = XGBClassifier(
        scale_pos_weight=ratio,
        random_state=RANDOM_STATE,
        eval_metric="logloss"
    )
    gs = GridSearchCV(xgb, param_grid, cv=3, scoring="f1", n_jobs=-1, verbose=1)
    gs.fit(X_train, y_train)
    print("best xgb params:", gs.best_params_)
    return gs.best_estimator_


def save_model(model, name):
    os.makedirs(MODEL_OUTPUT_PATH, exist_ok=True)
    path = os.path.join(MODEL_OUTPUT_PATH, f"{name}.joblib")
    joblib.dump(model, path)
    print(f"saved {name} -> {path}")


def save_test_split(X_test, y_test):
    os.makedirs(MODEL_OUTPUT_PATH, exist_ok=True)
    X_test.to_csv(os.path.join(MODEL_OUTPUT_PATH, "X_test.csv"), index=False)
    y_test.to_csv(os.path.join(MODEL_OUTPUT_PATH, "y_test.csv"), index=False)


def main():
    X, y = load_processed_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train, y_train = apply_smote(X_train, y_train)

    lr  = train_logistic_regression(X_train, y_train)
    rf  = train_random_forest(X_train, y_train)
    xgb = train_xgboost(X_train, y_train)

    save_model(lr,  "logistic_regression")
    save_model(rf,  "random_forest")
    save_model(xgb, "xgboost_model")
    save_test_split(X_test, y_test)

    print("all models saved.")
    return lr, rf, xgb, X_test, y_test


if __name__ == "__main__":
    main()