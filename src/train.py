"""
Training pipeline with SMOTE for class imbalance.
"""

import os
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from preprocess import load_data, clean_data, get_features, build_preprocessor


DATA_PATH = "../data/churn.csv"
MODEL_DIR = "../models"
os.makedirs(MODEL_DIR, exist_ok=True)


def train():
    df = load_data(DATA_PATH)
    df = clean_data(df)
    X, y, numeric_features, categorical_features = get_features(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(numeric_features, categorical_features)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
    }

    best_model_name, best_pipeline, best_auc = None, None, 0

    for name, model in models.items():
        pipe = ImbPipeline([
            ("preprocessor", preprocessor),
            ("smote", SMOTE(random_state=42)),
            ("model", model),
        ])
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, proba)
        print(f"\n--- {name} ---")
        print(classification_report(y_test, preds))
        print(f"AUC-ROC: {auc:.4f}")

        if auc > best_auc:
            best_auc = auc
            best_model_name = name
            best_pipeline = pipe

    print(f"\nBest model: {best_model_name} (AUC: {best_auc:.4f})")
    joblib.dump(best_pipeline, os.path.join(MODEL_DIR, "best_model.pkl"))
    print("Model saved to models/best_model.pkl")


if __name__ == "__main__":
    train()
