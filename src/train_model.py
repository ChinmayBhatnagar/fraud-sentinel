"""
Step 4: Train XGBoost fraud classifier.

Key decisions explained:
- scale_pos_weight: tells XGBoost about the imbalance (577 legit per fraud).
  Without this, the model ignores fraud cases since they're so rare.
- eval_metric: we track aucpr (area under precision-recall curve) NOT accuracy.
  Accuracy is useless here -- a model predicting all-legitimate gets 99.83%.
- Metrics we care about: Precision, Recall, F1, AUC-ROC, AUC-PR
"""

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)
import os

DATA_DIR = "data"
MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)


def load_data():
    print("Loading processed data...")
    X_train = pd.read_csv(f"{DATA_DIR}/X_train.csv")
    X_test = pd.read_csv(f"{DATA_DIR}/X_test.csv")
    y_train = pd.read_csv(f"{DATA_DIR}/y_train.csv").squeeze()
    y_test = pd.read_csv(f"{DATA_DIR}/y_test.csv").squeeze()
    print(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    return X_train, X_test, y_train, y_test


def train(X_train, y_train):
    # scale_pos_weight = number of legitimate / number of fraud
    # This is the single most important hyperparameter for imbalanced fraud data
    neg = (y_train == 0).sum()
    pos = (y_train == 1).sum()
    scale_pos_weight = neg / pos
    print(f"\nscale_pos_weight: {scale_pos_weight:.1f} "
          f"({neg:,} legitimate / {pos} fraud)")

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )

    print("\nTraining XGBoost model...")
    model.fit(X_train, y_train)
    print("Training complete.")
    return model


def evaluate(model, X_test, y_test):
    print("\n=== Evaluation on test set ===")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n--- Confusion Matrix ---")
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    print(f"True Negatives  (legit correctly rejected): {tn:,}")
    print(f"False Positives (legit wrongly flagged):    {fp:,}")
    print(f"False Negatives (fraud missed):             {fn}")
    print(f"True Positives  (fraud correctly caught):   {tp}")

    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred,
                                target_names=["Legitimate", "Fraud"]))

    auc_roc = roc_auc_score(y_test, y_prob)
    auc_pr = average_precision_score(y_test, y_prob)
    print(f"AUC-ROC: {auc_roc:.4f}  (1.0 = perfect, 0.5 = random)")
    print(f"AUC-PR:  {auc_pr:.4f}  (better metric for imbalanced data)")

    print("\n--- What these numbers mean ---")
    fraud_recall = tp / (tp + fn)
    fraud_precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    print(f"Of {tp + fn} actual fraud cases in test set:")
    print(f"  Caught: {tp} ({fraud_recall*100:.1f}% recall)")
    print(f"  Missed: {fn} ({(1-fraud_recall)*100:.1f}% miss rate)")
    print(f"  When we flag fraud, we're right {fraud_precision*100:.1f}% of the time (precision)")

    return y_prob


def save_model(model):
    path = f"{MODEL_DIR}/xgb_fraud_model.json"
    model.save_model(path)
    print(f"\nModel saved to {path}")


def main():
    X_train, X_test, y_train, y_test = load_data()
    model = train(X_train, y_train)
    y_prob = evaluate(model, X_test, y_test)
    save_model(model)
    print("\nDone. Ready for Step 5: SHAP explainability.")


if __name__ == "__main__":
    main()