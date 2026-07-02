"""
Step 5: SHAP Explainability.

SHAP (SHapley Additive exPlanations) answers the question:
"WHY did the model flag this transaction as fraud?"

Instead of just a score (0.87 fraud probability), SHAP tells us:
  - V14 pushed the score UP by 0.32  (suspicious)
  - V4 pushed the score DOWN by 0.11 (looks legitimate)
  - Amount_log pushed the score UP by 0.08 (unusual amount)

This is what powers the agentic investigation layer in Step 6.
The agent will read these explanations and write human-readable
summaries of WHY each flagged transaction looks suspicious.
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import json
import os

DATA_DIR = "data"
MODEL_DIR = "models"
OUTPUT_DIR = "models"


def load():
    print("Loading model and test data...")
    model = xgb.XGBClassifier()
    model.load_model(f"{MODEL_DIR}/xgb_fraud_model.json")

    X_test = pd.read_csv(f"{DATA_DIR}/X_test.csv")
    y_test = pd.read_csv(f"{DATA_DIR}/y_test.csv").squeeze()
    print(f"Test set: {X_test.shape[0]:,} rows, {y_test.sum()} fraud cases")
    return model, X_test, y_test


def compute_shap(model, X_test):
    print("\nComputing SHAP values (this takes ~30 seconds)...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    print("SHAP values computed.")
    return explainer, shap_values


def show_global_importance(shap_values, X_test):
    print("\n=== Top 10 Most Important Features (Global) ===")
    print("These features matter most across ALL transactions:\n")

    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        "Feature": X_test.columns,
        "Mean |SHAP|": mean_abs_shap
    }).sort_values("Mean |SHAP|", ascending=False).head(10)

    for i, row in importance_df.iterrows():
        bar = "█" * int(row["Mean |SHAP|"] * 200)
        print(f"  {row['Feature']:<15} {row['Mean |SHAP|']:.4f}  {bar}")


def explain_single_transaction(idx, X_test, y_test, y_prob,
                                shap_values, explainer):
    print(f"\n=== Explaining Transaction #{idx} ===")
    fraud_label = "🚨 FRAUD" if y_test.iloc[idx] == 1 else "✅ LEGITIMATE"
    print(f"Actual label:     {fraud_label}")
    print(f"Model confidence: {y_prob[idx]*100:.1f}% fraud probability")

    # Get SHAP values for this transaction
    sv = shap_values[idx]
    base = explainer.expected_value

    print(f"\nBase rate (average fraud probability): {base*100:.2f}%")
    print(f"Final prediction:                      {y_prob[idx]*100:.1f}%")
    print(f"Total SHAP shift:                      "
          f"{(y_prob[idx] - base)*100:+.1f}%")

    # Top contributors
    contrib = pd.DataFrame({
        "Feature": X_test.columns,
        "Value": X_test.iloc[idx].values,
        "SHAP": sv
    }).sort_values("SHAP", key=abs, ascending=False).head(8)

    print("\nTop features driving this prediction:")
    print(f"  {'Feature':<15} {'Raw Value':>12}  {'SHAP Impact':>12}  Direction")
    print("  " + "-" * 60)
    for _, row in contrib.iterrows():
        direction = "▲ RAISES fraud score" if row["SHAP"] > 0 \
                    else "▼ lowers fraud score"
        print(f"  {row['Feature']:<15} {row['Value']:>12.4f}  "
              f"{row['SHAP']:>+12.4f}  {direction}")

    return contrib


def save_explanations(X_test, y_test, y_prob, shap_values, explainer):
    """
    Save per-transaction SHAP explanations as JSON.
    The agentic layer (Step 6) will load this to write
    human-readable fraud investigation reports.
    """
    print("\nSaving per-transaction explanations for the agent...")
    flagged = X_test[y_prob > 0.5].copy()
    flagged_idx = flagged.index.tolist()

    explanations = []
    for idx in flagged_idx[:50]:  # Save first 50 flagged transactions
        sv = shap_values[idx]
        contrib = pd.DataFrame({
            "feature": X_test.columns,
            "value": X_test.iloc[idx].values,
            "shap": sv
        }).sort_values("shap", key=abs, ascending=False).head(5)

        explanations.append({
            "transaction_id": int(idx),
            "fraud_probability": float(y_prob[idx]),
            "actual_label": int(y_test.iloc[idx]),
            "base_rate": float(explainer.expected_value),
            "top_features": contrib.to_dict(orient="records")
        })

    out_path = f"{OUTPUT_DIR}/shap_explanations.json"
    with open(out_path, "w") as f:
        json.dump(explanations, f, indent=2)
    print(f"Saved {len(explanations)} flagged transaction explanations")
    print(f"  → {out_path}")
    print("  This JSON is what the agentic layer reads in Step 6.")


def main():
    model, X_test, y_test = load()

    y_prob = model.predict_proba(X_test)[:, 1]
    explainer, shap_values = compute_shap(model, X_test)

    show_global_importance(shap_values, X_test)

    # Explain the first actual fraud case in the test set
    fraud_indices = y_test[y_test == 1].index.tolist()
    explain_single_transaction(
        X_test.index.get_loc(fraud_indices[0]),
        X_test, y_test, y_prob, shap_values, explainer
    )

    # Explain a high-confidence fraud case
    high_conf_idx = np.argmax(y_prob)
    print("\n--- Highest confidence fraud prediction ---")
    explain_single_transaction(
        high_conf_idx,
        X_test, y_test, y_prob, shap_values, explainer
    )

    save_explanations(X_test, y_test, y_prob, shap_values, explainer)
    print("\nDone. Ready for Step 6: Agentic investigation layer.")


if __name__ == "__main__":
    main()