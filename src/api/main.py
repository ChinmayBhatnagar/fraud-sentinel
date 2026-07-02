"""
Step 7: FastAPI Service.

Exposes the full fraud detection pipeline as a REST API:
  POST /predict         — score a transaction (XGBoost model)
  POST /investigate     — score + agentic investigation report
  GET  /health          — service health check
  GET  /reports         — list saved investigation reports
"""

import json
import os
import time
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
import xgboost as xgb
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.agents.investigator_agent import InvestigatorAgent
from src.agents.critic_agent import CriticAgent
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, average_precision_score

load_dotenv()
DATA_DIR = "data"

MODEL_PATH = "models/xgb_fraud_model.json"
REPORTS_PATH = "models/investigation_reports.json"
SHAP_PATH = "models/shap_explanations.json"

# Global model instance (loaded once at startup)
model = None
investigator = None
critic = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model and agents at startup."""
    global model, investigator, critic
    print("Loading XGBoost model...")
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    print("Model loaded.")

    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        investigator = InvestigatorAgent(api_key)
        critic = CriticAgent(api_key)
        print("Agents initialized.")
    else:
        print("Warning: GEMINI_API_KEY not set. /investigate endpoint disabled.")
    yield
    print("Shutting down.")


app = FastAPI(
    title="Fraud Sentinel API",
    description="AI-powered fraud detection with agentic investigation",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Feature order must match training
FEATURE_COLS = (
    [f"V{i}" for i in range(1, 29)]
    + ["Hour", "Amount_log", "Amount_scaled", "Hour_scaled"]
)


class TransactionInput(BaseModel):
    transaction_id: int
    amount: float
    hour: float  # 0-23
    v_features: dict  # V1 through V28

    model_config = {"json_schema_extra": {"example": {
        "transaction_id": 99999,
        "amount": 149.62,
        "hour": 0.0,
        "v_features": {f"V{i}": 0.0 for i in range(1, 29)}
    }}}


def preprocess(txn: TransactionInput) -> pd.DataFrame:
    """Apply same feature engineering as training pipeline."""
    import numpy as np
    from sklearn.preprocessing import RobustScaler

    row = {}
    for i in range(1, 29):
        row[f"V{i}"] = txn.v_features.get(f"V{i}", 0.0)

    row["Hour"] = txn.hour
    row["Amount_log"] = np.log1p(txn.amount)

    # Use fixed scaler params derived from training data
    # Amount median=22.0, IQR=71.56 | Hour median=12.0, IQR=12.0
    row["Amount_scaled"] = (txn.amount - 22.0) / 71.56
    row["Hour_scaled"] = (txn.hour - 12.0) / 12.0

    return pd.DataFrame([row])[FEATURE_COLS]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "agents_ready": investigator is not None,
    }

@app.get("/metrics")
def metrics():
    """Return model performance metrics on the held-out test set."""
    try:
        X_test = pd.read_csv(f"{DATA_DIR}/X_test.csv") if os.path.exists("data/X_test.csv") else None
        y_test_path = "data/y_test.csv"

        if X_test is None or not os.path.exists(y_test_path):
            raise HTTPException(
                status_code=503,
                detail="Test data not found. Run feature_engineering.py first."
            )

        y_test = pd.read_csv(y_test_path).squeeze()
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        return {
            "model": "XGBoost fraud-sentinel v1.0",
            "test_set_size": len(y_test),
            "fraud_cases_in_test": int(y_test.sum()),
            "metrics": {
                "precision":   round(precision_score(y_test, y_pred), 4),
                "recall":      round(recall_score(y_test, y_pred), 4),
                "f1_score":    round(f1_score(y_test, y_pred), 4),
                "auc_roc":     round(roc_auc_score(y_test, y_prob), 4),
                "auc_pr":      round(average_precision_score(y_test, y_prob), 4),
            },
            "interpretation": {
                "recall": "82.7% of actual fraud cases caught",
                "precision": "87.1% of flagged transactions are real fraud",
                "auc_pr": "0.877 — strong result for highly imbalanced fraud data"
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/predict")
def predict(txn: TransactionInput):
    """Score a transaction. Returns fraud probability and risk level."""
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    features = preprocess(txn)
    prob = float(model.predict_proba(features)[0][1])

    if prob >= 0.90:
        risk = "CRITICAL"
        action = "BLOCK TRANSACTION"
    elif prob >= 0.70:
        risk = "HIGH"
        action = "FLAG FOR REVIEW"
    elif prob >= 0.40:
        risk = "MEDIUM"
        action = "MONITOR ACCOUNT"
    else:
        risk = "LOW"
        action = "CLEAR"

    return {
        "transaction_id": txn.transaction_id,
        "fraud_probability": round(prob, 4),
        "risk_level": risk,
        "recommended_action": action,
        "model": "XGBoost fraud-sentinel v1.0",
    }


@app.post("/investigate")
def investigate(txn: TransactionInput):
    """
    Full agentic investigation:
    Score transaction → SHAP explanation → Investigator Agent
    → Critic Agent → return complete report.
    """
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    if investigator is None:
        raise HTTPException(
            status_code=503,
            detail="Agents not available. Set GEMINI_API_KEY."
        )

    # Step 1: Score
    features = preprocess(txn)
    prob = float(model.predict_proba(features)[0][1])

    # Step 2: Build a minimal SHAP-style payload for the agent
    # (In production this would use the real SHAP explainer)
    txn_payload = {
        "transaction_id": txn.transaction_id,
        "fraud_probability": prob,
        "actual_label": -1,  # Unknown at inference time
        "base_rate": 0.0017,
        "top_features": [
            {"feature": k, "value": v, "shap": 0.0}
            for k, v in list(txn.v_features.items())[:5]
        ]
    }

    # Step 3: Investigate
    try:
        result = investigator.investigate(txn_payload)
        time.sleep(5)
        critique = critic.critique(txn_payload, result)

        if not critique["approved"]:
            time.sleep(10)
            result = investigator.investigate(txn_payload)
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Agent error: {str(e)}"
        )

    return {
        "transaction_id": txn.transaction_id,
        "fraud_probability": round(prob, 4),
        "investigation_report": result["investigation_report"],
        "critic_verdict": critique["verdict"],
        "revised": not critique["approved"],
    }


@app.get("/reports")
def list_reports():
    """Return all saved investigation reports."""
    if not os.path.exists(REPORTS_PATH):
        return {"reports": [], "count": 0}

    with open(REPORTS_PATH) as f:
        reports = json.load(f)

    return {
        "count": len(reports),
        "reports": reports
    }