# 🛡️ Fraud Sentinel

> AI-powered payment fraud detection with agentic investigation — built targeting real-world fintech fraud ops workflows.

![Python](https://img.shields.io/badge/Python-3.14-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-3.3-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.138-green)
![Gemini](https://img.shields.io/badge/Gemini-2.5--flash-purple)

---

## What It Does

Fraud Sentinel detects fraudulent payment transactions using a trained XGBoost classifier, then goes further — an **agentic investigation layer** (Investigator Agent → Critic Agent) automatically generates human-readable fraud reports explaining *why* each flagged transaction is suspicious, in plain English that a fraud ops team can act on immediately.

This mirrors the workflow of a real fraud operations team: model flags → analyst investigates → supervisor reviews → action taken.

---

## Architecture
Raw Transaction Data (284,807 transactions)
│
▼
┌─────────────────────┐
│  Feature Engineering │  • Hour-of-day extraction
│                     │  • Log-transform Amount
└────────┬────────────┘  • RobustScaler normalization
│
▼
┌─────────────────────┐
│   XGBoost Classifier │  • scale_pos_weight for imbalance
│                     │  • Trained on 32 features
└────────┬────────────┘  • Eval metric: AUC-PR
│
▼
┌─────────────────────┐
│  SHAP Explainability │  • Per-transaction feature importance
│                     │  • Top drivers of fraud score
└────────┬────────────┘  • Saved as JSON for agent consumption
│
▼
┌──────────────────────────────────────┐
│         Agentic Investigation Layer   │
│                                      │
│  ┌─────────────────────┐             │
│  │  Investigator Agent  │ ──────┐    │
│  │  (Gemini 2.5 Flash) │       │    │
│  └─────────────────────┘       │    │
│                                 ▼    │
│  ┌─────────────────────┐   APPROVED  │
│  │    Critic Agent     │ ──────────► Final Report
│  │  (Gemini 2.5 Flash) │             │
│  └────────┬────────────┘             │
│           │ NEEDS REVISION           │
│           └──► Investigator revises  │
└──────────────────────────────────────┘
│
▼
┌─────────────────────┐
│    FastAPI Service   │  POST /predict
│                     │  POST /investigate
│                     │  GET  /metrics
└────────┬────────────┘  GET  /reports
│
▼
┌─────────────────────┐
│      Demo UI        │  Analyse · Investigate · Reports tabs
└─────────────────────┘

---

## Model Performance

Evaluated on held-out test set (56,962 transactions, 98 fraud cases):

| Metric      | Score  | Notes                                      |
|-------------|--------|--------------------------------------------|
| Recall      | 82.7%  | 81 of 98 fraud cases caught                |
| Precision   | 87.1%  | When flagged, correct 87% of the time      |
| F1 Score    | 84.8%  |                                            |
| AUC-ROC     | 0.969  | Near-perfect ranking                       |
| AUC-PR      | 0.877  | Primary metric for imbalanced fraud data   |

> **Why AUC-PR, not accuracy?** The dataset is 99.83% legitimate. A model predicting "not fraud" for everything achieves 99.83% accuracy — but catches zero fraud. AUC-PR measures performance where it matters: on the fraud cases themselves.

---

## Tech Stack

| Layer | Technology |
|---|---|
| ML Model | XGBoost 3.3 with `scale_pos_weight` for class imbalance |
| Explainability | SHAP TreeExplainer |
| Agent Framework | Google Gemini 2.5 Flash (no LangChain — custom agent loop) |
| API | FastAPI + Uvicorn |
| Data | Kaggle Credit Card Fraud Detection (284,807 transactions) |
| Language | Python 3.14 |

---

## Project Structure
fraud-sentinel/
├── src/
│   ├── agents/
│   │   ├── investigator_agent.py   # Writes fraud investigation reports
│   │   ├── critic_agent.py         # Reviews and approves/rejects reports
│   │   └── orchestrator.py         # Coordinates full agent pipeline
│   ├── api/
│   │   └── main.py                 # FastAPI service (predict/investigate/metrics)
│   ├── explore_data.py             # Dataset exploration
│   ├── feature_engineering.py      # Feature engineering + train/test split
│   ├── train_model.py              # XGBoost training + evaluation
│   └── explain.py                  # SHAP explainability
├── models/
│   ├── xgb_fraud_model.json        # Trained model
│   ├── shap_explanations.json      # Per-transaction SHAP values
│   └── investigation_reports.json  # Agentic investigation outputs
├── data/                           # Dataset (gitignored)
├── demo.html                       # Browser demo UI
├── requirements.txt
└── README.md

---

## Quickstart

```bash
# 1. Clone and set up environment
git clone https://github.com/ChinmayBhatnagar/fraud-sentinel.git
cd fraud-sentinel
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# 2. Download dataset
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ --unzip

# 3. Run the full pipeline
python3 src/explore_data.py
python3 src/feature_engineering.py
python3 src/train_model.py
python3 src/explain.py

# 4. Set up environment variables
echo "GEMINI_API_KEY=your_key_here" > .env

# 5. Run agentic investigation pipeline
python3 -m src.agents.orchestrator

# 6. Start the API server
python3 -m uvicorn src.api.main:app --reload --port 8000

# 7. Open demo UI
open demo.html
```

---

## API Endpoints

### `POST /predict`
Score a transaction instantly.

```json
{
  "transaction_id": 99999,
  "amount": 149.62,
  "hour": 14.0,
  "v_features": { "V1": -1.36, "V14": -0.31, ... }
}
```

Response:
```json
{
  "transaction_id": 99999,
  "fraud_probability": 0.0001,
  "risk_level": "LOW",
  "recommended_action": "CLEAR"
}
```

### `POST /investigate`
Full agentic investigation — returns a human-readable fraud report.

### `GET /metrics`
Model performance on held-out test set.

### `GET /reports`
All saved investigation reports.

---

## Sample Investigation Report
FRAUD INVESTIGATION REPORT — Transaction #840
RISK LEVEL: CRITICAL
SUMMARY:
This transaction carries an extremely high fraud risk (100% probability).
Multiple highly anomalous authentication patterns are present, all
characteristic of fraudulent activity. This transaction has been confirmed fraud.
KEY SUSPICIOUS SIGNALS:

Anomalous Authentication Pattern (V14): Significantly negative value
indicates a highly unusual authentication pattern — major fraud signal.
Irregular Authentication Signals (V10): Strongly outside normal parameters.
Unusual Behavioral Signal (V4): Irregular pattern further raises suspicion.
Deviant Signal (V7): Highly atypical, adding to the fraud indication.

RECOMMENDED ACTION: BLOCK TRANSACTION
ANALYST NOTES:
The confluence of multiple strong authentication anomalies provides
clear evidence. All major features point toward fraud simultaneously.

---

## Key Design Decisions

**Why XGBoost over a neural network?**
Interpretability matters in fraud ops. XGBoost + SHAP gives per-transaction feature importance that the agent can use to write meaningful reports. A black-box neural network can't do this.

**Why a custom agent loop instead of LangChain?**
LangChain adds abstraction overhead and makes debugging harder. A direct Investigator → Critic loop (same pattern as [ARDIS](https://github.com/ChinmayBhatnagar/ardis-agent)) gives full control over the revision logic and is easier to explain in an interview.

**Why `scale_pos_weight`?**
With 577 legitimate transactions per fraud case, an unweighted model learns to ignore fraud entirely. `scale_pos_weight = 577` tells XGBoost to treat each fraud case as if it were 577 samples, balancing the gradient updates.

---

## Author

**Chinmay Bhatnagar** — System Engineer at Infosys, pursuing AI/ML engineering roles in fintech.

[GitHub](https://github.com/ChinmayBhatnagar) · [LinkedIn](https://linkedin.com/in/chinmaybhatnagar)