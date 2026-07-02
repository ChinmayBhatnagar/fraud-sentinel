"""
Investigator Agent — Step 6a.

Takes a single flagged transaction's SHAP data and uses Gemini
to write a human-readable fraud investigation report.

This mirrors the Research Agent pattern from ARDIS:
  - Receives structured data (SHAP JSON)
  - Calls Gemini with a focused prompt
  - Returns a structured investigation report
"""

import json
from google import genai
from google.genai import types


class InvestigatorAgent:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-2.5-flash"

    def _build_prompt(self, transaction: dict) -> str:
        fraud_pct = transaction["fraud_probability"] * 100
        base_pct = max(transaction["base_rate"] * 100, 0)
        features = transaction["top_features"]

        feature_lines = []
        for f in features:
            direction = "RAISES suspicion" if f["shap"] > 0 \
                        else "lowers suspicion"
            feature_lines.append(
                f"  - {f['feature']}: value={f['value']:.4f}, "
                f"impact={f['shap']:+.4f} ({direction})"
            )
        feature_text = "\n".join(feature_lines)

        return f"""You are a senior fraud analyst at a payments company.

A machine learning model has flagged a transaction as likely fraudulent.
Your job is to write a clear, concise investigation report explaining WHY
this transaction is suspicious, based on the model's SHAP explanations.

TRANSACTION DATA:
- Transaction ID: #{transaction['transaction_id']}
- Fraud Probability: {fraud_pct:.1f}%
- Baseline fraud rate: {base_pct:.2f}%
- Actual label: {"CONFIRMED FRAUD" if transaction['actual_label'] == 1 else "UNCONFIRMED"}

TOP CONTRIBUTING FEATURES (from SHAP analysis):
{feature_text}

CONTEXT ON FEATURES:
- V14, V4, V10, V12 are PCA components of transaction authentication signals
- V14 strongly negative = anomalous authentication pattern (major fraud signal)
- Hour = hour of day (0-23) when transaction occurred
- Amount_log = log-transformed transaction amount
- Features with large positive SHAP values push toward fraud classification

Write a fraud investigation report with these exact sections:

RISK LEVEL: [CRITICAL / HIGH / MEDIUM / LOW]

SUMMARY:
2-3 sentences explaining the overall fraud risk in plain English.

KEY SUSPICIOUS SIGNALS:
Bullet points explaining each major suspicious feature in plain English.
Do not mention SHAP or technical ML terms — write for a fraud analyst, not a data scientist.

RECOMMENDED ACTION:
One of: BLOCK TRANSACTION | FLAG FOR REVIEW | MONITOR ACCOUNT | CLEAR

ANALYST NOTES:
Any additional context or caveats worth noting.

Be specific and professional. Do not use filler phrases like "it's important to note"."""

    def investigate(self, transaction: dict) -> dict:
        prompt = self._build_prompt(transaction)

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.3,  # Low temp = consistent, professional tone
                max_output_tokens=1024,
            )
        )

        report_text = response.text.strip()

        return {
            "transaction_id": transaction["transaction_id"],
            "fraud_probability": transaction["fraud_probability"],
            "actual_label": transaction["actual_label"],
            "investigation_report": report_text,
            "status": "investigated"
        }