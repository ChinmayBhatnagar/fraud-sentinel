"""
Orchestrator — Step 6c.

Coordinates the full agentic investigation pipeline:
  1. Load flagged transactions from SHAP explanations
  2. For each transaction: Investigator → Critic
  3. If critic rejects: Investigator revises once
  4. Save final investigation reports

This is the same DAG orchestration pattern as ARDIS.
"""

import json
import os
import time
from dotenv import load_dotenv
from src.agents.investigator_agent import InvestigatorAgent
from src.agents.critic_agent import CriticAgent

load_dotenv()

SHAP_PATH = "models/shap_explanations.json"
OUTPUT_PATH = "models/investigation_reports.json"
RETRY_ATTEMPTS = 3
RETRY_WAIT_SECONDS = 30
DELAY_BETWEEN_TRANSACTIONS = 30


def call_with_retry(fn, *args, **kwargs):
    """Call fn with retry logic for rate limit errors (429)."""
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            if "429" in str(e) and attempt < RETRY_ATTEMPTS - 1:
                wait = RETRY_WAIT_SECONDS * (attempt + 1)
                print(f"  ⚠ Rate limit hit. Waiting {wait}s before retry...")
                time.sleep(wait)
            else:
                raise


def run_pipeline(num_transactions: int = 5):
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "GEMINI_API_KEY not found. "
            "Make sure it's set in your .env file."
        )

    investigator = InvestigatorAgent(api_key)
    critic = CriticAgent(api_key)

    print(f"Loading flagged transactions from {SHAP_PATH}...")
    with open(SHAP_PATH) as f:
        transactions = json.load(f)

    # Run on first N transactions for now
    transactions = transactions[:num_transactions]
    print(f"Running agentic pipeline on {len(transactions)} transactions...\n")

    final_reports = []

    for i, txn in enumerate(transactions):
        txn_id = txn["transaction_id"]
        fraud_pct = txn["fraud_probability"] * 100
        label = "FRAUD" if txn["actual_label"] == 1 else "unconfirmed"
        print(f"[{i+1}/{len(transactions)}] Transaction #{txn_id} "
              f"| {fraud_pct:.1f}% fraud | {label}")

        # --- Step 1: Investigate ---
        print("  → Investigator Agent running...")
        result = call_with_retry(investigator.investigate, txn)

        # --- Step 2: Critic reviews ---
        time.sleep(15)
        print("  → Critic Agent reviewing...")
        critique = call_with_retry(critic.critique, txn, result)
        print(f"  → Verdict: {critique['verdict']}")

        # --- Step 3: Revise once if rejected ---
        if not critique["approved"]:
            print("  → Revision requested. Investigator revising...")
            revision_context = {
                **txn,
                "_critic_feedback": critique["critique"]
            }
            result = call_with_retry(investigator.investigate, revision_context)
            print("  → Revision complete.")

        final_reports.append({
            "transaction_id": txn_id,
            "fraud_probability": txn["fraud_probability"],
            "actual_label": txn["actual_label"],
            "investigation_report": result["investigation_report"],
            "critic_verdict": critique["verdict"],
            "critic_notes": critique["critique"],
            "revised": not critique["approved"]
        })
        print()

        # Pause between transactions to avoid hitting rate limits
        if i < len(transactions) - 1:
            print(f"  ⏳ Waiting {DELAY_BETWEEN_TRANSACTIONS}s before next transaction...")
            time.sleep(DELAY_BETWEEN_TRANSACTIONS)

    # Save reports
    with open(OUTPUT_PATH, "w") as f:
        json.dump(final_reports, f, indent=2)
    print(f"Saved {len(final_reports)} investigation reports → {OUTPUT_PATH}")

    # Print one full report as preview
    print("\n" + "="*60)
    print("SAMPLE INVESTIGATION REPORT (Transaction #1)")
    print("="*60)
    print(final_reports[0]["investigation_report"])
    print("\nCRITIC VERDICT:", final_reports[0]["critic_verdict"])
    print("="*60)
    print("\nDone. Ready for Step 7: FastAPI service.")


if __name__ == "__main__":
    run_pipeline(num_transactions=5)