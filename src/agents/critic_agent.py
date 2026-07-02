"""
Critic Agent — Step 6b.
"""

from google import genai
from google.genai import types


class CriticAgent:
    def __init__(self, api_key: str):
        self.client = genai.Client(api_key=api_key)
        self.model = "gemini-2.5-flash"

    def _build_prompt(self, transaction: dict, report: str) -> str:
        fraud_pct = transaction["fraud_probability"] * 100
        return f"""You are a senior fraud investigation supervisor.

A junior fraud analyst has written the following investigation report
for a transaction flagged at {fraud_pct:.1f}% fraud probability.

--- INVESTIGATION REPORT ---
{report}
--- END REPORT ---

Your job is to critically review this report. Check for:
1. Is the risk level consistent with the fraud probability ({fraud_pct:.1f}%)?
2. Are the suspicious signals explained clearly without jargon?
3. Is the recommended action appropriate and justified?
4. Is there any overconfidence, underconfidence, or missing context?
5. Would a fraud operations team member understand and trust this report?

Respond in this exact format:

VERDICT: [APPROVED / NEEDS REVISION]

CRITIQUE:
If APPROVED: 1-2 sentences on what the report does well.
If NEEDS REVISION: Specific bullet points on what needs to change and why.

CONFIDENCE IN VERDICT: [HIGH / MEDIUM / LOW]"""

    def critique(self, transaction: dict, investigation_result: dict) -> dict:
        report = investigation_result["investigation_report"]
        prompt = self._build_prompt(transaction, report)

        response = self.client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=512,
            )
        )

        critique_text = response.text.strip()
        approved = "VERDICT: APPROVED" in critique_text

        return {
            "transaction_id": transaction["transaction_id"],
            "verdict": "APPROVED" if approved else "NEEDS REVISION",
            "critique": critique_text,
            "approved": approved
        }