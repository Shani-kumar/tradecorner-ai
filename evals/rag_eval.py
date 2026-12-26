"""Golden-set RAG Evaluation Suite for TradeCorner AI.

Measures:
1. Retrieval Hit@K (did the expected source_id appear in the top-K retrieved chunks?)
2. Answer Quality (did the support reply include the expected factual keywords?)

Run:
    uv run python -m evals.rag_eval
"""

from dataclasses import dataclass
from fastapi.testclient import TestClient
from app.config import get_settings
from app.main import app


@dataclass(frozen=True)
class EvalCase:
    name: str
    question: str
    expected_source_id: str
    expected_keywords: tuple[str, ...]
    store_id: str | None = None


GOLDEN_CASES: list[EvalCase] = [
    EvalCase(
        name="pricing_plans",
        question="What is the price of Starter and Growth plans?",
        expected_source_id="plans",
        expected_keywords=("799", "1,999", "0%"),
    ),
    EvalCase(
        name="razorpay_payouts",
        question="Where do customer UPI and card payments go?",
        expected_source_id="payments",
        expected_keywords=("razorpay", "bank"),
    ),
    EvalCase(
        name="local_rider_pin",
        question="How does the Magic Rider Link and delivery PIN work?",
        expected_source_id="delivery_and_rider",
        expected_keywords=("pin", "delivered"),
    ),
    EvalCase(
        name="store_deactivation",
        question="How do I pause or deactivate my store?",
        expected_source_id="deactivation_and_returns",
        expected_keywords=("store unavailable", "email support"),
    ),
]


def run_eval(top_k: int = 3) -> None:
    headers = {"X-Internal-Secret": get_settings().ai_internal_secret}
    hit_count = 0
    answer_score_sum = 0.0

    with TestClient(app) as client:
        # Ensure platform knowledge is synced before evaluating
        sync_resp = client.post("/internal/rag/sync", headers=headers, json={"store_id": None})
        assert sync_resp.status_code == 200, f"Sync failed: {sync_resp.text}"

        print(f"\n=== TradeCorner RAG Eval (Hit@{top_k} & Answer Quality) ===")
        for case in GOLDEN_CASES:
            # 1. Retrieval Hit@K
            search_resp = client.post(
                "/internal/rag/search",
                headers=headers,
                json={"store_id": case.store_id, "query": case.question, "limit": top_k},
            )
            chunks = search_resp.json().get("chunks", [])
            retrieved_ids = [c.get("source_id") for c in chunks]
            hit = case.expected_source_id in retrieved_ids
            if hit:
                hit_count += 1

            # 2. End-to-End Support Answer Quality
            sup_resp = client.post(
                "/internal/support",
                headers=headers,
                json={
                    "store_id": case.store_id,
                    "user_id": None,
                    "role": "GUEST",
                    "message": case.question,
                    "history": [],
                },
            )
            reply = sup_resp.json().get("data", {}).get("reply", "").lower()
            matched_kw = [kw for kw in case.expected_keywords if kw in reply]
            kw_score = len(matched_kw) / len(case.expected_keywords)
            answer_score_sum += kw_score

            status = "PASS" if (hit and kw_score >= 0.5) else "FAIL"
            print(
                f"[{status}] {case.name:<20} | Hit@{top_k}: {str(hit):<5} "
                f"(got {retrieved_ids}) | Answer KW: {len(matched_kw)}/{len(case.expected_keywords)}"
            )

    total = len(GOLDEN_CASES)
    hit_rate = (hit_count / total) * 100
    avg_answer = (answer_score_sum / total) * 100
    print(f"\nSummary: Hit@{top_k} = {hit_count}/{total} ({hit_rate:.0f}%) | Avg Answer Quality = {avg_answer:.0f}%\n")

    if hit_rate < 75.0:
        raise SystemExit(1)


if __name__ == "__main__":
    run_eval(top_k=3)
