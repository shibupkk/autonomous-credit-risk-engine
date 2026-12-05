# tests/test_graph.py
import pytest
from httpx import AsyncClient, ASGITransport
from src.main import app
from src.core.graph import app_graph

@pytest.mark.asyncio
async def test_high_risk_triggers_deterministic_compliance_override():
    """
    Verifies that even if the mocked LLM says 'LOW_RISK', 
    the deterministic compliance rule overrides it when Z-Score < 1.81.
    """
    initial_state = {
        "company_name": "Distressed Corp",
        "raw_financials": {"total_debt": 300.0, "total_equity": 100.0, "z_score": 1.2},
        "audit_log": []
    }

    result = await app_graph.ainvoke(initial_state)

    assert result["metrics"].debt_to_equity == 3.0
    assert result["requires_human_review"] is True
    assert result["compliance_verdict"].is_compliant is False
    assert result["compliance_verdict"].risk_rating == "HIGH_RISK"
    assert len(result["compliance_verdict"].flagged_violations) == 2

@pytest.mark.asyncio
async def test_fastapi_assess_credit_endpoint():
    """Tests the full HTTP POST lifecycle using FastAPI's ASGI test transport."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/assess-credit",
            json={
                "company_name": "Healthy FinTech Inc",
                "raw_financials": {"total_debt": 40.0, "total_equity": 100.0, "z_score": 3.2}
            }
        )

    assert response.status_code == 200
    data = response.json()
    assert data["company_name"] == "Healthy FinTech Inc"
    assert data["requires_human_review"] is False
    assert data["compliance_verdict"]["risk_rating"] == "LOW_RISK"
    assert len(data["audit_log"]) == 4  # API + RAG + Risk + Compliance logs
