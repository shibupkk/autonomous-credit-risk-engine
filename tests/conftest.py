# tests/conftest.py
import pytest
from unittest.mock import AsyncMock, MagicMock
from src.agents.risk_agent import RiskAnalysisOutput
from src.schemas.portfolio import ComplianceVerdict

@pytest.fixture(autouse=True)
def mock_external_services(monkeypatch):
    """Automatically mocks OpenAI, Embeddings, and Qdrant for all unit tests."""
    
    # 1. Mock Embeddings & Qdrant in rag_agent.py
    mock_embeddings = AsyncMock()
    mock_embeddings.aembed_query.return_value = [0.1] * 1536
    monkeypatch.setattr("src.agents.rag_agent.embeddings", mock_embeddings)

    mock_hit = MagicMock()
    mock_hit.payload = {"text": "Mocked 10-K Filing: Company maintains $20M revolving credit facility."}
    mock_qdrant = MagicMock()
    mock_qdrant.search.return_value = [mock_hit]
    monkeypatch.setattr("src.agents.rag_agent.qdrant", mock_qdrant)

    # 2. Mock Structured LLM in risk_agent.py
    mock_risk_llm = AsyncMock()
    mock_risk_llm.ainvoke.return_value = RiskAnalysisOutput(
        executive_summary="Mocked Risk Summary: Leverage ratios evaluated against Q4 filings."
    )
    monkeypatch.setattr("src.agents.risk_agent.structured_risk_llm", mock_risk_llm)

    # 3. Mock Structured LLM in compliance_agent.py
    mock_compliance_llm = AsyncMock()
    mock_compliance_llm.ainvoke.return_value = ComplianceVerdict(
        is_compliant=True,
        flagged_violations=[],
        risk_rating="LOW_RISK"
    )
    monkeypatch.setattr("src.agents.compliance_agent.structured_compliance_llm", mock_compliance_llm)
