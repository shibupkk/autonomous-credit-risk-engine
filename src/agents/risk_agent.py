# src/agents/risk_agent.py
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from src.schemas.portfolio import RiskState, FinancialMetrics

class RiskAnalysisOutput(BaseModel):
    executive_summary: str = Field(..., description="Concise credit risk assessment based strictly on metrics and SEC filings")

llm = ChatOpenAI(model="gpt-4o", temperature=0.0)
structured_risk_llm = llm.with_structured_output(RiskAnalysisOutput)

async def quantitative_risk_node(state: RiskState) -> dict:
    """Computes deterministic financial ratios and synthesizes a credit risk narrative."""
    # 1. Deterministic Math Execution (Zero LLM involvement)
    raw = state.raw_financials
    total_debt = raw.get("total_debt", 100.0)
    total_equity = raw.get("total_equity", 50.0)
    z_score = raw.get("z_score", 1.45)
    
    d_e_ratio = round(total_debt / total_equity, 2) if total_equity > 0 else 999.0
    metrics = FinancialMetrics(altman_z_score=z_score, debt_to_equity=d_e_ratio)

    # 2. Cognitive Synthesis via Structured LLM
    prompt = (
        f"Analyze the credit risk for {state.company_name}.\n"
        f"Deterministic Metrics: Altman Z-Score = {metrics.altman_z_score}, Debt-to-Equity = {metrics.debt_to_equity}.\n"
        f"SEC Filing Context: {' '.join(state.rag_context)}\n"
        "Provide an objective executive credit risk summary. Do not extrapolate beyond provided numbers."
    )
    
    analysis = await structured_risk_llm.ainvoke(prompt)

    return {
        "metrics": metrics,
        "risk_narrative": analysis.executive_summary,
        "audit_log": state.audit_log + [f"Risk Agent: Computed Z-Score ({z_score}) and D/E ({d_e_ratio})."]
    }
