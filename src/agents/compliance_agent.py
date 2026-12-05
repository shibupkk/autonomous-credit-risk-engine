# src/agents/compliance_agent.py
from langchain_openai import ChatOpenAI
from src.schemas.portfolio import RiskState, ComplianceVerdict

llm = ChatOpenAI(model="gpt-4o", temperature=0.0)
structured_compliance_llm = llm.with_structured_output(ComplianceVerdict)

async def compliance_guard_node(state: RiskState) -> dict:
    """Audits financial metrics and risk narratives against internal lending policies."""
    metrics = state.metrics
    hard_violations = []

    # 1. Hard Deterministic Policy Checks
    if metrics.altman_z_score < 1.81:
        hard_violations.append(f"Altman Z-Score ({metrics.altman_z_score}) breaches distress threshold (< 1.81).")
    if metrics.debt_to_equity > 2.5:
        hard_violations.append(f"Debt-to-Equity ({metrics.debt_to_equity}) exceeds max leverage cap (2.5).")

    # 2. LLM Policy & Hallucination Audit
    audit_prompt = (
        "You are a strict Fintech Compliance Auditor. Review the risk narrative against the source data.\n"
        f"Source Metrics: {metrics.model_dump_json()}\n"
        f"Source Context: {state.rag_context}\n"
        f"Generated Narrative: {state.risk_narrative}\n"
        f"Pre-detected Hard Violations: {hard_violations}\n"
        "Verify if the narrative contains any unverified claims, regulatory breaches, or prohibited financial advice. "
        "Include all pre-detected violations in your final verdict."
    )

    verdict: ComplianceVerdict = await structured_compliance_llm.ainvoke(audit_prompt)
    
    # Merge deterministic violations to guarantee the LLM cannot accidentally drop them
    all_violations = list(set(hard_violations + verdict.flagged_violations))
    needs_hitl = len(all_violations) > 0 or verdict.risk_rating == "HIGH_RISK"

    final_verdict = ComplianceVerdict(
        is_compliant=(len(all_violations) == 0),
        flagged_violations=all_violations,
        risk_rating="HIGH_RISK" if needs_hitl else verdict.risk_rating
    )

    return {
        "compliance_verdict": final_verdict,
        "requires_human_review": needs_hitl,
        "audit_log": state.audit_log + [f"Compliance Agent: Rating={final_verdict.risk_rating}, HITL={needs_hitl}."]
    }
