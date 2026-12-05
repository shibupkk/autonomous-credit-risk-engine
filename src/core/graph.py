# src/core/graph.py
from langgraph.graph import StateGraph, END
from src.schemas.portfolio import RiskState
from src.agents.rag_agent import corporate_rag_node
from src.agents.risk_agent import quantitative_risk_node
from src.agents.compliance_agent import compliance_guard_node

def route_after_compliance(state: RiskState) -> str:
    """Routes high-risk or non-compliant cases to a manual review interrupt."""
    if state.requires_human_review:
        return "human_approval_gate"
    return END

workflow = StateGraph(RiskState)

# Register Agent Nodes
workflow.add_node("corporate_rag", corporate_rag_node)
workflow.add_node("quantitative_risk", quantitative_risk_node)
workflow.add_node("compliance_guard", compliance_guard_node)

# Define Execution Pipeline
workflow.set_entry_point("corporate_rag")
workflow.add_edge("corporate_rag", "quantitative_risk")
workflow.add_edge("quantitative_risk", "compliance_guard")

# Conditional Routing
workflow.add_conditional_edges(
    "compliance_guard",
    route_after_compliance,
    {
        "human_approval_gate": END,
        END: END
    }
)

app_graph = workflow.compile()
