# src/main.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any
from src.core.graph import app_graph
from src.schemas.portfolio import RiskState

app = FastAPI(
    title="Autonomous Credit Risk Engine",
    version="1.0.0",
    description="Multi-agent credit underwriting and compliance pipeline."
)

class CreditAssessmentRequest(BaseModel):
    company_name: str = Field(..., example="Acme FinTech Ltd")
    raw_financials: Dict[str, float] = Field(
        ...,
        example={"total_debt": 150.0, "total_equity": 50.0, "z_score": 1.45}
    )

@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "autonomous-credit-risk-engine"}

@app.post("/api/v1/assess-credit", response_model=RiskState)
async def assess_credit_risk(request: CreditAssessmentRequest):
    """Triggers the multi-agent LangGraph pipeline for a target company."""
    initial_state = {
        "company_name": request.company_name,
        "raw_financials": request.raw_financials,
        "audit_log": ["API Gateway: Initialized credit assessment workflow."]
    }

    try:
        # Execute the compiled LangGraph asynchronously
        final_state = await app_graph.ainvoke(initial_state)
        return final_state
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(e)}")
