# src/schemas/portfolio.py
from pydantic import BaseModel, Field
from typing import List, Optional

class FinancialMetrics(BaseModel):
    altman_z_score: float = Field(..., description="Calculated bankruptcy risk score")
    debt_to_equity: float = Field(..., description="Total Debt / Total Equity ratio")

class RiskState(BaseModel):
    company_name: str
    raw_financials: dict
    metrics: Optional[FinancialMetrics] = None
    risk_rating: str = Field(default="PENDING")
    requires_human_review: bool = Field(default=False)
    audit_log: List[str] = Field(default_factory=list)
