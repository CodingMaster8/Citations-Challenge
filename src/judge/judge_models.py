from pydantic import BaseModel, Field
from typing import List

class FactVerificationResult(BaseModel):
    """Result of fact verification."""
    fact_id: str
    fact: str
    is_accurately_cited: bool = Field(description="Whether the citations accurately support the fact")
    reasoning: str = Field(description="Explanation of why citations are accurate or inaccurate")
    missing_support: List[str] = Field(default_factory=list, description="Parts of the fact that lack proper citation support")
    excess_citations: List[int] = Field(default_factory=list, description="Citation numbers that don't actually support the fact")


class EvaluationReport(BaseModel):
    """Overall evaluation report."""
    entity_name: str
    evaluation_date: str
    total_facts: int
    accurately_cited: int
    fact_results: List[FactVerificationResult]