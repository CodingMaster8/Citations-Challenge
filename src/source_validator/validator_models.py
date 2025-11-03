"""Models for the source validator agent."""
from pydantic import BaseModel, Field


class SourceValidatorOutput(BaseModel):
    """Model for the output of the source validator agent."""
    sources: list[int] = Field(description="List of indices of validated sources")
    