from pydantic import BaseModel, Field, EmailStr, HttpUrl
import datetime as dt
from typing import Optional


class Person(BaseModel):
    """Defines biographical data about a person"""
    name: str = Field(description="Full name of the person")
    dob: dt.date = Field(description="Date of birth")
    age: int = Field(description="Age of the person", ge=0, le=120)
    country: str = Field(description="Country of residence or origin")
    city: Optional[str] = Field(description="City of residence or origin", default=None)
    address: Optional[str] = Field(description="Physical address", default=None)
    phone: Optional[str] = Field(description="Contact phone number", default=None)
    email: Optional[EmailStr] = Field(description="Contact email address", default=None)


class Articles(BaseModel):
    """Defines a researched article about a person"""
    url: HttpUrl = Field(description="Link to the source of information")
    text: str = Field(description="Original Content of the source")


class Entity(BaseModel):
    """Defines a unique profile of an entity (person)"""
    original: Person = Field(description="Original biographical data about a person.")
    summary: str = Field(description="Summary paragraph about a person based on their original biographical data.")
    researched: list[Articles] = Field(description="List of researched articles about the person.")

class EnrichedEntity(BaseModel):
    """Defines an enriched profile of an entity (person)"""
    enriched_summary: str = Field(description="Enriched summary paragraph about a person based on their original biographical data and researched articles.")
    footnotes: Optional[list[str]] = Field(description="List of footnotes or references used in the enrichment process.", default=None)