"""The target schema (same shape as llm-structured-extractor's JobPosting)."""

from typing import Literal, Optional

from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    title: str
    company: str
    location: str
    remote: Literal["onsite", "hybrid", "remote"]
    salary: Optional[str] = None
    skills: list[str] = Field(min_length=1)
