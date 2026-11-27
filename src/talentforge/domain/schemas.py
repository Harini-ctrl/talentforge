"""Pydantic domain models: the API contract and the scorecard structure."""

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, EmailStr, Field, field_validator


class RequirementKind(StrEnum):
    MUST_HAVE = "must_have"
    NICE_TO_HAVE = "nice_to_have"


class Requirement(BaseModel):
    """One thing the role needs, with how much it matters."""

    name: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=1000)
    kind: RequirementKind = RequirementKind.MUST_HAVE
    weight: float = Field(default=1.0, gt=0, le=10)


class Scorecard(BaseModel):
    """The structured rubric every candidate is scored against."""

    requirements: list[Requirement] = Field(default_factory=list)

    @field_validator("requirements")
    @classmethod
    def names_must_be_unique(cls, value: list[Requirement]) -> list[Requirement]:
        names = [r.name.strip().lower() for r in value]
        if len(names) != len(set(names)):
            raise ValueError("requirement names must be unique")
        return value


class JobCreate(BaseModel):
    title: str = Field(min_length=1, max_length=200)
    description: str = Field(min_length=1)
    scorecard: Scorecard = Field(default_factory=Scorecard)


class JobRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    title: str
    description: str
    scorecard: Scorecard
    created_at: datetime


class CandidateStatus(StrEnum):
    NEW = "new"
    SCREENED = "screened"
    SHORTLISTED = "shortlisted"
    REJECTED = "rejected"
    INTERVIEW_INVITED = "interview_invited"


class CandidateCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    email: EmailStr | None = None
    phone: str | None = Field(default=None, max_length=50)
    resume_text: str = Field(min_length=1)
    github_username: str | None = Field(default=None, max_length=100)


class CandidateRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    job_id: str
    name: str
    email: str | None
    phone: str | None
    github_username: str | None
    status: CandidateStatus
    created_at: datetime
