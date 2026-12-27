"""Data contract for a raw GitHub Archive event.

Every record coming off Kafka is checked against `RawGitHubEvent`. Anything that
fails goes to the dead-letter queue instead of the Bronze layer.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Model(BaseModel):
    # GH Archive objects carry many extra fields (urls, avatars...) we don't need here.
    model_config = ConfigDict(extra="ignore")


class Actor(_Model):
    id: int
    login: str = Field(min_length=1)


class Repo(_Model):
    id: int
    name: str = Field(pattern=r"^[^/\s]+/[^/\s]+$")  # "owner/repo"


class Org(_Model):
    id: int
    login: str


class RawGitHubEvent(_Model):
    id: str = Field(pattern=r"^\d+$")  # GH Archive ids are numeric strings
    type: str = Field(pattern=r"^[A-Za-z]+Event$")  # e.g. IssuesEvent, PushEvent
    actor: Actor
    repo: Repo
    payload: dict[str, Any]
    public: bool = True
    created_at: datetime
    org: Org | None = None

    @field_validator("created_at")
    @classmethod
    def _must_be_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("timestamp must include a timezone (GH Archive uses UTC 'Z')")
        return value.astimezone(UTC)
