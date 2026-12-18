"""Shared Pydantic models: pull requests, diffs, findings, reviews and trigger actions."""

from enum import StrEnum
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Severity(StrEnum):
    """Finding severity, most severe first."""

    CRITICAL = "critical"
    MAJOR = "major"
    MINOR = "minor"
    NIT = "nit"

    @property
    def rank(self) -> int:
        """Higher is more severe; string order would sort these wrongly."""
        return _SEVERITY_RANK[self]


_SEVERITY_RANK = {Severity.CRITICAL: 3, Severity.MAJOR: 2, Severity.MINOR: 1, Severity.NIT: 0}


class Category(StrEnum):
    BUG = "bug"
    SECURITY = "security"
    PERFORMANCE = "performance"
    TESTS = "tests"
    READABILITY = "readability"
    DESIGN = "design"


class FileStatus(StrEnum):
    """File status as reported by the GitHub pull request files API."""

    ADDED = "added"
    REMOVED = "removed"
    MODIFIED = "modified"
    RENAMED = "renamed"
    COPIED = "copied"
    CHANGED = "changed"
    UNCHANGED = "unchanged"


class PullRequest(BaseModel):
    number: int
    title: str
    body: str = ""
    author: str
    draft: bool = False
    head_sha: str
    base_ref: str
    base_sha: str
    from_fork: bool = False


class FileDiff(BaseModel):
    """One changed file with its parsed patch."""

    path: str
    status: FileStatus
    previous_path: str | None = None
    additions: int = 0
    deletions: int = 0
    patch: str | None = None  # None for binary files and pure renames
    commentable_lines: frozenset[int] = frozenset()
    added_lines: frozenset[int] = frozenset()

    @property
    def changed_lines(self) -> int:
        return self.additions + self.deletions


class Finding(BaseModel):
    """One review finding; also the schema the model fills in via `submit_review`."""

    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    severity: Severity
    category: Category
    title: str = Field(min_length=1, max_length=80)
    body: str = Field(min_length=1, max_length=1200)
    suggestion: str | None = None
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_line_order(self) -> Self:
        if self.start_line > self.end_line:
            raise ValueError("start_line must be <= end_line")
        return self


class Usage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    tool_calls: int = 0
    iterations: int = 0
    duration_s: float = 0.0


class Review(BaseModel):
    """The agent's result: a summary plus findings."""

    summary: str
    findings: list[Finding] = []
    complete: bool = True
    omitted: list[str] = []  # files not (fully) shown to the model: over the token budget
    usage: Usage = Usage()


# Trigger actions (see triggers.decide).


class FullReview(BaseModel):
    pr_number: int


class Explain(BaseModel):
    pr_number: int
    target: str | None = None
    reply_to: int | None = None


class Fix(BaseModel):
    pr_number: int
    comment_id: int


class Help(BaseModel):
    pr_number: int


type Action = FullReview | Explain | Fix | Help
