import pytest
from pydantic import ValidationError

from ai_reviewer.models import Category, Finding, Severity


def _finding(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "path": "app/db.py",
        "start_line": 10,
        "end_line": 12,
        "severity": "major",
        "category": "bug",
        "title": "Off-by-one in loop",
        "body": "The loop skips the last element.",
        "confidence": 0.8,
    }
    return base | overrides


def test_valid_finding() -> None:
    finding = Finding.model_validate(_finding())
    assert finding.severity is Severity.MAJOR
    assert finding.category is Category.BUG
    assert finding.suggestion is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"start_line": 13},
        {"start_line": 0},
        {"title": "x" * 81},
        {"title": ""},
        {"body": "x" * 1201},
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"severity": "blocker"},
        {"category": "style"},
        {"unexpected": 1},
    ],
)
def test_invalid_finding(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        Finding.model_validate(_finding(**overrides))


def test_severity_rank_orders_most_severe_first() -> None:
    ordered = sorted(Severity, key=lambda s: s.rank, reverse=True)
    assert ordered == [Severity.CRITICAL, Severity.MAJOR, Severity.MINOR, Severity.NIT]
