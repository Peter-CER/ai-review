from typing import Any

import pytest

from ai_reviewer.config import RepoConfig, load_repo_config
from ai_reviewer.models import Action, Explain, Fix, FullReview, Help
from ai_reviewer.triggers import decide, parse_command

BOT = "review-bot"
USER = "alice"
PR = 7

ALL_ON = load_repo_config("triggers:\n  auto: { enabled: true }\n  label: { enabled: true }\n")[0]
ALL_OFF = load_repo_config(
    "triggers:\n"
    "  auto: { enabled: false }\n  reviewer: { enabled: false }\n"
    "  command: { enabled: false }\n  label: { enabled: false }\n"
)[0]
DEFAULTS = RepoConfig()
DRAFTS_ALLOWED = load_repo_config("triggers:\n  auto: { enabled: true, skip_drafts: false }\n")[0]
CUSTOM_PREFIX = load_repo_config("triggers:\n  command: { prefix: '/bot' }\n")[0]


def pr_event(
    action: str, *, sender: str = USER, draft: bool = False, **extra: Any
) -> dict[str, Any]:
    return {
        "action": action,
        "sender": {"login": sender},
        "pull_request": {"number": PR, "draft": draft},
    } | extra


def issue_comment(
    body: str, *, sender: str = USER, action: str = "created", on_pr: bool = True
) -> dict[str, Any]:
    issue: dict[str, Any] = {"number": PR}
    if on_pr:
        issue["pull_request"] = {"url": "https://api.github.com/repos/o/r/pulls/7"}
    return {
        "action": action,
        "sender": {"login": sender},
        "issue": issue,
        "comment": {"id": 100, "body": body},
    }


def review_comment(
    body: str,
    *,
    sender: str = USER,
    action: str = "created",
    reply_to: int | None = 50,
    side: str = "RIGHT",
) -> dict[str, Any]:
    return {
        "action": action,
        "sender": {"login": sender},
        "pull_request": {"number": PR, "draft": False},
        "comment": {
            "id": 200,
            "body": body,
            "path": "app/db.py",
            "line": 14,
            "side": side,
            "in_reply_to_id": reply_to,
        },
    }


CASES: list[tuple[str, str, dict[str, Any], RepoConfig, Action | None]] = [
    # --- auto mode
    *[
        (f"auto {a}", "pull_request", pr_event(a), ALL_ON, FullReview(pr_number=PR))
        for a in ("opened", "reopened", "synchronize", "ready_for_review")
    ],
    ("auto off by default", "pull_request", pr_event("opened"), DEFAULTS, None),
    ("auto skips drafts", "pull_request", pr_event("opened", draft=True), ALL_ON, None),
    (
        "auto reviews drafts when allowed",
        "pull_request",
        pr_event("synchronize", draft=True),
        DRAFTS_ALLOWED,
        FullReview(pr_number=PR),
    ),
    ("closed is ignored", "pull_request", pr_event("closed"), ALL_ON, None),
    ("edited is ignored", "pull_request", pr_event("edited"), ALL_ON, None),
    # --- reviewer mode
    (
        "bot requested as reviewer",
        "pull_request",
        pr_event("review_requested", requested_reviewer={"login": BOT}),
        DEFAULTS,
        FullReview(pr_number=PR),
    ),
    (
        "draft PR still reviewed when bot is requested",
        "pull_request",
        pr_event("review_requested", draft=True, requested_reviewer={"login": BOT}),
        DEFAULTS,
        FullReview(pr_number=PR),
    ),
    (
        "someone else requested",
        "pull_request",
        pr_event("review_requested", requested_reviewer={"login": "bob"}),
        DEFAULTS,
        None,
    ),
    (
        "team requested",
        "pull_request",
        pr_event("review_requested", requested_team={"slug": "core"}),
        DEFAULTS,
        None,
    ),
    (
        "reviewer mode disabled",
        "pull_request",
        pr_event("review_requested", requested_reviewer={"login": BOT}),
        ALL_OFF,
        None,
    ),
    # --- label mode
    (
        "matching label",
        "pull_request",
        pr_event("labeled", label={"name": "ai-review"}),
        ALL_ON,
        FullReview(pr_number=PR),
    ),
    (
        "other label",
        "pull_request",
        pr_event("labeled", label={"name": "bug"}),
        ALL_ON,
        None,
    ),
    (
        "label mode off by default",
        "pull_request",
        pr_event("labeled", label={"name": "ai-review"}),
        DEFAULTS,
        None,
    ),
    # --- commands in PR conversation
    (
        "/ai review",
        "issue_comment",
        issue_comment("/ai review"),
        DEFAULTS,
        FullReview(pr_number=PR),
    ),
    (
        "/ai explain with target",
        "issue_comment",
        issue_comment("/ai explain app/db.py:14"),
        DEFAULTS,
        Explain(pr_number=PR, target="app/db.py:14"),
    ),
    (
        "/ai explain without target",
        "issue_comment",
        issue_comment("/ai explain"),
        DEFAULTS,
        Explain(pr_number=PR),
    ),
    ("/ai help", "issue_comment", issue_comment("/ai help"), DEFAULTS, Help(pr_number=PR)),
    ("bare prefix", "issue_comment", issue_comment("/ai"), DEFAULTS, Help(pr_number=PR)),
    ("unknown verb", "issue_comment", issue_comment("/ai dance"), DEFAULTS, Help(pr_number=PR)),
    (
        "/ai fix outside a review thread",
        "issue_comment",
        issue_comment("/ai fix"),
        DEFAULTS,
        Help(pr_number=PR),
    ),
    (
        "verb is case-insensitive, leading whitespace ok",
        "issue_comment",
        issue_comment("  /ai REVIEW\nplease"),
        DEFAULTS,
        FullReview(pr_number=PR),
    ),
    ("not a command", "issue_comment", issue_comment("LGTM /ai review"), DEFAULTS, None),
    ("prefix needs a word boundary", "issue_comment", issue_comment("/aiden"), DEFAULTS, None),
    (
        "comment on a plain issue",
        "issue_comment",
        issue_comment("/ai review", on_pr=False),
        DEFAULTS,
        None,
    ),
    (
        "edited comment",
        "issue_comment",
        issue_comment("/ai review", action="edited"),
        DEFAULTS,
        None,
    ),
    ("command mode disabled", "issue_comment", issue_comment("/ai review"), ALL_OFF, None),
    (
        "custom prefix",
        "issue_comment",
        issue_comment("/bot review"),
        CUSTOM_PREFIX,
        FullReview(pr_number=PR),
    ),
    (
        "default prefix with custom config",
        "issue_comment",
        issue_comment("/ai review"),
        CUSTOM_PREFIX,
        None,
    ),
    # --- commands in review threads
    (
        "/ai fix as a thread reply",
        "pull_request_review_comment",
        review_comment("/ai fix"),
        DEFAULTS,
        Fix(pr_number=PR, comment_id=50),
    ),
    (
        "/ai fix as a new thread",
        "pull_request_review_comment",
        review_comment("/ai fix", reply_to=None),
        DEFAULTS,
        Help(pr_number=PR),
    ),
    (
        "/ai explain in a thread defaults to the comment location",
        "pull_request_review_comment",
        review_comment("/ai explain"),
        DEFAULTS,
        Explain(pr_number=PR, target="app/db.py:14", reply_to=50),
    ),
    (
        "/ai explain in a thread with explicit target",
        "pull_request_review_comment",
        review_comment("/ai explain other.py"),
        DEFAULTS,
        Explain(pr_number=PR, target="other.py", reply_to=50),
    ),
    (
        "/ai explain on a deleted line",
        "pull_request_review_comment",
        review_comment("/ai explain", side="LEFT"),
        DEFAULTS,
        Explain(pr_number=PR, target="app/db.py", reply_to=50),
    ),
    (
        "edited review comment",
        "pull_request_review_comment",
        review_comment("/ai fix", action="edited"),
        DEFAULTS,
        None,
    ),
    # --- loop protection
    *[
        (f"ignore {who} on {name}", name, payload, ALL_ON, None)
        for who in (BOT, "github-actions[bot]")
        for name, payload in [
            ("pull_request", pr_event("opened", sender=who)),
            ("issue_comment", issue_comment("/ai review", sender=who)),
            ("pull_request_review_comment", review_comment("/ai fix", sender=who)),
        ]
    ],
    # --- unsupported / malformed
    ("unsupported event", "push", {"ref": "refs/heads/main"}, ALL_ON, None),
    ("malformed payload", "pull_request", {"action": "opened"}, ALL_ON, None),
]


@pytest.mark.parametrize(
    ("event_name", "payload", "config", "expected"),
    [case[1:] for case in CASES],
    ids=[case[0] for case in CASES],
)
def test_decide(
    event_name: str, payload: dict[str, Any], config: RepoConfig, expected: Action | None
) -> None:
    assert decide(event_name, payload, config, BOT) == expected


def test_reviewer_mode_needs_known_bot_login() -> None:
    payload = pr_event("review_requested", requested_reviewer={"login": BOT})
    assert decide("pull_request", payload, DEFAULTS, None) is None


@pytest.mark.parametrize("sender", ["Review-Bot", "GitHub-Actions[bot]"])
def test_bot_logins_compare_case_insensitively(sender: str) -> None:
    assert (
        decide("issue_comment", issue_comment("/ai review", sender=sender), DEFAULTS, BOT) is None
    )


def test_reviewer_login_compares_case_insensitively() -> None:
    payload = pr_event("review_requested", requested_reviewer={"login": "REVIEW-BOT"})
    assert decide("pull_request", payload, DEFAULTS, BOT) == FullReview(pr_number=PR)


def test_actions_bot_ignored_without_bot_login() -> None:
    payload = issue_comment("/ai review", sender="github-actions[bot]")
    assert decide("issue_comment", payload, DEFAULTS, None) is None


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ("/ai review", ("review", "")),
        ("/ai explain  src/a.py:3 ", ("explain", "src/a.py:3")),
        ("/ai", ("help", "")),
        ("\n\n/ai help\nmore text", ("help", "")),
        ("/ai\tFix", ("fix", "")),
        ("", None),
        ("/aiexplain", None),
        ("please /ai review", None),
    ],
)
def test_parse_command(body: str, expected: tuple[str, str] | None) -> None:
    assert parse_command(body, "/ai") == expected
