"""Decide what to do for a GitHub event: pure functions, no I/O.

Permission checks for commands happen later in `review.run`, because they need the API.
"""

import logging
from typing import Any

from pydantic import BaseModel, ValidationError

from ai_reviewer.config import RepoConfig
from ai_reviewer.models import Action, Explain, Fix, FullReview, Help

log = logging.getLogger(__name__)

ACTIONS_BOT = "github-actions[bot]"
AUTO_ACTIONS = frozenset({"opened", "reopened", "synchronize", "ready_for_review"})


# Only the payload fields we use. Unknown fields are ignored (pydantic's default).


class _User(BaseModel):
    login: str


class _Label(BaseModel):
    name: str


class _PullRequest(BaseModel):
    number: int
    draft: bool = False


class _Issue(BaseModel):
    number: int
    pull_request: object | None = None  # present only when the issue is a PR


class _Comment(BaseModel):
    id: int
    body: str = ""
    path: str | None = None
    line: int | None = None
    in_reply_to_id: int | None = None


class _PullRequestEvent(BaseModel):
    action: str
    sender: _User
    pull_request: _PullRequest
    requested_reviewer: _User | None = None  # absent when a team was requested
    label: _Label | None = None


class _IssueCommentEvent(BaseModel):
    action: str
    sender: _User
    issue: _Issue
    comment: _Comment


class _ReviewCommentEvent(BaseModel):
    action: str
    sender: _User
    pull_request: _PullRequest
    comment: _Comment


def decide(
    event_name: str, payload: dict[str, Any], config: RepoConfig, bot_login: str | None
) -> Action | None:
    """Map a GitHub event to the action to run, or None to do nothing."""
    try:
        match event_name:
            case "pull_request":
                event = _PullRequestEvent.model_validate(payload)
                if _is_bot(event.sender.login, bot_login):
                    return None
                return _on_pull_request(event, config, bot_login)
            case "issue_comment":
                comment_event = _IssueCommentEvent.model_validate(payload)
                if _is_bot(comment_event.sender.login, bot_login):
                    return None
                return _on_issue_comment(comment_event, config)
            case "pull_request_review_comment":
                review_event = _ReviewCommentEvent.model_validate(payload)
                if _is_bot(review_event.sender.login, bot_login):
                    return None
                return _on_review_comment(review_event, config)
            case _:
                log.info("ignoring unsupported event %s", event_name)
                return None
    except ValidationError as exc:
        log.warning("ignoring malformed %s payload: %d error(s)", event_name, exc.error_count())
        return None


def _is_bot(login: str, bot_login: str | None) -> bool:
    # Never react to our own comments or reviews, or we could loop.
    return _same_login(login, ACTIONS_BOT) or _same_login(login, bot_login)


def _same_login(a: str, b: str | None) -> bool:
    # GitHub logins are case-insensitive.
    return b is not None and a.casefold() == b.casefold()


def _on_pull_request(
    event: _PullRequestEvent, config: RepoConfig, bot_login: str | None
) -> Action | None:
    triggers = config.triggers
    pr = event.pull_request
    if event.action in AUTO_ACTIONS:
        if not triggers.auto.enabled or (pr.draft and triggers.auto.skip_drafts):
            return None
        return FullReview(pr_number=pr.number)
    if event.action == "review_requested":
        reviewer = event.requested_reviewer
        if triggers.reviewer.enabled and reviewer and _same_login(reviewer.login, bot_login):
            return FullReview(pr_number=pr.number)
        return None
    if event.action == "labeled":
        if triggers.label.enabled and event.label and event.label.name == triggers.label.name:
            return FullReview(pr_number=pr.number)
        return None
    return None


def _on_issue_comment(event: _IssueCommentEvent, config: RepoConfig) -> Action | None:
    if event.action != "created" or event.issue.pull_request is None:
        return None
    if not config.triggers.command.enabled:
        return None
    command = parse_command(event.comment.body, config.triggers.command.prefix)
    if command is None:
        return None
    pr_number = event.issue.number
    match command:
        case ("review", _):
            return FullReview(pr_number=pr_number)
        case ("explain", args):
            return Explain(pr_number=pr_number, target=args or None)
        case _:  # help, unknown verbs, and `fix` outside a review thread
            return Help(pr_number=pr_number)


def _on_review_comment(event: _ReviewCommentEvent, config: RepoConfig) -> Action | None:
    if event.action != "created" or not config.triggers.command.enabled:
        return None
    command = parse_command(event.comment.body, config.triggers.command.prefix)
    if command is None:
        return None
    pr_number = event.pull_request.number
    comment = event.comment
    match command:
        case ("review", _):
            return FullReview(pr_number=pr_number)
        case ("explain", args):
            target = args or _comment_location(comment)
            return Explain(pr_number=pr_number, target=target, reply_to=comment.id)
        # A fix needs the thread's root comment (the finding being fixed).
        case ("fix", _) if comment.in_reply_to_id is not None:
            return Fix(pr_number=pr_number, comment_id=comment.in_reply_to_id)
        case _:
            return Help(pr_number=pr_number)


def _comment_location(comment: _Comment) -> str | None:
    if comment.path is None:
        return None
    return comment.path if comment.line is None else f"{comment.path}:{comment.line}"


def parse_command(body: str, prefix: str) -> tuple[str, str] | None:
    """Parse `<prefix> <verb> [args]` from the first line of a comment.

    Returns (verb, args) with a lower-cased verb; a bare prefix gives ("help", "").
    Returns None if the comment is not a command, e.g. `/aiden` for prefix `/ai`.
    """
    lines = body.strip().splitlines()
    if not lines:
        return None
    tokens = lines[0].split(maxsplit=2)
    if not tokens or tokens[0] != prefix:
        return None
    verb = tokens[1].lower() if len(tokens) > 1 else "help"
    args = tokens[2].strip() if len(tokens) > 2 else ""
    return verb, args
