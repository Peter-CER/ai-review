"""Answers to `/ai explain`, `/ai fix` and `/ai help`.

Separate from `review.py`, which is about full reviews. Comments, code and PR text are untrusted
here too: they are redacted for the model, and its answer is cleaned before posting.
"""

import logging
import re

from ai_reviewer.agent import explain, propose_fix
from ai_reviewer.config import LLMConfig, RepoConfig
from ai_reviewer.github import Comment, CommentKind, GitHubClient
from ai_reviewer.llm import LLMClient, LLMError
from ai_reviewer.models import Explain, Fix, Help, PullRequest
from ai_reviewer.redact import MASK, redact
from ai_reviewer.review import (
    clean_text,
    inline_code,
    limit_files,
    redact_file,
    select_files,
    suggestion_block,
)
from ai_reviewer.tools import MAX_LINE_CHARS, number_lines

log = logging.getLogger(__name__)

CONTEXT_LINES = 60
MAX_FILE_LINES = 400
MAX_ANSWER_CHARS = 10_000

_TARGET = re.compile(r"(?P<path>.+?)(?::(?P<line>[1-9]\d{0,6}))?")


def run_command(
    action: Explain | Fix | Help,
    repo: str,
    pr: PullRequest,
    config: RepoConfig,
    gh: GitHubClient,
    llm: LLMClient,
    llm_config: LLMConfig,
) -> None:
    """Answer one command. An LLM failure becomes the answer, so the user isn't left waiting."""
    reply_to: int | None = None
    try:
        match action:
            case Help():
                answer = help_text(config.triggers.command.prefix)
            case Explain():
                reply_to = action.reply_to
                answer = _explain(action, repo, pr, config, gh, llm, llm_config)
            case Fix():
                reply_to = action.comment_id
                answer = _fix(action, repo, pr, config, gh, llm)
    except LLMError as exc:
        log.error("command failed: %s", exc)
        answer = f"Sorry, that failed: {clean_text(str(exc))}"
    if reply_to is None:
        gh.create_issue_comment(repo, pr.number, answer)
    else:
        gh.reply_to_review_comment(repo, pr.number, reply_to, answer)


def help_text(prefix: str) -> str:
    return f"""**AI review commands**

- `{prefix} review` — review this pull request
- `{prefix} explain` — explain the whole change
- `{prefix} explain path/to/file.py:42` — explain a file, or the code around a line
- `{prefix} fix` — as a reply to an inline comment: suggest a fix for it
- `{prefix} help` — this message

Only people with write access can use them."""


def _explain(
    action: Explain,
    repo: str,
    pr: PullRequest,
    config: RepoConfig,
    gh: GitHubClient,
    llm: LLMClient,
    llm_config: LLMConfig,
) -> str:
    files, _ = select_files(gh.get_files(repo, pr.number), config.ignore)
    excerpt = ""
    if action.target is not None:
        match = _TARGET.fullmatch(action.target)
        path = match["path"] if match else action.target
        lines = _read_file(repo, pr, gh, path)
        if lines is None:
            return (
                f"I can't find {inline_code(path)} in this pull request's version of the code. "
                f"Use `{config.triggers.command.prefix} explain path/to/file.py:42`."
            )
        line = int(match["line"]) if match and match["line"] else None
        if line is not None and line > len(lines):
            return f"{inline_code(path)} has only {len(lines)} lines."
        files = [file for file in files if file.path == path]
        where = f", around line {line}" if line else ""
        excerpt = f"# Explain this: {path!r}{where}\n{_excerpt(lines, line)}"
    shown, _ = limit_files([redact_file(file)[0] for file in files])
    answer = explain(
        _redacted(pr), shown, llm, config, llm_config.max_input_tokens, excerpt=excerpt
    )
    return clean_text(answer[:MAX_ANSWER_CHARS])


def _fix(
    action: Fix,
    repo: str,
    pr: PullRequest,
    config: RepoConfig,
    gh: GitHubClient,
    llm: LLMClient,
) -> str:
    root = _find_comment(gh, repo, pr.number, action.comment_id)
    if root is None or root.path is None or root.line is None or root.side == "LEFT":
        return "I can't suggest a fix here: the commented lines are no longer part of the change."
    lines = _read_file(repo, pr, gh, root.path)
    if lines is None or root.line > len(lines):
        return "I can't suggest a fix here: the commented lines no longer exist."
    # GitHub applies a suggestion in a thread to exactly the lines the thread is attached to.
    start, end = root.start_line or root.line, root.line
    if any(MASK in line for line in lines[start - 1 : end]):
        return "These lines seem to hold a secret, which I can't see. Please fix them by hand."
    if any(len(line) > MAX_LINE_CHARS for line in lines[start - 1 : end]) or end - start >= 50:
        # The model would see them cut, and its replacement would lose the rest.
        return "I can't suggest a fix here: the commented lines are too long."
    fix = propose_fix(
        comment=redact(root.body),
        path=root.path,
        context=_excerpt(lines, start, end),
        target=number_lines(lines, start, end),
        llm=llm,
        config=config,
    )
    answer = clean_text(fix.explanation)
    block = suggestion_block(fix.replacement)
    return f"{answer}\n\n{block}" if block else answer


def _find_comment(gh: GitHubClient, repo: str, number: int, comment_id: int) -> Comment | None:
    comments = gh.list_comments(repo, number)
    return next((c for c in comments if c.kind is CommentKind.REVIEW and c.id == comment_id), None)


def _read_file(repo: str, pr: PullRequest, gh: GitHubClient, path: str) -> list[str] | None:
    """The PR's version of a file with secrets masked, or None if there is no such file."""
    if any(part in {"", ".", ".."} for part in path.split("/")) or not path.isprintable():
        return None
    text = gh.get_file(repo, path, pr.head_sha)
    return None if text is None else redact(text).removesuffix("\n").split("\n")


def _excerpt(lines: list[str], start: int | None, end: int | None = None) -> str:
    if start is None:
        return number_lines(lines, 1, min(MAX_FILE_LINES, len(lines)))
    last = min(len(lines), (end or start) + CONTEXT_LINES)
    return number_lines(lines, max(1, start - CONTEXT_LINES), last)


def _redacted(pr: PullRequest) -> PullRequest:
    return pr.model_copy(update={"title": redact(pr.title), "body": redact(pr.body)})
