"""Answers to `/ai explain`, `/ai fix` and `/ai help`.

Separate from `review.py`, which is about full reviews. Comments, code and PR text are untrusted
here too: they are redacted for the model, and its answer is cleaned before posting.
"""

import logging
import re

from ai_reviewer.agent import explain, propose_fix
from ai_reviewer.config import LLMConfig, RepoConfig
from ai_reviewer.github import Comment, CommentKind, GitHubClient, NotFoundError
from ai_reviewer.llm import LLMClient, LLMError
from ai_reviewer.models import Explain, Fix, PullRequest
from ai_reviewer.redact import MASK, redact
from ai_reviewer.review import (
    clean_text,
    inline_code,
    limit_files,
    redact_file,
    select_files,
    suggestion_block,
)
from ai_reviewer.tools import MAX_LINE_CHARS, MAX_RESULT_CHARS, number_lines

log = logging.getLogger(__name__)

CONTEXT_LINES = 60
MAX_FILE_LINES = 400
MAX_ANSWER_CHARS = 10_000

_TARGET = re.compile(r"(?P<path>.+?)(?::(?P<line>[1-9]\d{0,6}))?")


def run_command(
    action: Explain | Fix,
    repo: str,
    pr: PullRequest,
    config: RepoConfig,
    gh: GitHubClient,
    llm: LLMClient,
    llm_config: LLMConfig,
) -> None:
    """Answer one command. An LLM failure becomes the answer, so the user isn't left waiting."""
    reply_to = action.reply_to if isinstance(action, Explain) else action.comment_id
    try:
        match action:
            case Explain():
                answer = _explain(action, repo, pr, config, gh, llm, llm_config)
            case Fix():
                answer = _fix(action, repo, pr, config, gh, llm)
    except LLMError as exc:
        log.error("command failed: %s", exc)
        answer = f"Sorry, that failed: {clean_text(str(exc))}"
    if reply_to is not None:
        try:
            gh.reply_to_review_comment(repo, pr.number, reply_to, answer)
            return
        except NotFoundError:
            log.info("the thread's first comment is gone; answering on the pull request")
    gh.create_issue_comment(repo, pr.number, answer)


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
    # `ignore` keeps noise out of reviews; a file that someone names is wanted.
    ignore = config.ignore if action.target is None else []
    changed = gh.get_files(repo, pr.number)
    files, _ = select_files(changed, ignore)
    excerpt = note = ""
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
        changed = [file for file in changed if file.path == path]
        files = [file for file in files if file.path == path]
        where = f", around line {line}" if line else ""
        context = CONTEXT_LINES if line else MAX_FILE_LINES
        text, shown_lines = _excerpt(lines, line or 1, line or 1, context)
        excerpt = f"# Explain this: {path!r}{where}\n{shown_lines}\n{text}"
        if line is None and shown_lines:
            note = f"\n\n_I only saw {shown_lines} of this file._"
    shown, _ = limit_files([redact_file(file)[0] for file in files])
    shown_paths = {file.path for file in shown}
    answer = explain(
        _redacted(pr),
        shown,
        llm,
        config,
        llm_config.max_input_tokens,
        excerpt=excerpt,
        not_shown=[file.path for file in changed if file.path not in shown_paths],
    )
    return clean_text(answer[:MAX_ANSWER_CHARS]) + note


def _fix(
    action: Fix,
    repo: str,
    pr: PullRequest,
    config: RepoConfig,
    gh: GitHubClient,
    llm: LLMClient,
) -> str:
    root = _find_comment(gh, repo, pr.number, action.comment_id)
    if (
        root is None
        or root.path is None
        or root.line is None
        or "LEFT" in (root.side, root.start_side)
    ):
        return "I can't suggest a fix here: the commented lines are no longer part of the change."
    lines = _read_file(repo, pr, gh, root.path)
    if lines is None or root.line > len(lines):
        return "I can't suggest a fix here: the commented lines no longer exist."
    # GitHub applies a suggestion in a thread to exactly the lines the thread is attached to.
    start, end = root.start_line or root.line, root.line
    if any(MASK in line for line in lines[start - 1 : end]):
        return "These lines seem to hold a secret, which I can't see. Please fix them by hand."
    target = number_lines(lines, start, end)
    if len(target) > MAX_RESULT_CHARS or any(
        len(x) > MAX_LINE_CHARS for x in lines[start - 1 : end]
    ):
        # The model would see them cut, and its replacement would lose the rest.
        return "I can't suggest a fix here: the commented lines are too long."
    fix = propose_fix(
        comment=redact(root.body),
        path=root.path,
        context=_excerpt(lines, start, end, CONTEXT_LINES)[0],
        target=target,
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


def _excerpt(lines: list[str], start: int, end: int, context: int) -> tuple[str, str]:
    """Numbered lines around `start` to `end`, and which lines these are if not the whole file."""
    while True:
        first, last = max(1, start - context), min(len(lines), end + context)
        text = number_lines(lines, first, last)
        if len(text) <= MAX_RESULT_CHARS or context == 0:
            break
        context //= 2  # shrink around the wanted lines instead of cutting them off
    whole = first == 1 and last == len(lines)
    return text, "" if whole else f"lines {first}-{last} of {len(lines)}"


def _redacted(pr: PullRequest) -> PullRequest:
    return pr.model_copy(update={"title": redact(pr.title), "body": redact(pr.body)})
