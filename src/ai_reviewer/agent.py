"""Ask the model for a review. Diff-only for now: the single tool is `submit_review`."""

import logging
import time
from collections.abc import Sequence
from importlib.resources import files as package_files
from string import Template

from pydantic import BaseModel, Field, ValidationError

from ai_reviewer.config import Language, RepoConfig, Strictness
from ai_reviewer.diff import render_numbered
from ai_reviewer.llm import (
    Completion,
    LLMClient,
    Message,
    ToolMessage,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from ai_reviewer.models import FileDiff, Finding, PullRequest, Review, Usage

log = logging.getLogger(__name__)

# Includes the model's hidden reasoning, so it must be well above the size of a review.
MAX_OUTPUT_TOKENS = 16_000
MAX_ATTEMPTS = 2
MAX_SECONDS = 150  # no second attempt after this long
MAX_BODY_CHARS = 4_000
MAX_LISTED_FILES = 200
# Code averages 3-4 characters per token; the low end overestimates, which is the safe side.
CHARS_PER_TOKEN = 3
# The tool schema (about 1,600 characters) and a retry: the rejected answer plus the errors.
RESERVED_CHARS = 10_000
MAX_OMITTED_NOTE_CHARS = 1_000

_LANGUAGES = {Language.EN: "English", Language.SK: "Slovak", Language.CS: "Czech"}
_STRICTNESS = {
    Strictness.LOW: "low — report only critical and major problems.",
    Strictness.NORMAL: "normal — skip style, naming and anything a linter would catch.",
    Strictness.HIGH: "high — also report smaller readability and style problems.",
}


class SubmitReview(BaseModel):
    """Submit the finished review. Call exactly once."""

    summary: str = Field(min_length=1, max_length=2000)
    findings: list[Finding]


SUBMIT_TOOL = ToolSpec(
    name="submit_review",
    description="Submit the finished review. Call exactly once.",
    input_schema=SubmitReview.model_json_schema(),
)


def run_agent(
    pr: PullRequest,
    files: list[FileDiff],
    llm: LLMClient,
    config: RepoConfig,
    max_input_tokens: int,
    not_shown: Sequence[str] = (),
) -> Review:
    """Review already redacted `files`; the result is incomplete if the model never submits.

    `not_shown` are paths the PR also changes but whose diff is left out.
    """
    started = time.monotonic()
    system = build_system_prompt(config)
    prompt, omitted = build_user_prompt(
        pr,
        files,
        max_chars=max_input_tokens * CHARS_PER_TOKEN - len(system) - RESERVED_CHARS,
        not_shown=not_shown,
    )
    if prompt is None:
        log.warning("the token budget (%d) is too small for any of the diff", max_input_tokens)
        return Review(
            summary="The diff does not fit into `LLM_MAX_INPUT_TOKENS`.",
            complete=False,
            omitted=omitted,
        )
    messages: list[Message] = [UserMessage(text=prompt)]
    usage = Usage()
    submitted: SubmitReview | None = None
    while submitted is None and usage.iterations < MAX_ATTEMPTS:
        completion = llm.complete(system, messages, [SUBMIT_TOOL], MAX_OUTPUT_TOKENS)
        usage.iterations += 1
        usage.tool_calls += len(completion.tool_calls)
        usage.input_tokens += completion.usage.input_tokens
        usage.output_tokens += completion.usage.output_tokens
        submitted, problem = _read_submission(completion)
        if submitted is None:
            log.warning("attempt %d gave no valid review: %s", usage.iterations, problem)
            if time.monotonic() - started > MAX_SECONDS:
                break
            # An empty turn (all output spent on reasoning) is not valid input for the next call.
            if completion.text or completion.tool_calls:
                messages.append(completion.message)
            messages.append(_retry_message(completion, problem))
    usage.duration_s = time.monotonic() - started
    if submitted is None:
        return Review(
            summary="The model did not return a valid review.",
            complete=False,
            omitted=omitted,
            usage=usage,
        )
    return Review(
        summary=submitted.summary, findings=submitted.findings, omitted=omitted, usage=usage
    )


def build_system_prompt(config: RepoConfig) -> str:
    template = (package_files("ai_reviewer") / "prompts" / "system.md").read_text(encoding="utf-8")
    rules = "".join(f"- {rule}\n" for rule in config.rules)
    return Template(template).substitute(
        language=_LANGUAGES[config.review.language],
        strictness=_STRICTNESS[config.review.strictness],
        rules=f"\n## Team rules\n{rules}" if rules else "",
    )


def build_user_prompt(
    pr: PullRequest, files: list[FileDiff], max_chars: int, not_shown: Sequence[str] = ()
) -> tuple[str | None, list[str]]:
    """Return the prompt and the paths whose diff did not fully fit into `max_chars`.

    Small files get room first, so one generated file can't push out all the others. The prompt is
    None if no diff fits at all.
    """
    body = pr.body[:MAX_BODY_CHARS] or "(none)"
    listed = [f"- {f.path!r} ({f.status}, +{f.additions} -{f.deletions})" for f in files]
    if len(listed) > MAX_LISTED_FILES:
        listed = [*listed[:MAX_LISTED_FILES], f"- … and {len(files) - MAX_LISTED_FILES} more"]
    if not_shown:
        # Without this the model reports an ignored `uv.lock` as missing from the PR.
        note = "Also changed, diff not shown (do not report as missing): "
        listed.append((note + ", ".join(map(repr, not_shown)))[:MAX_OMITTED_NOTE_CHARS])
    head = "\n".join(
        [f"# Pull request: {pr.title}", "", body, "", "# Changed files", *listed, "", "# Diff", ""]
    )
    room = max_chars - len(head) - MAX_OMITTED_NOTE_CHARS
    views = [render_numbered(file) for file in files]
    omitted: list[str] = []
    for i in sorted(range(len(files)), key=lambda i: len(views[i])):
        if len(views[i]) + 2 > room:
            omitted.append(files[i].path)
            views[i] = _cut(views[i], room)
        if views[i]:
            room -= len(views[i]) + 2
    if not any(views):
        return None, omitted
    if omitted:
        note = "Too large to show in full, or at all: " + ", ".join(map(repr, omitted))
        views.append(note[: MAX_OMITTED_NOTE_CHARS - 2])
    return head + "\n\n".join(view for view in views if view), omitted


def _cut(view: str, room: int) -> str:
    """Keep the whole lines that fit, with a note; empty if not even a few lines would fit."""
    note = "\n[diff truncated: the rest of this file is not shown]"
    end = view.rfind("\n", 0, max(0, room - len(note) - 2))
    # Two newlines: the header and the first hunk header alone tell the model nothing.
    return view[:end] + note if end > 0 and view.count("\n", 0, end) >= 2 else ""


def _read_submission(completion: Completion) -> tuple[SubmitReview | None, str]:
    call = next((c for c in completion.tool_calls if c.name == SUBMIT_TOOL.name), None)
    if call is None:
        if completion.truncated:
            return None, "The answer was cut off. Call submit_review with fewer, shorter findings."
        return None, "You did not call submit_review. Call it now with your review."
    try:
        return SubmitReview.model_validate_json(call.arguments), ""
    except ValidationError as exc:
        errors = [
            f"{'.'.join(map(str, error['loc'])) or 'input'}: {error['msg']}"
            for error in exc.errors()[:10]
        ]
        return None, "Invalid input, fix it and call submit_review again: " + "; ".join(errors)


def _retry_message(completion: Completion, problem: str) -> Message:
    # APIs reject a turn that leaves any tool call unanswered.
    if completion.tool_calls:
        return ToolMessage(
            results=[
                ToolResult(call_id=call.id, content=problem, is_error=True)
                for call in completion.tool_calls
            ]
        )
    return UserMessage(text=problem)
