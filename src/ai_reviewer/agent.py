"""The review loop: the model may use tools to look around, then calls `submit_review`."""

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
    ToolCall,
    ToolMessage,
    ToolResult,
    ToolSpec,
    UserMessage,
)
from ai_reviewer.models import FileDiff, Finding, PullRequest, Review, Usage
from ai_reviewer.redact import redact
from ai_reviewer.tools import MAX_RESULT_CHARS, TOOL_SPECS, Toolbox, describe_errors

log = logging.getLogger(__name__)

# Includes the model's hidden reasoning, so it must be well above the size of a review.
MAX_OUTPUT_TOKENS = 16_000
MAX_ITERATIONS = 10
MAX_TOOL_CALLS = 25
MAX_REJECTED = 2  # in a row: invalid submissions or answers without any tool call
# Checked between calls: a hanging call can run longer, up to its own timeout and retries.
MAX_SECONDS = 150
LAST_TURN_SECONDS = 40  # kept back for the final submission
SUBMIT_NOW = "Budget used up. Call submit_review now with what you know; no other tool will run."
MAX_BODY_CHARS = 4_000
MAX_LISTED_FILES = 200
# Code averages 3-4 characters per token; the low end overestimates, which is the safe side.
CHARS_PER_TOKEN = 3
RESULT_TOKENS = MAX_RESULT_CHARS // CHARS_PER_TOKEN  # the largest tool result
# The tool schemas (about 3,500 characters) and a retry: the rejected answer plus the errors.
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


class SubmitFix(BaseModel):
    """A fix for one review comment."""

    explanation: str = Field(min_length=1, max_length=2000)
    replacement: str | None = None


FIX_TOOL = ToolSpec(
    name="submit_fix",
    description="Submit the fix. Call exactly once.",
    input_schema=SubmitFix.model_json_schema(),
)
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
    toolbox: Toolbox | None = None,
    not_shown: Sequence[str] = (),
) -> Review:
    """Review already redacted `files`; the result is incomplete if the model never submits.

    Without a `toolbox` the model only sees the diff. `not_shown` are paths the PR also changes but
    whose diff is left out.
    """
    started = time.monotonic()
    files = [file.model_copy(update={"path": redact(file.path)}) for file in files]
    not_shown = [redact(path) for path in not_shown]
    system = build_system_prompt(config, with_tools=toolbox is not None)
    # Every turn sends the whole conversation again, so tool results need room next to the diff.
    diff_tokens = max_input_tokens // 2 if toolbox else max_input_tokens
    prompt, omitted = build_user_prompt(
        pr,
        files,
        max_chars=diff_tokens * CHARS_PER_TOKEN - len(system) - RESERVED_CHARS,
        not_shown=not_shown,
    )
    if prompt is None:
        log.warning("the token budget (%d) is too small for any of the diff", max_input_tokens)
        return Review(
            summary="The diff does not fit into `LLM_MAX_INPUT_TOKENS`.",
            complete=False,
            omitted=omitted,
        )
    # The same list on every turn, also when the budget is used up: the history refers to it.
    tools = [*TOOL_SPECS, SUBMIT_TOOL] if toolbox else [SUBMIT_TOOL]
    messages: list[Message] = [UserMessage(text=prompt)]
    context = (len(system) + len(prompt)) // CHARS_PER_TOKEN
    usage = Usage()
    rejected = 0
    last_turn = False
    submitted: SubmitReview | None = None
    while True:
        completion = llm.complete(system, messages, tools, MAX_OUTPUT_TOKENS)
        usage.iterations += 1
        usage.input_tokens += completion.usage.input_tokens
        usage.output_tokens += completion.usage.output_tokens
        submitted, problem = _read_submission(completion)
        if submitted or last_turn:
            break
        if problem:
            log.warning("turn %d: %s", usage.iterations, problem)
            rejected += 1
            if rejected == MAX_REJECTED:
                break

        else:
            rejected = 0
        context = max(context, completion.usage.input_tokens + completion.usage.output_tokens)
        results: list[ToolResult] = []
        for call in completion.tool_calls:
            # Per call, not per turn: one turn can ask for many files.
            has_room = context + RESULT_TOKENS <= max_input_tokens
            result = _answer(call, problem, toolbox, usage, has_room=has_room)
            context += len(result.content) // CHARS_PER_TOKEN + 1
            results.append(result)
        # An empty turn (all output spent on reasoning) is not valid input for the next call.
        if completion.text or completion.tool_calls:
            messages.append(completion.message)
        if reason := _used_up(usage, time.monotonic() - started, context, max_input_tokens):
            log.info("review budget used up: %s", reason)
            last_turn = True
            problem = f"{problem}\n{SUBMIT_NOW}".strip()
        # APIs reject a turn that leaves any tool call unanswered.
        if results:
            if last_turn:
                results[-1].content += f"\n\n{SUBMIT_NOW}"
            messages.append(ToolMessage(results=results))
        else:
            messages.append(UserMessage(text=problem))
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


def explain(
    pr: PullRequest,
    files: list[FileDiff],
    llm: LLMClient,
    config: RepoConfig,
    max_input_tokens: int,
    *,
    excerpt: str = "",
    not_shown: Sequence[str] = (),
) -> str:
    """Explain the change, or the code in `excerpt`, in Markdown. All input is already redacted."""
    system = _prompt("explain.md").substitute(language=_LANGUAGES[config.review.language])
    room = max_input_tokens * CHARS_PER_TOKEN - len(system) - len(excerpt) - RESERVED_CHARS
    diff, omitted = build_user_prompt(pr, files, max_chars=room, not_shown=not_shown)
    if diff is None and not excerpt:
        return "There is nothing to explain: no readable changes fit into the model's input."
    prompt = "\n\n".join(part for part in (diff, excerpt) if part)
    completion = llm.complete(system, [UserMessage(text=prompt)], [], MAX_OUTPUT_TOKENS)
    answer = completion.text.strip() or "The model gave no answer. Please try again."
    if missing := len(omitted) + len(not_shown):
        answer += f"\n\n_Changed files I could not (fully) see: {missing}._"
    return answer


def propose_fix(
    *,
    comment: str,
    path: str,
    context: str,
    target: str,
    llm: LLMClient,
    config: RepoConfig,
) -> SubmitFix:
    """Ask for a replacement of the `target` lines. All input is already redacted."""
    system = _prompt("fix.md").substitute(language=_LANGUAGES[config.review.language])
    prompt = (
        f"# Review comment\n{comment[:MAX_BODY_CHARS]}\n\n# {path!r}\n{context}\n\n"
        f"# Replace exactly these lines\n{target}"
    )
    completion = llm.complete(system, [UserMessage(text=prompt)], [FIX_TOOL], MAX_OUTPUT_TOKENS)
    call = next((c for c in completion.tool_calls if c.name == FIX_TOOL.name), None)
    if call is None:
        text = completion.text.strip()[:2000]
        return SubmitFix(explanation=text or "The model gave no answer. Please try again.")
    try:
        return SubmitFix.model_validate_json(call.arguments)
    except ValidationError as exc:
        log.warning("invalid fix: %s", describe_errors(exc))
        return SubmitFix(explanation="The model gave no valid fix. Please try again.")


def _prompt(name: str) -> Template:
    return Template((package_files("ai_reviewer") / "prompts" / name).read_text(encoding="utf-8"))


def _answer(
    call: ToolCall, problem: str, toolbox: Toolbox | None, usage: Usage, *, has_room: bool
) -> ToolResult:
    if call.name == SUBMIT_TOOL.name:
        return ToolResult(call_id=call.id, content=problem, is_error=True)
    if toolbox is None:
        return ToolResult(call_id=call.id, content="Unknown tool.", is_error=True)
    if usage.tool_calls >= MAX_TOOL_CALLS or not has_room:
        return ToolResult(call_id=call.id, content="Not run: budget used up.", is_error=True)
    usage.tool_calls += 1
    log.info("tool %s %s", call.name, redact(call.arguments)[:200])
    return toolbox.run(call)


def _used_up(usage: Usage, elapsed: float, context: int, max_input_tokens: int) -> str | None:
    """Which budget leaves room for only one more call, if any."""
    if usage.iterations >= MAX_ITERATIONS - 1:
        return "iterations"
    if usage.tool_calls >= MAX_TOOL_CALLS:
        return "tool calls"
    if elapsed > MAX_SECONDS - LAST_TURN_SECONDS:
        return "time"
    # The next turn may add one more result of the maximum size.
    if context + RESULT_TOKENS > max_input_tokens:
        return "input tokens"
    return None


def build_system_prompt(config: RepoConfig, *, with_tools: bool = False) -> str:
    tools = _prompt("tools.md").template if with_tools else ""
    rules = "".join(f"- {rule}\n" for rule in config.rules)
    return _prompt("system.md").substitute(
        language=_LANGUAGES[config.review.language],
        strictness=_STRICTNESS[config.review.strictness],
        tools=f"\n{tools}" if tools else "",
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
    """The submitted review, or what is wrong. Neither if the model is still using tools."""
    call = next((c for c in completion.tool_calls if c.name == SUBMIT_TOOL.name), None)
    if call is None:
        if completion.tool_calls:
            return None, ""
        if completion.truncated:
            return None, "The answer was cut off. Call submit_review with fewer, shorter findings."
        return None, "You did not call submit_review. Call it now with your review."
    try:
        return SubmitReview.model_validate_json(call.arguments), ""
    except ValidationError as exc:
        return None, f"{describe_errors(exc)}. Fix it and call submit_review again."
