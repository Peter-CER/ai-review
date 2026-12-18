"""Read-only tools that let the model look around the PR's code.

Everything here is untrusted: the repository content, and the arguments chosen by a model that has
read it. Paths can't leave the workspace, nothing is executed, and secrets are masked in whole files
before any part is shown (a key is only recognisable together with its BEGIN and END lines).
"""

import json
import logging
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_reviewer import search_worker
from ai_reviewer.github import GitHubError
from ai_reviewer.llm import ToolCall, ToolResult, ToolSpec
from ai_reviewer.redact import redact, redact_log

log = logging.getLogger(__name__)

MAX_READ_LINES = 400
MAX_MATCHES = 50
CONTEXT_LINES = 2
MAX_LINE_CHARS = 400  # minified code
MAX_RESULT_CHARS = 20_000
MAX_TEST_FILES = 50
SEARCH_TIMEOUT_S = 10.0

TEST_PATH = re.compile(
    r"(?:^|/)(?:[Tt]ests?|__tests__|fixtures)/|(?:^|/)test_|_test\.|Tests?\.\w+$|\.(?:test|spec)\."
)
_LOG_NOISE = re.compile(r"(?m)^\d{4}-\d\d-\d\dT[\d:.]+Z |\x1b\[[\d;]*[A-Za-z]")


class ToolError(Exception):
    """The tool call failed; the message is for the model."""


class _Input(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ReadFile(_Input):
    path: str = Field(description="Path relative to the repository root.")
    start: int = Field(default=1, ge=1, description="First line.")
    end: int | None = Field(default=None, ge=1, description="Last line, inclusive.")


class Search(_Input):
    pattern: str = Field(
        min_length=1, max_length=200, description="Python regular expression, matched per line."
    )
    glob: str | None = Field(default=None, description="Only these files, e.g. `src/**/*.py`.")


class FindTests(_Input):
    path: str = Field(description="Source file whose tests you want.")


class GetCiLog(_Input):
    pass


class Toolbox:
    """The tools for one review, bound to the extracted repository and the PR's CI log."""

    def __init__(self, root: Path, fetch_ci_log: Callable[[], str | None]) -> None:
        self._root = root.resolve()
        self._fetch_ci_log = fetch_ci_log
        self._files: dict[str, list[str]] = {}  # redacted lines by path

    def run(self, call: ToolCall) -> ToolResult:
        """Run one tool call. Failures become error results, so the model can correct itself."""
        is_error = True
        try:
            content = self._dispatch(call)
            is_error = False
        except ValidationError as exc:
            content = describe_errors(exc)
        except ToolError as exc:
            content = str(exc)
        # File names that are not UTF-8 hold lone surrogates, which can't be sent as JSON.
        content = content.encode("utf-8", "backslashreplace").decode()
        return ToolResult(call_id=call.id, content=content, is_error=is_error)

    def _dispatch(self, call: ToolCall) -> str:
        arguments = call.arguments or "{}"
        match call.name:
            case "read_file":
                return self.read_file(ReadFile.model_validate_json(arguments))
            case "search":
                return self.search(Search.model_validate_json(arguments))
            case "find_tests":
                return self.find_tests(FindTests.model_validate_json(arguments))
            case "get_ci_log":
                GetCiLog.model_validate_json(arguments)
                return self.get_ci_log()
            case _:
                raise ToolError("Unknown tool.")

    def read_file(self, args: ReadFile) -> str:
        lines = self._lines(args.path)
        if not lines:
            return "(empty file)"
        if args.start > len(lines):
            raise ToolError(f"The file has only {len(lines)} lines.")
        if args.end is not None and args.end < args.start:
            raise ToolError("`end` must not be smaller than `start`.")
        last = min(args.end or len(lines), len(lines), args.start + MAX_READ_LINES - 1)
        out: list[str] = []
        size = 0
        for number in range(args.start, last + 1):
            row = _row(number, lines[number - 1])
            size += len(row) + 1
            if size > MAX_RESULT_CHARS:
                last = number - 1
                break
            out.append(row)
        if last < min(args.end or len(lines), len(lines)):
            out.append(f"[cut: the file has {len(lines)} lines; continue with start={last + 1}]")
        return "\n".join(out)

    def search(self, args: Search) -> str:
        if args.glob and "{" in args.glob:
            raise ToolError("Globs with braces are not supported; search once per file type.")
        try:
            re.compile(args.pattern)
        except (re.error, RecursionError, OverflowError) as exc:
            raise ToolError(f"Invalid regular expression: {exc}") from exc
        hits = self._find(args)
        if not hits:
            return "No matches."
        by_path: dict[str, list[int]] = {}
        for path, number in hits:
            by_path.setdefault(path, []).append(number)
        blocks = [
            f"{redact(path)}\n{self._excerpt(path, numbers)}" for path, numbers in by_path.items()
        ]
        note = f"\n[only the first {MAX_MATCHES} matches]" if len(hits) == MAX_MATCHES else ""
        return _cut("\n\n".join(blocks)) + note

    def find_tests(self, args: FindTests) -> str:
        stem = PurePosixPath(args.path).stem.lower()
        if not stem:
            raise ToolError("`path` must name a file.")
        found = [
            path
            for path in search_worker.iter_files(self._root)
            if TEST_PATH.search(path) and stem in PurePosixPath(path).name.lower()
        ]
        if not found:
            return "No test files with a matching name. Tests may still exist under another name."
        more = len(found) - MAX_TEST_FILES
        listed = _cut("\n".join(redact(path) for path in found[:MAX_TEST_FILES]))
        return listed + (f"\n[and {more} more]" if more > 0 else "")

    def get_ci_log(self) -> str:
        try:
            text = self._fetch_ci_log()
        except GitHubError as exc:
            log.warning("cannot read the CI log: %s", exc)
            raise ToolError("The CI log is not available.") from exc
        if text is None:
            return "No failed CI job right now. CI may still be running: this is not a pass."
        # Timestamps cost tokens and hide `NAME=value` secrets from the line-based patterns.
        return redact_log(_LOG_NOISE.sub("", text))[-MAX_RESULT_CHARS:]

    def _lines(self, path: str) -> list[str]:
        """The file's lines with secrets masked. Raises `ToolError` outside the workspace."""
        if path not in self._files:
            try:
                target = (self._root / path).resolve()
                inside = target.is_relative_to(self._root) and target.is_file()
                lines = search_worker.read_lines(target) if inside else None
            except (OSError, ValueError) as exc:  # name too long, NUL byte, symlink loop
                raise ToolError("Invalid path.") from exc
            if not inside:
                raise ToolError("No such file in the repository.")
            if lines is None:
                raise ToolError("The file is binary or too large.")
            self._files[path] = redact("\n".join(lines)).split("\n") if lines else []
        return self._files[path]

    def _find(self, args: Search) -> list[tuple[str, int]]:
        request = args.model_dump() | {"root": str(self._root), "limit": MAX_MATCHES}
        try:
            # -I and a path outside the workspace: repository files must not be importable.
            done = subprocess.run(
                [sys.executable, "-I", search_worker.__file__],
                input=json.dumps(request),
                capture_output=True,
                text=True,
                timeout=SEARCH_TIMEOUT_S,
                check=True,
            )
        except subprocess.TimeoutExpired as exc:
            raise ToolError("The search took too long. Use a simpler pattern or a glob.") from exc
        except subprocess.CalledProcessError as exc:
            log.warning("search failed: %s", exc.stderr[-500:])
            raise ToolError("The search failed.") from exc
        return [(path, number) for path, number in json.loads(done.stdout)]

    def _excerpt(self, path: str, numbers: list[int]) -> str:
        lines = self._lines(path)
        shown = sorted(
            {
                n
                for hit in numbers
                for n in range(hit - CONTEXT_LINES, hit + CONTEXT_LINES + 1)
                if 1 <= n <= len(lines)
            }
        )
        out: list[str] = []
        for i, number in enumerate(shown):
            if i and number != shown[i - 1] + 1:
                out.append("  ...")
            out.append(_row(number, lines[number - 1]))
        return "\n".join(out)


TOOL_SPECS = [
    ToolSpec(name=name, description=description, input_schema=model.model_json_schema())
    for name, description, model in (
        (
            "read_file",
            f"Read a file as it is after this change, at most {MAX_READ_LINES} lines per call.",
            ReadFile,
        ),
        (
            "search",
            f"Search the repository; returns at most {MAX_MATCHES} matches with context.",
            Search,
        ),
        ("find_tests", "List test files that seem to belong to a source file.", FindTests),
        ("get_ci_log", "Last lines of this change's failed CI job, if there is one.", GetCiLog),
    )
]


def number_lines(lines: list[str], start: int, end: int) -> str:
    """Lines `start` to `end`, numbered as in `read_file`."""
    return _cut("\n".join(_row(n, lines[n - 1]) for n in range(start, end + 1)))


def describe_errors(exc: ValidationError) -> str:
    """Validation errors as one line for the model."""
    errors = [
        f"{'.'.join(map(str, error['loc'])) or 'input'}: {error['msg']}"
        for error in exc.errors()[:10]
    ]
    return "Invalid input: " + "; ".join(errors)


def _row(number: int, line: str) -> str:
    return f"{number:>5} {line[:MAX_LINE_CHARS]}" + ("…" if len(line) > MAX_LINE_CHARS else "")


def _cut(text: str) -> str:
    if len(text) <= MAX_RESULT_CHARS:
        return text
    return text[:MAX_RESULT_CHARS] + "\n[cut: too long]"
