"""Unified-diff parsing for GitHub file patches.

GitHub's per-file `patch` holds only hunks (no `---`/`+++` file headers), so every line after a
hunk header is content. Lines are tracked by hunk counts, never by prefix, because a removed line
whose text starts with `--` looks exactly like a file header.
"""

import re
from enum import StrEnum

from pydantic import BaseModel

from ai_reviewer.models import FileDiff, FileStatus

_HUNK_HEADER = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")
_NO_NEWLINE = "\\"  # "\ No newline at end of file"


class DiffParseError(ValueError):
    """The patch is not a well-formed sequence of unified-diff hunks."""


class LineKind(StrEnum):
    ADDED = "+"
    REMOVED = "-"
    CONTEXT = " "


class DiffLine(BaseModel, frozen=True):
    kind: LineKind
    old_line: int | None
    new_line: int | None
    text: str


class Hunk(BaseModel, frozen=True):
    header: str
    lines: list[DiffLine]


def parse_patch(patch: str) -> list[Hunk]:
    """Parse a GitHub file patch into hunks with old/new line numbers."""
    hunks: list[Hunk] = []
    # split("\n"), not splitlines(): code may contain form feeds or U+2028 inside a line.
    rows = [row.removesuffix("\r") for row in patch.split("\n")]
    i = 0
    while i < len(rows):
        row = rows[i]
        i += 1
        if not row or row.startswith(_NO_NEWLINE):
            continue
        match = _HUNK_HEADER.match(row)
        if match is None:
            raise DiffParseError(f"expected hunk header, got {row[:40]!r}")
        old_no, old_left = int(match[1]), int(match[2] or 1)
        new_no, new_left = int(match[3]), int(match[4] or 1)
        lines: list[DiffLine] = []
        while old_left > 0 or new_left > 0:
            if i >= len(rows):
                raise DiffParseError(f"hunk {row!r} ends early")
            body = rows[i]
            i += 1
            if body.startswith(_NO_NEWLINE):
                continue
            # Some tools strip the single space of an empty context line.
            kind, text = (LineKind.CONTEXT, "") if not body else (_line_kind(body[0]), body[1:])
            match kind:
                case LineKind.ADDED:
                    lines.append(DiffLine(kind=kind, old_line=None, new_line=new_no, text=text))
                    new_no, new_left = new_no + 1, new_left - 1
                case LineKind.REMOVED:
                    lines.append(DiffLine(kind=kind, old_line=old_no, new_line=None, text=text))
                    old_no, old_left = old_no + 1, old_left - 1
                case LineKind.CONTEXT:
                    lines.append(DiffLine(kind=kind, old_line=old_no, new_line=new_no, text=text))
                    old_no, old_left = old_no + 1, old_left - 1
                    new_no, new_left = new_no + 1, new_left - 1
            if old_left < 0 or new_left < 0:
                raise DiffParseError(f"hunk {row!r} has more lines than its header says")
        hunks.append(Hunk(header=row, lines=lines))
    return hunks


def _line_kind(prefix: str) -> LineKind:
    try:
        return LineKind(prefix)
    except ValueError:
        raise DiffParseError(f"unexpected line prefix {prefix!r}") from None


def annotate(file: FileDiff) -> FileDiff:
    """Return `file` with `commentable_lines` and `added_lines` computed from its patch.

    Raises `DiffParseError` for a malformed patch.

    Deleted files and files without a patch (binary, pure rename) have no commentable lines.
    """
    if file.patch is None or file.status is FileStatus.REMOVED:
        return file.model_copy(
            update={"commentable_lines": frozenset(), "added_lines": frozenset()}
        )
    lines = [line for hunk in parse_patch(file.patch) for line in hunk.lines]
    numbered = [(line.kind, line.new_line) for line in lines if line.new_line is not None]
    return file.model_copy(
        update={
            "commentable_lines": frozenset(n for _, n in numbered),
            "added_lines": frozenset(n for kind, n in numbered if kind is LineKind.ADDED),
        }
    )


def render_numbered(file: FileDiff) -> str:
    """Render a file's diff for the model: new-file line numbers, then the +/-/space marker.

    Removed lines have an empty number column because they cannot be commented on.
    Raises `DiffParseError` for a malformed patch.
    """
    header = f"### {_safe_path(file.path)} ({file.status}"
    if file.previous_path and file.previous_path != file.path:
        header += f", renamed from {_safe_path(file.previous_path)}"
    header += ")"
    if file.patch is None:
        return f"{header}\n(no textual diff: binary file or pure rename)"
    if file.status is FileStatus.REMOVED:
        return f"{header}\n(file deleted)"
    out = [header]
    for hunk in parse_patch(file.patch):
        out.append(hunk.header)
        for line in hunk.lines:
            number = "" if line.new_line is None else str(line.new_line)
            out.append(f"{number:>5} {line.kind.value} {line.text}".rstrip())
    return "\n".join(out)


def _safe_path(path: str) -> str:
    """Escape control characters: a crafted filename must not forge lines in the model's view."""
    return path if path.isprintable() else repr(path)
