"""Find and mask likely secrets before any text reaches the LLM.

A separate module because both `review.py` (PR text, diffs) and the agent's tools (file contents,
CI logs) need it. Masking is deliberately broader than reporting: hiding a harmless value costs
little, a false "secret committed" finding costs trust.
"""

import re

from pydantic import BaseModel

from ai_reviewer.diff import LineKind, parse_patch

MASK = "[REDACTED]"
# Untrusted input: the patterns are written to be linear, this bounds the damage if one is not.
MAX_LINE_CHARS = 5_000

_KEY_BEGIN = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
_KEY_END = re.compile(r"-----END [A-Z0-9 ]*PRIVATE KEY(?: BLOCK)?-----")
# Base64 right after the marker, or alone (perhaps quoted) on a following line. Anything else is
# code that merely mentions the marker.
_KEY_INLINE = re.compile(r"(?:\\n|\s)*[A-Za-z0-9+/=]{16,}")
_KEY_LINE = re.compile(r"^\s*[\"']?[A-Za-z0-9+/=]{16,}+(?:\\n)?[\"']?[\s,+)\\]*+$")
_ARMOR_HEADER = re.compile(r"^\s*(?:[A-Z][A-Za-z-]*: .*)?$")  # or the blank line after headers

_TOKENS = {
    "AWS access key": re.compile(r"(?<![A-Za-z0-9])(?:AKIA|ASIA)[A-Z0-9]{16}\b"),
    "GitHub token": re.compile(
        r"(?<![A-Za-z0-9])(?:gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})"
    ),
}

_NAME = r"(?:password|passwd|api[_-]?key|secret(?:[_-]?key)?|access[_-]?key|auth[_-]?token)"
_VALUE = r"([^\s\"'()\[\]{}<>;,]{8,})"
_COMMENT = r"(\s+#.*)?\s*$"
# password = "v", "api_key": 'v', password := "v", password => "v", password: string = "v", b"v"
_QUOTED = re.compile(
    rf"(?i)({_NAME}[\"']?\s*(?::\s*[\w.\[\]|][\w.\[\]| ]*=|:=|=>|[:=])\s*[a-z]{{0,2}})"
    r"([\"'`])((?:(?!\2)[^\\]|\\.){6,}?)\2"
)
_UNQUOTED = [
    # UPPER_CASE=v in .env, compose and Dockerfiles; a lower-case name only at the start of a line,
    # otherwise the keyword argument `api_key=settings.key` would match.
    re.compile(
        rf"^(\s*+(?:(?:- |ENV |export )\s*+)?[A-Z0-9_]*{_NAME.upper().replace('[_-]', '_')}=)"
        rf"(?!\$){_VALUE}{_COMMENT}"
    ),
    re.compile(rf"^(\w*{_NAME}=)(?!\$){_VALUE}{_COMMENT}"),
    # YAML. The value needs a digit, or type annotations such as `password: SecretStr` would match.
    re.compile(rf"(?i)^(\s*(?:- )?[\w.-]*{_NAME}:\s+)(?!\$)(?=\S*\d){_VALUE}{_COMMENT}"),
]
# Anywhere in a log line: `+ export API_KEY=v`, `docker run -e API_KEY=v`, `Authorization: Bearer v`
_IN_LOG = re.compile(rf"(?i)({_NAME}=|\bBearer )[^\s\"']{{8,}}")
_PLACEHOLDER = re.compile(
    r"(?i)change.?me|example|placeholder|dummy|your[_-]|x{4,}|\*{3,}|\.\.\.|<|\$\{|\{|\s"
)
_WORDS = re.compile(r"[^\W\d]+(?:[_.-][^\W\d]+)*")  # "api_key", "Passwort": a label, not a secret
_DOTTED_NAME = re.compile(r"[A-Za-z_]\w*(?:\.\w+)+")


class Secret(BaseModel, frozen=True):
    """A likely secret in an added line. Never holds the value."""

    line: int
    kind: str
    confidence: float


def redact(text: str) -> str:
    """Mask secrets in plain text, keeping the number of lines."""
    masked, _ = _scan(text.split("\n"))
    return "\n".join(masked)


def redact_log(text: str) -> str:
    """Like `redact`, plus secrets in the middle of a line, such as in echoed commands."""
    return _IN_LOG.sub(rf"\1{MASK}", redact(text))


def redact_patch(patch: str) -> tuple[str, list[Secret]]:
    """Mask secrets in a file patch and list those on added lines.

    The old and new versions are scanned separately: in a replaced key, the removed END line would
    otherwise end the block before the new key's lines. Raises `DiffParseError` if malformed.
    """
    out: list[str] = []
    secrets: list[Secret] = []
    for hunk in parse_patch(patch):
        # Git repeats a preceding line after the second @@; it may be where a key begins.
        cut = hunk.header.index("@@", 2) + 2
        context = hunk.header[cut:]
        masked = [line.text for line in hunk.lines]
        header = context
        for hidden in (LineKind.ADDED, LineKind.REMOVED):
            rows = [i for i, line in enumerate(hunk.lines) if line.kind is not hidden]
            texts, kinds = _scan([context, *(hunk.lines[i].text for i in rows)])
            if texts[0] != context:
                header = " " + MASK
            in_reported_key = False
            for i, text, kind in zip(rows, texts[1:], kinds[1:], strict=True):
                line = hunk.lines[i]
                if text != line.text:
                    masked[i] = text
                if kind != _PRIVATE_KEY:
                    in_reported_key = False
                if line.kind is LineKind.ADDED and line.new_line and kind and not in_reported_key:
                    confidence = 0.7 if kind == _CREDENTIAL else 1.0
                    secrets.append(Secret(line=line.new_line, kind=kind, confidence=confidence))
                    in_reported_key = kind == _PRIVATE_KEY
        out.append(hunk.header[:cut] + header)
        out += [f"{line.kind}{text}" for line, text in zip(hunk.lines, masked, strict=True)]
    return "\n".join(out), secrets


_PRIVATE_KEY = "private key"
_CREDENTIAL = "hard-coded credential"


def _scan(lines: list[str]) -> tuple[list[str], list[str | None]]:
    """Return the masked lines and, per line, the kind of secret worth reporting."""
    masked: list[str] = []
    kinds: list[str | None] = []
    in_key = False
    lines = [x if len(x) <= MAX_LINE_CHARS else x[:MAX_LINE_CHARS] + "…" for x in lines]
    for i, line in enumerate(lines):
        ends = _KEY_END.search(line) is not None
        if in_key or _starts_key(lines, i):
            in_key = not ends
            masked.append(MASK)
            kinds.append(_PRIVATE_KEY)
            continue
        if ends:
            # The start of this key lies above the visible part of the file.
            for j in range(i - 1, -1, -1):
                if not _KEY_LINE.match(lines[j]):
                    break
                masked[j], kinds[j] = MASK, _PRIVATE_KEY
        masked.append(_mask_values(line))
        kinds.append(_find_kind(line))
    return masked, kinds


def _starts_key(lines: list[str], index: int) -> bool:
    match = _KEY_BEGIN.search(lines[index])
    if match is None:
        return False
    if _KEY_INLINE.match(lines[index], match.end()):
        return True
    for line in lines[index + 1 : index + 7]:
        if _KEY_LINE.match(line):
            return True
        if not _ARMOR_HEADER.match(line):
            return False
    return False


def _mask_values(line: str) -> str:
    for token in _TOKENS.values():
        line = token.sub(MASK, line)
    line = _QUOTED.sub(rf"\1\2{MASK}\2", line)
    for pattern in _UNQUOTED:
        line = pattern.sub(rf"\1{MASK}\3", line)
    return line


def _find_kind(line: str) -> str | None:
    for kind, token in _TOKENS.items():
        if token.search(line):
            return kind
    values = [match[3] for match in _QUOTED.finditer(line)]
    for pattern in _UNQUOTED:
        match = pattern.match(line)
        if match and not _DOTTED_NAME.fullmatch(match[2]):
            values.append(match[2])
    real = [v for v in values if not _PLACEHOLDER.search(v) and not _WORDS.fullmatch(v)]
    return _CREDENTIAL if real else None
