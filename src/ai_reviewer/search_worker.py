"""Regex search over a directory, run as a separate process by `tools.Toolbox`.

The pattern comes from the model, and Python's `re` can't be interrupted: a pathological pattern
would hang the whole review. A child process can be killed. Standard library only, because it is
started by file path with `python -I`.
"""

import json
import os
import re
import sys
from collections.abc import Iterator
from fnmatch import fnmatch
from pathlib import Path

MAX_FILE_BYTES = 1_000_000
_SKIPPED_DIRS = {".git", "node_modules"}


def iter_files(root: Path) -> Iterator[str]:
    """Relative paths of regular files in a stable order. Never follows symlinks."""
    for folder, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in _SKIPPED_DIRS)
        for name in sorted(names):
            path = Path(folder, name)
            if path.is_file() and not path.is_symlink():
                yield path.relative_to(root).as_posix()


def read_lines(path: Path) -> list[str] | None:
    """Lines numbered like git does (split on \\n only), or None if too large or binary."""
    if path.stat().st_size > MAX_FILE_BYTES:
        return None
    data = path.read_bytes()
    if b"\0" in data[:8000]:
        return None
    lines = [line.removesuffix("\r") for line in data.decode(errors="replace").split("\n")]
    return lines[:-1] if lines[-1] == "" else lines


def search(root: Path, pattern: str, glob: str | None, limit: int) -> list[tuple[str, int]]:
    """Up to `limit` matches as (path, line number)."""
    regex = re.compile(pattern)
    # fnmatch's * also crosses "/", so "src/**/*.py" is the same as "src/*.py" here.
    wanted = glob.replace("**/", "") if glob else None
    hits: list[tuple[str, int]] = []
    for path in iter_files(root):
        if wanted and not (fnmatch(path, wanted) or fnmatch(path.rsplit("/", 1)[-1], wanted)):
            continue
        for number, line in enumerate(read_lines(root / path) or [], start=1):
            if regex.search(line):
                hits.append((path, number))
                if len(hits) == limit:
                    return hits
    return hits


if __name__ == "__main__":
    request = json.load(sys.stdin)
    json.dump(
        search(Path(request["root"]), request["pattern"], request["glob"], request["limit"]),
        sys.stdout,
    )
