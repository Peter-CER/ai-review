"""PostToolUse hook: auto-format and auto-fix every Python file Claude edits.

Reads the hook payload (JSON) from stdin. Never blocks the edit: always exits 0.
"""

import json
import subprocess
import sys


def main() -> None:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return
    path = payload.get("tool_input", {}).get("file_path", "")
    if not isinstance(path, str) or not path.endswith(".py"):
        return
    for cmd in (["ruff", "format", path], ["ruff", "check", "--fix", "--quiet", path]):
        subprocess.run(["uv", "run", *cmd], capture_output=True, check=False)


if __name__ == "__main__":
    main()
    sys.exit(0)
