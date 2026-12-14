---
description: Run format, lint, type-check and tests; fix what fails
---

Run in order and fix every problem before continuing:

1. `uv run ruff format .`
2. `uv run ruff check --fix .`
3. `uv run mypy src`
4. `uv run pytest -q`

Do not silence errors with `# type: ignore`, `# noqa` or skipped tests unless there is no alternative;
if you do, add a comment explaining why and list it in your report.
Report: what failed, what you changed, final status of all four steps.
