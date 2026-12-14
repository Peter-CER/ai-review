---
description: Plan and implement the next phase from SPEC.md
argument-hint: "[phase number, optional]"
---

1. Read `PROGRESS.md` (create it from SPEC §8 if missing) and SPEC §8.
   Target phase: `$ARGUMENTS` if given, otherwise the first phase not marked done.
2. Read every SPEC section that phase touches and the design rules in `CLAUDE.md`.
3. Post a plan: files to create/change, main functions and models, test list (incl. edge cases),
   open questions. Keep it proportional to a small project. **Stop and wait for my "ok".**
4. Implement in small steps. After each: `uv run ruff check --fix .`, `uv run mypy src`, `uv run pytest -q`.
5. When the phase's Definition of Done is met, update `PROGRESS.md`.
6. Run the `code-reviewer` subagent on the uncommitted diff; fix its critical/major findings.
7. Final summary: what was built, how to try it manually, "Python note:" lines,
   and a proposed Conventional Commit message. Do not commit unless I say so.
