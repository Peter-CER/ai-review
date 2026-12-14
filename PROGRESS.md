# Progress

Phases from SPEC §8. Each phase ends with ruff + mypy + pytest green.

| # | Phase | Status |
|---|---|---|
| 1 | Scaffold + core (config, models, diff, triggers, CI) | done |
| 2 | GitHub connector | next |
| 3 | MVP review (llm providers, diff-only agent, publish, `review` CLI) | — |
| 4 | Agentic (tools, workspace, budgets, redaction) | — |
| 5 | Action + triggers + commands (Docker, action.yml, dedup, explain/fix/help) | — |
| 6 | Eval + README | — |

## Phase 1 — done
- `pyproject.toml` (hatchling, src layout, ruff 100 cols, mypy strict + pydantic plugin), `uv.lock`,
  `.gitignore`, `.env.example`, `.github/workflows/ci.yml`.
- `models.py`: `Severity` (with `rank`), `Category`, `FileStatus`, `PullRequest`, `FileDiff`, `Finding`,
  `Review`, `Usage`, actions `FullReview | Explain | Fix | Help`.
- `config.py`: `Settings` (env, `SecretStr`), `RepoConfig` (`extra="forbid"` everywhere),
  `load_repo_config(text) -> (config, warning)`.
- `diff.py`: `parse_patch`, `annotate` (commentable/added lines), `render_numbered`.
- `triggers.py`: `decide(...)`, `parse_command(...)`.
- Tests: 106 passing; patch fixtures generated with real `git diff` in `tests/fixtures/patches/`.

## Decisions
- `Severity.rank`: StrEnum ordering is alphabetical, so filtering/sorting needs an explicit rank.
- Diff parsing is driven by hunk counts, not line prefixes: a removed `-- comment` line would
  otherwise look like a `---` file header.
- Invalid `.ai-review.yml` → defaults + one-line warning naming the first bad field.
- `/ai fix` outside a review-thread reply → `Help` (the fix needs the root comment = finding).
- `Fix.comment_id` is the thread root (`in_reply_to_id`), since replies must target the top-level comment.
- `/ai explain` in a review thread without args targets the comment's `path:line`.
- Event payloads are validated into private Pydantic models in `triggers.py`; malformed → `None` + log.
- `ai-reviewer` script entry point is added in phase 3 together with `cli.py`.

## Open questions
- `Help` has no `reply_to`, so `/ai help` in a review thread answers as a PR comment (per SPEC).
  Revisit in phase 5 if replying in the thread reads better.

## Next step
Phase 2: `github.py` (`GitHubClient` on httpx, retries, pagination, errors, safe tarball extraction)
with respx tests.
