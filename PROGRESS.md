# Progress

Phases from SPEC §8. Each phase ends with ruff + mypy + pytest green.

| # | Phase | Status |
|---|---|---|
| 1 | Scaffold + core (config, models, diff, triggers, CI) | done |
| 2 | GitHub connector | done |
| 3 | MVP review (llm providers, diff-only agent, publish, `review` CLI) | next |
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
- Tests: 116 passing; patch fixtures generated with real `git diff` in `tests/fixtures/patches/`.

## Phase 2 — done
- `github.py`: `GitHubClient` (context manager) with every SPEC §4 method, `Comment`, `InlineComment`,
  errors `GitHubError` / `NotFoundError` / `RateLimitError` / `TarballError`.
- Tests: respx for every method, pagination over 3 pages, retries (5xx, 429, network), `Retry-After`,
  404, rate limits, redirects without the token, unsafe tarballs (`..`, absolute, escaping symlinks,
  two roots, hardlinks), size caps, write-retry policy, unsafe `get_file` paths. 179 tests passing.

## Decisions
- `Severity.rank`: StrEnum ordering is alphabetical, so filtering/sorting needs an explicit rank.
- Diff parsing is driven by hunk counts, not line prefixes: a removed `-- comment` line would
  otherwise look like a `---` file header.
- Invalid `.ai-review.yml` → defaults + one-line warning naming the first bad field.
- `/ai fix` outside a review-thread reply → `Help` (the fix needs the root comment = finding).
- `Fix.comment_id` is the thread root (`in_reply_to_id`), since replies must target the top-level comment.
- `/ai explain` in a review thread without args targets the comment's `path:line`.
- Event payloads are validated into private Pydantic models in `triggers.py`; malformed → `None` + log.
- `Settings` does not read `.env` by default (the Action's cwd may be a PR checkout); the local
  `review` command opts in with `Settings(_env_file=".env")`.
- Login comparisons are case-insensitive, like GitHub logins.
- Patches are split on `\n` only (not `splitlines()`), so form feeds / U+2028 stay inside a line.
- File paths with control characters are `repr`-escaped in the model's diff view.
- The numbered view strips trailing whitespace per line; whitespace-only changes are invisible to
  the model (accepted: no linter-level nitpicks anyway).
- Retries: reads (GET) retry on 429, 5xx, network errors and 403 with `Retry-After`. Writes (POST/
  PATCH) retry only when GitHub certainly did not process them (connect errors, 429, 403 with
  `Retry-After`); a retried POST after a 502 could post the review twice. Primary rate limit
  (403, remaining 0) and `Retry-After` > 60 s fail at once: a CI job should not wait an hour.
- A 403 whose message mentions "rate limit" (secondary limits) is a `RateLimitError`.
- Error messages and logs use the URL path only (redirect query strings carry signed tokens).
  httpx drops `Authorization` on cross-origin redirects (codeload, log blobs); tested.
- `get_files` returns raw patches; `review.py` calls `diff.annotate` per file, so one bad patch
  doesn't abort the review.
- `download_tarball` returns the repo root inside `dest` (GitHub archives have one top folder).
  `tarfile` `filter="data"` + explicit checks; 50 MB download cap, 500 MB extracted cap.
  Downloads (tarball, job logs) are streamed and not retried, not even on 5xx (deviation from
  SPEC §4: one long request; `review.run` reports the failure). Job logs keep only the tail.
  Tarballs are capped at 100k entries too.
- `upsert_issue_comment(..., *, author)`: required extra arg (beyond SPEC §4) so only the bot's own
  comment is edited; anyone could paste the marker otherwise.
- `get_file` rejects absolute paths and `.`/`..`/empty segments: httpx normalises dot segments, so
  `../../` would reach other API endpoints with the token.
- `get_permission` returns the legacy `permission` field as a `Literal` (admin/write/read/none);
  maintain → write.
- `ai-reviewer` script entry point is added in phase 3 together with `cli.py`.

## Open questions
- Phase 3: in `cli.py` set the `httpx` logger to WARNING; its INFO lines log full URLs, incl. signed
  redirect query strings.
- Phase 3: catch `DiffParseError` per file in `review.py` and list that file as "not reviewed".
- Phase 4/5: `Explain.target` is raw comment text; resolve it under the workspace root only.
- CI actions are tag-pinned; consider pinning to commit SHAs.
- `Help` has no `reply_to`, so `/ai help` in a review thread answers as a PR comment (per SPEC).
  Revisit in phase 5 if replying in the thread reads better.

- `get_authenticated_login` (`GET /user`) fails with the Actions `GITHUB_TOKEN`; phase 5 falls back
  to `github-actions[bot]` when no `bot-login` input is given.

## Next step
Phase 3: `llm.py` (3 providers), diff-only agent with `submit_review`, filtering, publishing,
summary, `review` CLI.
