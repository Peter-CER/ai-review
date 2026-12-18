# Progress

Phases from SPEC §8. Each phase ends with ruff + mypy + pytest green.

| # | Phase | Status |
|---|---|---|
| 1 | Scaffold + core (config, models, diff, triggers, CI) | done |
| 2 | GitHub connector | done |
| 3 | MVP review (llm providers, diff-only agent, publish, `review` CLI) | done |
| 4 | Agentic (tools, workspace, budgets) | done |
| 5 | Action + triggers + commands (Docker, action.yml, dedup, explain/fix/help) | done |
| 6 | Eval + README | next |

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

## Phase 3 — done
Checked live on PR #3: inline comments and an updated summary, 28 s with `gemini-helium`.
Inline comments there came from the secret scan; a model finding has only been seen in a dry run.

- `config.py`: `resolve_llm(settings) -> LLMConfig` with one preset per provider; `ConfigError`.
- `redact.py`: `redact(text)` and `redact_patch(patch) -> (masked patch, secrets in added lines)`.
- `llm.py`: `LLMClient`, `AnthropicClient`, `OpenAICompatClient`, `LLMError` / `LLMRateLimitError`.
- `agent.py`: diff-only `run_agent` with `submit_review`, one retry, token budget. `prompts/system.md`.
- `review.py`: `run`, `review_pull_request` (no writes), `publish`, `render_summary`.
- `cli.py`: `ai-reviewer review [--dry-run]`.

## Phase 4 — done
- `tools.py`: `Toolbox` with `read_file`, `search`, `find_tests`, `get_ci_log`; `search_worker.py`.
- `agent.py`: tool loop, budgets (10 calls to the model, 25 tool calls, 150 s, input tokens), one last
  chance to submit. `prompts/tools.md` is added only when tools are available.
- `review.py`: downloads the PR head into a temp folder; `--diff-only` skips that.
- Live dry runs on PR #3: 4 tool calls, 137k tokens, 27 s; diff-only 41k tokens, 25 s. Same findings, so
  the benefit of tools is unproven until the phase 6 eval.

## Phase 5 — done
Checked live on PR #1 of `Peter-CER/ai-review-test` (private; 4 planted bugs, all found, 12 s):
auto, `/ai review`, `/ai explain`, `/ai fix`, `/ai help`; a push repeated no comment; a reviewed commit was
skipped and a failed one retried. The label started a review, but that run hit Gemini's rate limit.
Not tested live: `reviewer` mode (needs a second GitHub account), forks, users without write access.

- `cli.py action`: event → fork check → config from the base branch → `decide` → permission → 👀 → run.
- `commands.py`: explain, fix, help. `triggers.read_event`: which PR and comment an event is about.
- `review.py`: skips findings that already have a comment; `auto` skips commits already reviewed.
- `Dockerfile`, `action.yml`, this repository's workflow and `.ai-review.yml` (label mode on).

## Decisions
- `commands.py` is separate from `review.py`: that one is already over 400 lines.
- Dedup also matches the same category within 3 lines, because titles vary between runs. A different
  problem of that category right next to an old comment is therefore only listed in the summary.
- `/ai explain <path>` works for files matched by `ignore` too: someone asked for that file.
- `/ai fix` refuses lines that are masked or too long to show in full: its replacement would lose data.
- A failed or incomplete review is marked as such, so `auto` mode tries that commit again.
- `tools.py` is separate from `agent.py` (SPEC had one module): together about 450 lines.
- Search runs in a child process: the model picks the regex, and `re` can't be interrupted. `python -I`
  and a script outside the workspace, so planted repository modules are never imported.
- Files are redacted whole, then sliced: a key's body is only recognisable next to its BEGIN/END lines.
- The tool list stays the same when the budget is used up; extra calls get an error result instead.
- The diff gets at most half of the input budget when tools are available.
- Budgets are checked between model calls, so a hanging call can overrun 150 s by its own timeout.
- Accepted risk: `search` matches the unmasked text, so a pattern can test a guess about a masked value.
- Redaction patterns must stay linear (possessive quantifiers) and lines are cut at 5,000 characters:
  they run on untrusted files in the main process.
- A failed repository download or CI log never fails the review.
- Default provider is `gemini` (`gemini-helium`, medium reasoning): GitHub Models was retired on 2026-07-30.
  NVIDIA's free API works through `openai_compat`, but its terms allow testing only.
- Redaction moved from phase 4 to 3, so unredacted code never reaches an LLM. Own module because the
  phase 4 tools in `agent.py` need it too and `review.py` already imports `agent.py`.
- Assistant turns are stored raw and replayed unchanged (Claude thinking blocks, Gemini signatures).
- Tool choice is never forced: Claude Sonnet 5.5 rejects it. A plain-text answer gets one reminder.
- LLM retries are left to the SDKs. Gemini: 3 attempts of 50 s; others: 2 of 150 s. The first live post
  took 12 minutes to fail with 4 attempts of 180 s while the free tier was hanging.
- `gemini-4-hydrogen` was the first choice but timed out on nearly every call on 2026-12-18, even tiny ones.
  `gemini-helium` at medium reasoning answered in under 20 s; at its default level it ran out of output.
- Secrets: one finding per kind and file; generic credentials in test files fall below the default
  confidence threshold. The first live post made 10 comments about fake secrets in our own tests.
- LLM errors show only the HTTP status and a hint: provider messages can quote the request.
- A 422 on the inline review moves all findings to the summary instead of losing them.
- Suggestions containing `[REDACTED]` are dropped: applying one would overwrite the real code.
- Old and new sides of a diff are scanned for secrets separately: in a replaced key, the removed END
  line would otherwise end the block early and leak the new key.
- Masking is broader than reporting; letters-only values ("password") are masked, not reported.
  Pattern-based credential findings get confidence 0.7, known token formats 1.0.
- The secret scan covers all files and its findings are posted even if the LLM fails.
- Model text and paths are neutralised in Markdown (markers, @mentions, open fences).
- The model is told the names of changed files it cannot see (ignored, unreadable, cut): the first live
  run reported the ignored `uv.lock` as missing.
- Dedup reads only an `ai-review:key` marker at the very end of a comment: earlier text is the model's.
- Empty environment values count as unset: a copied `.env.example` used to fail validation.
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
- Gemini's free rate limits are only shown in AI Studio; `max_input_tokens` (100k) is a guess to check.
- Several reviews within a minute hit the free rate limit, and the SDK's retries give up after about 2 s.
  Consider waiting longer on a 429. A failed re-run also replaces the summary of an earlier good review.
- README (phase 6) must state the free tiers' limits, see SPEC §6.1.
- CI actions are tag-pinned; consider pinning to commit SHAs.
- `Help` has no `reply_to`, so `/ai help` in a review thread answers as a PR comment (per SPEC).

## Next step
Phase 6: eval and README.
