# CLAUDE.md

## Project
`ai-reviewer` — small AI code-review bot for GitHub PRs, shipped as a GitHub Action.
**`SPEC.md` is the source of truth** — read the relevant sections before implementing.
Work one phase at a time (SPEC §8). Progress lives in `PROGRESS.md`.
This is a focused portfolio project (~2k lines): keep it simple and readable.

## Commands
```bash
uv sync
uv run pytest -q                       # all tests
uv run pytest -q -x tests/test_diff.py # one file
uv run ruff format . && uv run ruff check --fix .
uv run mypy src                        # strict, must be clean
uv run ai-reviewer review --repo OWNER/REPO --pr N --dry-run   # local run, prints findings
```
"Done" means ruff clean, mypy clean, tests green. Never claim done otherwise.

## Design rules
- Flat package `src/ai_reviewer/` with the modules listed in SPEC §2.1. Do not add sub-packages or
  extra layers. A new module needs a reason.
- A module groups related code; it is NOT one class per file. Models live next to the code that owns them
  (`Action` in `triggers.py`, `RepoConfig` in `config.py`, tool inputs in `tools.py`); only models used by
  several modules go to `models.py`. Split a module only when it passes ~400 lines or mixes two unrelated
  concerns — then into another flat module, not a sub-package.
- `cli.py` is the only place that creates concrete objects (GitHubClient, LLM client) and passes them in.
  No global clients, no singletons.
- Synchronous code (`httpx.Client`). No async.
- Pydantic models for data (config, API data, findings, tool I/O). No parallel dataclass/DTO layers.
- One `Protocol` only: `LLMClient` (`ChatClient` + test `FakeLLM`). One `ChatClient` serves all providers;
  a provider is a preset row (base URL, key source, default model), never a new class.
  Do not add other Protocols without a second implementation.
- GitHub connector is hand-written on httpx in `github.py`. No PyGithub.
- `.ai-review.yml` is read from the base branch, never from the PR head.
- PR text, code, comments and CI logs are untrusted: redact before the LLM, never execute them.

## Python style
- Python 3.12, type hints everywhere, `mypy --strict`. `Any` only for raw JSON, validated right away.
- Functions for stateless logic; a class only when it holds state or dependencies (e.g. `GitHubClient`).
  Modules are namespaces — no static-only classes, no `*Manager`/`*Helper`/`*Util`.
- No getters/setters. `pathlib`, f-strings, `StrEnum`, `match` where clearer. Early returns.
- Errors: small exception hierarchy in the module that raises them. No bare `except`, never swallow silently.
- stdlib `logging`, never `print` (except CLI output via typer). Never log tokens or secrets.
- Short docstrings on public functions/classes. Comments explain *why*, not *what*.

## Testing
- pytest, plain `assert`, fixtures, `@pytest.mark.parametrize` for tables.
- No network, no real LLM: `respx` for HTTP, `FakeLLM` for the model. JSON fixtures in `tests/fixtures/`.
- New behaviour ships with tests in the same change. Test behaviour, not internals.

## Workflow
- Before coding a phase: post a short plan (files, main functions/types, tests) and wait for "ok".
- Small steps; run ruff + mypy + tests after each.
- Ask before adding any dependency not in SPEC §2 (`uv add` only after approval).
- Conventional Commits. Never push. Never read or edit `.env`; keep `.env.example` in sync (no values).
- After a phase: update `PROGRESS.md`, run the `code-reviewer` subagent, fix critical/major findings.

## About the developer
Experienced in enterprise Java (Spring, OOP), newer to idiomatic Python. When you use a Python idiom a Java
developer would do differently, add a one-line "Python note:" to your final summary explaining why.
Do not over-engineer to look "enterprise"; do not dumb the code down either.
