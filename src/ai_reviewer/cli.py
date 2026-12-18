"""Command line interface; the only place that creates clients and wires them together."""

import json
import logging
import os
from pathlib import Path
from typing import Annotated

import anthropic
import openai
import typer
from pydantic import ValidationError

from ai_reviewer import review as reviewer
from ai_reviewer.commands import help_text, run_command
from ai_reviewer.config import (
    CONFIG_PATH,
    ConfigError,
    LLMConfig,
    LLMProvider,
    RepoConfig,
    Settings,
    load_repo_config,
    resolve_llm,
)
from ai_reviewer.github import GitHubClient, GitHubError
from ai_reviewer.llm import (
    AnthropicClient,
    LLMClient,
    OpenAICompatClient,
)
from ai_reviewer.models import Action, FullReview, Help, PullRequest
from ai_reviewer.triggers import ACTIONS_BOT, decide, read_event

log = logging.getLogger(__name__)

app = typer.Typer(no_args_is_help=True, pretty_exceptions_enable=False)


@app.callback()
def main() -> None:
    """AI code review for GitHub pull requests."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    # Their INFO lines hold full URLs, including signed redirect targets.
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).setLevel(logging.WARNING)


@app.command()
def review(
    repo: Annotated[str, typer.Option(help="Repository as OWNER/NAME.")],
    pr: Annotated[int, typer.Option(min=1, help="Pull request number.")],
    dry_run: Annotated[bool, typer.Option(help="Print findings instead of posting.")] = False,
    diff_only: Annotated[
        bool, typer.Option("--diff-only", help="Don't let the model look at the repository.")
    ] = False,
) -> None:
    """Review one pull request from this machine. Reads settings from `.env`."""
    if repo.count("/") != 1:
        raise typer.BadParameter("expected OWNER/NAME", param_hint="--repo")
    try:
        settings = _load_settings(env_file=".env")
        llm_config = resolve_llm(settings)
        llm = build_llm(llm_config)
        with GitHubClient(settings.github_token.get_secret_value()) as gh:
            if dry_run:
                pull = gh.get_pull_request(repo, pr)
                result = reviewer.review_pull_request(
                    repo, pull, gh, llm, llm_config, diff_only=diff_only
                )
                _print(result, llm_config)
                if result.error:
                    raise typer.Exit(1)
            else:
                login = settings.bot_login or gh.get_authenticated_login()
                reviewer.run(repo, pr, gh, llm, llm_config, login, diff_only=diff_only)
    except (ConfigError, GitHubError) as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def action() -> None:
    """Handle the GitHub event of the current workflow run. Used by `action.yml`."""
    try:
        _handle_event(_load_settings(env_file=None))
    except (ConfigError, GitHubError) as exc:
        # An annotation, so the reason is visible on the run's page.
        typer.echo(f"::error title=AI review::{' '.join(str(exc).split())}")
        raise typer.Exit(1) from exc


def _handle_event(settings: Settings) -> None:
    event_name = os.environ.get("GITHUB_EVENT_NAME", "")
    event_path = os.environ.get("GITHUB_EVENT_PATH")
    if not event_path:
        raise ConfigError("GITHUB_EVENT_PATH is not set; `action` only runs in GitHub Actions")
    payload = json.loads(Path(event_path).read_text(encoding="utf-8"))
    event = read_event(event_name, payload)
    if event is None:
        return
    with GitHubClient(settings.github_token.get_secret_value()) as gh:
        bot_login = settings.bot_login or _find_login(gh)
        pr = gh.get_pull_request(event.repo, event.pr_number)
        if pr.from_fork:
            log.info("ignoring a pull request from a fork")
            return
        config, _ = load_repo_config(gh.get_file(event.repo, CONFIG_PATH, pr.base_ref))
        todo = decide(event_name, payload, config, bot_login)
        if todo is None:
            log.info("nothing to do for this event")
            return
        if event.comment_id is None:
            if event.auto and reviewer.already_reviewed(event.repo, pr, gh, bot_login):
                log.info("this commit was already reviewed")
                return
            _run(todo, event.repo, pr, config, gh, settings, bot_login)
            return
        permission = gh.get_permission(event.repo, event.author)
        if permission not in {"admin", "write"}:
            log.info("ignoring a command from someone with %s permission", permission)
            return
        try:
            gh.add_reaction(event.repo, event.comment_id, event.comment_kind, "eyes")
        except GitHubError as exc:
            log.warning("cannot add a reaction: %s", exc)
        try:
            _run(todo, event.repo, pr, config, gh, settings, bot_login)
        except (ConfigError, GitHubError) as exc:
            # Someone is waiting for an answer and won't look at the workflow run.
            text = f"Sorry, that failed: {reviewer.clean_text(str(exc))}"
            try:
                gh.create_issue_comment(event.repo, pr.number, text)
            except GitHubError as comment_exc:
                log.warning("cannot report the failure: %s", comment_exc)
            raise


def _run(
    todo: Action,
    repo: str,
    pr: PullRequest,
    config: RepoConfig,
    gh: GitHubClient,
    settings: Settings,
    bot_login: str,
) -> None:
    if isinstance(todo, Help):  # needs no model, so it works without a key
        gh.create_issue_comment(repo, pr.number, help_text(config.triggers.command.prefix))
        return
    llm_config = resolve_llm(settings)
    llm = build_llm(llm_config)
    if isinstance(todo, FullReview):
        reviewer.run(repo, pr.number, gh, llm, llm_config, bot_login)
    else:
        run_command(todo, repo, pr, config, gh, llm, llm_config)


def _find_login(gh: GitHubClient) -> str:
    try:
        return gh.get_authenticated_login()
    except GitHubError as exc:
        if exc.status != 403:
            raise
        return ACTIONS_BOT  # the workflow's own token has no user


def build_llm(config: LLMConfig) -> LLMClient:
    key = config.api_key.get_secret_value() if config.api_key else None
    if config.provider is LLMProvider.ANTHROPIC:
        return AnthropicClient(
            config.model,
            anthropic.Anthropic(
                api_key=key, max_retries=config.max_retries, timeout=config.timeout_s
            ),
        )
    return OpenAICompatClient(
        config.model,
        openai.OpenAI(
            # The SDK insists on a key and would fall back to OPENAI_API_KEY; Ollama ignores it.
            api_key=key or "not-needed",
            base_url=config.base_url,
            max_retries=config.max_retries,
            timeout=config.timeout_s,
        ),
        config.reasoning_effort,
    )


def _load_settings(env_file: str | None) -> Settings:
    try:
        return Settings(_env_file=env_file)
    except ValidationError as exc:
        # Names only: pydantic's own message would print the values.
        names = ", ".join(str(error["loc"][0]).upper() for error in exc.errors())
        raise ConfigError(f"missing or invalid settings: {names}") from None


def _print(result: reviewer.ReviewResult, llm_config: LLMConfig) -> None:
    for f in result.findings:
        typer.echo(
            f"{f.path}:{f.start_line}-{f.end_line} [{f.severity}/{f.category}, "
            f"{f.confidence:.2f}] {f.title}\n  {f.body}\n"
        )
        if f.suggestion is not None:
            typer.echo(f"  Suggestion:\n{f.suggestion}\n")
    typer.echo(reviewer.render_summary(result, [], llm_config))
