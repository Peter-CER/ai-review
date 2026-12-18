"""Command line interface; the only place that creates clients and wires them together."""

import logging
from typing import Annotated

import anthropic
import openai
import typer
from pydantic import ValidationError

from ai_reviewer import review as reviewer
from ai_reviewer.config import ConfigError, LLMConfig, LLMProvider, Settings, resolve_llm
from ai_reviewer.github import GitHubClient, GitHubError
from ai_reviewer.llm import (
    AnthropicClient,
    LLMClient,
    OpenAICompatClient,
)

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
        settings = _load_settings()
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


def _load_settings() -> Settings:
    try:
        return Settings(_env_file=".env")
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
