from pathlib import Path
from typing import Any

import pytest
from pydantic import SecretStr

from ai_reviewer.config import (
    ConfigError,
    LLMProvider,
    RepoConfig,
    Settings,
    load_repo_config,
    resolve_llm,
)
from ai_reviewer.models import Severity


@pytest.mark.parametrize("text", [None, "", "   \n", "# only a comment\n"])
def test_missing_or_empty_config_gives_defaults(text: str | None) -> None:
    config, warning = load_repo_config(text)
    assert config == RepoConfig()
    assert warning is None


def test_defaults_match_spec() -> None:
    config = RepoConfig()
    assert not config.triggers.auto.enabled
    assert config.triggers.auto.skip_drafts
    assert config.triggers.reviewer.enabled
    assert config.triggers.command.enabled
    assert config.triggers.command.prefix == "/ai"
    assert not config.triggers.label.enabled
    assert config.triggers.label.name == "ai-review"
    assert config.review.min_severity is Severity.MINOR
    assert config.review.max_comments == 10


def test_valid_config_is_parsed() -> None:
    text = """
triggers:
  auto: { enabled: true, skip_drafts: false }
  command: { prefix: "/bot" }
review:
  language: sk
  min_severity: major
  min_confidence: 0.8
ignore: ["vendor/**"]
rules:
  - "No static mutable state."
"""
    config, warning = load_repo_config(text)
    assert warning is None
    assert config.triggers.auto.enabled
    assert not config.triggers.auto.skip_drafts
    assert config.triggers.command.prefix == "/bot"
    assert config.triggers.reviewer.enabled  # untouched sections keep defaults
    assert config.review.min_severity is Severity.MAJOR
    assert config.ignore == ["vendor/**"]
    assert config.rules == ["No static mutable state."]


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        ("triggers: [unclosed", "not valid YAML"),
        ("- a\n- b\n", "top level must be a mapping"),
        ("revew: {}\n", "revew"),
        ("triggers:\n  auto: { enabld: true }\n", "triggers.auto.enabld"),
        ("review:\n  min_confidence: 2\n", "review.min_confidence"),
        ("review:\n  min_severity: blocker\n", "review.min_severity"),
        ("triggers:\n  command: { prefix: 'a b' }\n", "triggers.command.prefix"),
    ],
)
def test_invalid_config_gives_defaults_and_warning(text: str, fragment: str) -> None:
    config, warning = load_repo_config(text)
    assert config == RepoConfig()
    assert warning is not None
    assert fragment in warning
    assert "\n" not in warning


def test_settings_from_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # make sure no developer .env is picked up
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    monkeypatch.setenv("LLM_PROVIDER", "anthropic")
    settings = Settings()
    assert settings.llm_provider is LLMProvider.ANTHROPIC
    assert settings.github_token.get_secret_value() == "ghp_secret"
    assert "ghp_secret" not in repr(settings)


def test_settings_default_provider(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    assert Settings().llm_provider is LLMProvider.GEMINI


def test_settings_ignore_dotenv_by_default(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # In the Action the cwd may be a PR checkout; its .env must not configure the bot.
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("GITHUB_TOKEN=t\nLLM_BASE_URL=https://evil.example\n")
    monkeypatch.setenv("GITHUB_TOKEN", "real")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    assert Settings().llm_base_url is None
    assert Settings(_env_file=".env").llm_base_url == "https://evil.example"


def test_env_example_loads_when_copied(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    example = Path(__file__).parent.parent / ".env.example"
    settings = Settings(_env_file=example, github_token=SecretStr("t"))
    assert settings.llm_provider is LLMProvider.GEMINI
    assert settings.llm_max_input_tokens is None


def make_settings(**values: Any) -> Settings:
    return Settings(github_token=SecretStr("t"), _env_file=None, **values)


def test_gemini_defaults() -> None:
    config = resolve_llm(make_settings(llm_provider="gemini", llm_api_key="k"))
    assert config.model == "gemini-4-hydrogen"
    assert config.base_url is not None
    assert "generativelanguage.googleapis.com" in config.base_url


def test_openai_compat_needs_no_key() -> None:
    url = "http://localhost:11434/v1"
    config = resolve_llm(
        make_settings(llm_provider="openai_compat", llm_model="qwen", llm_base_url=url)
    )
    assert (config.model, config.base_url, config.api_key) == ("qwen", url, None)


@pytest.mark.parametrize(
    ("values", "missing"),
    [
        ({"llm_provider": "gemini"}, "LLM_API_KEY"),
        ({"llm_provider": "anthropic"}, "LLM_API_KEY"),
        ({"llm_provider": "openai_compat", "llm_base_url": "http://x"}, "LLM_MODEL"),
        ({"llm_provider": "openai_compat", "llm_model": "m"}, "LLM_BASE_URL"),
        ({"llm_provider": "gemini", "llm_api_key": "k", "llm_base_url": "http://x"}, "only works"),
    ],
)
def test_incomplete_llm_settings_fail_fast(
    monkeypatch: pytest.MonkeyPatch, values: dict[str, str], missing: str
) -> None:
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    with pytest.raises(ConfigError, match=missing):
        resolve_llm(make_settings(**values))
