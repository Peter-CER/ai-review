"""Runtime settings (environment) and per-repository config (`.ai-review.yml`)."""

import logging
from enum import StrEnum
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_reviewer.models import Severity

log = logging.getLogger(__name__)

CONFIG_PATH = ".ai-review.yml"


class ConfigError(Exception):
    """The process settings are incomplete or contradictory."""


type ReasoningEffort = Literal["low", "medium", "high"]


class LLMProvider(StrEnum):
    GEMINI = "gemini"
    ANTHROPIC = "anthropic"
    OPENAI_COMPAT = "openai_compat"


class Settings(BaseSettings):
    """Process settings read from environment variables.

    No `.env` by default: in the Action the working directory may hold PR-controlled files.
    The local `review` command opts in with `Settings(_env_file=".env")`.
    Empty values count as unset: `.env.example` and Action inputs leave optional ones blank.
    """

    model_config = SettingsConfigDict(extra="ignore", env_ignore_empty=True)

    github_token: SecretStr
    bot_login: str | None = None
    llm_provider: LLMProvider = LLMProvider.GEMINI
    llm_model: str | None = None
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_max_input_tokens: int | None = Field(default=None, gt=0)


class LLMConfig(BaseModel):
    """Settings for the chosen provider, with its defaults filled in."""

    provider: LLMProvider
    model: str
    api_key: SecretStr | None
    base_url: str | None
    max_input_tokens: int
    timeout_s: float = 150.0  # per attempt
    max_retries: int = 1
    reasoning_effort: ReasoningEffort | None = None  # None: the API's default


class _Preset(BaseModel):
    model: str | None = None
    base_url: str | None = None
    max_input_tokens: int
    needs_key: bool = True
    timeout_s: float = 150.0
    max_retries: int = 1
    reasoning_effort: ReasoningEffort | None = None


_PRESETS = {
    LLMProvider.GEMINI: _Preset(
        model="gemini-helium",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        max_input_tokens=100_000,  # far below the context window: free tiers limit tokens/minute
        # The free tier sometimes hangs while a new request is answered in seconds.
        timeout_s=50.0,
        max_retries=2,
        # At the default level, reasoning used up all output tokens before the review was written.
        reasoning_effort="medium",
    ),
    LLMProvider.ANTHROPIC: _Preset(model="claude-sonnet-5-5", max_input_tokens=150_000),
    # Local models often have small context windows and need no key.
    LLMProvider.OPENAI_COMPAT: _Preset(max_input_tokens=24_000, needs_key=False),
}


def resolve_llm(settings: Settings) -> LLMConfig:
    """Apply provider defaults; raise `ConfigError` if something required is missing."""
    provider = settings.llm_provider
    preset = _PRESETS[provider]
    model = settings.llm_model or preset.model
    if model is None:
        raise ConfigError(f"LLM_PROVIDER={provider} needs LLM_MODEL")
    if preset.needs_key and settings.llm_api_key is None:
        raise ConfigError(f"LLM_PROVIDER={provider} needs LLM_API_KEY")
    if provider is LLMProvider.OPENAI_COMPAT and settings.llm_base_url is None:
        raise ConfigError(f"LLM_PROVIDER={provider} needs LLM_BASE_URL")
    if provider is not LLMProvider.OPENAI_COMPAT and settings.llm_base_url is not None:
        raise ConfigError("LLM_BASE_URL only works with LLM_PROVIDER=openai_compat")
    return LLMConfig(
        provider=provider,
        model=model,
        api_key=settings.llm_api_key,
        base_url=settings.llm_base_url or preset.base_url,
        max_input_tokens=settings.llm_max_input_tokens or preset.max_input_tokens,
        timeout_s=preset.timeout_s,
        max_retries=preset.max_retries,
        reasoning_effort=preset.reasoning_effort,
    )


class _Strict(BaseModel):
    # A typo in .ai-review.yml should be reported, not silently ignored.
    model_config = ConfigDict(extra="forbid")


class AutoTrigger(_Strict):
    enabled: bool = False
    skip_drafts: bool = True


class ReviewerTrigger(_Strict):
    enabled: bool = True


class CommandTrigger(_Strict):
    enabled: bool = True
    prefix: str = Field(default="/ai", min_length=1, pattern=r"^\S+$")


class LabelTrigger(_Strict):
    enabled: bool = False
    name: str = Field(default="ai-review", min_length=1)


class Triggers(_Strict):
    auto: AutoTrigger = AutoTrigger()
    reviewer: ReviewerTrigger = ReviewerTrigger()
    command: CommandTrigger = CommandTrigger()
    label: LabelTrigger = LabelTrigger()


class Language(StrEnum):
    EN = "en"
    SK = "sk"
    CS = "cs"


class Strictness(StrEnum):
    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class ReviewOptions(_Strict):
    language: Language = Language.EN
    strictness: Strictness = Strictness.NORMAL
    min_severity: Severity = Severity.MINOR
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)
    max_comments: int = Field(default=10, ge=0)


class RepoConfig(_Strict):
    """Contents of `.ai-review.yml`, always read from the PR's base branch."""

    triggers: Triggers = Triggers()
    review: ReviewOptions = ReviewOptions()
    ignore: list[str] = ["**/*.lock", "docs/**", "**/*.min.js"]
    rules: list[str] = []


def load_repo_config(text: str | None) -> tuple[RepoConfig, str | None]:
    """Parse `.ai-review.yml` text.

    Returns the config and an optional one-line warning. A missing file gives defaults;
    an invalid one gives defaults plus a warning, so a bad config never breaks a review.
    """
    if text is None or not text.strip():
        return RepoConfig(), None
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        return _invalid(f"not valid YAML ({type(exc).__name__})")
    if data is None:
        return RepoConfig(), None
    if not isinstance(data, dict):
        return _invalid("top level must be a mapping")
    try:
        return RepoConfig.model_validate(data), None
    except ValidationError as exc:
        first = exc.errors()[0]
        where = ".".join(str(part) for part in first["loc"]) or "<root>"
        return _invalid(f"{where}: {first['msg']}")


def _invalid(reason: str) -> tuple[RepoConfig, str]:
    warning = f"Invalid {CONFIG_PATH} ({reason}); using defaults."
    log.warning(warning)
    return RepoConfig(), warning
