"""Runtime settings (environment) and per-repository config (`.ai-review.yml`)."""

import logging
from enum import StrEnum

import yaml
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict

from ai_reviewer.models import Severity

log = logging.getLogger(__name__)

CONFIG_PATH = ".ai-review.yml"


class LLMProvider(StrEnum):
    GITHUB_MODELS = "github_models"
    ANTHROPIC = "anthropic"
    OPENAI_COMPAT = "openai_compat"


class Settings(BaseSettings):
    """Process settings read from environment variables.

    No `.env` by default: in the Action the working directory may hold PR-controlled files.
    The local `review` command opts in with `Settings(_env_file=".env")`.
    """

    model_config = SettingsConfigDict(extra="ignore")

    github_token: SecretStr
    bot_login: str | None = None
    llm_provider: LLMProvider = LLMProvider.GITHUB_MODELS
    llm_model: str | None = None
    llm_api_key: SecretStr | None = None
    llm_base_url: str | None = None
    llm_max_input_tokens: int | None = Field(default=None, gt=0)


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
