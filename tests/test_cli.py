from pathlib import Path

import pytest
import respx
from conftest import FakeLLM, make_finding, submit
from pydantic import SecretStr
from typer.testing import CliRunner

from ai_reviewer import cli
from ai_reviewer.config import LLMProvider, Settings, resolve_llm
from ai_reviewer.llm import AnthropicClient, OpenAICompatClient

ARGS = ["review", "--repo", "octo/app", "--pr", "7"]


@pytest.fixture(autouse=True)
def env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.chdir(tmp_path)  # no real .env
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("LLM_API_KEY", "k")


def test_dry_run_prints_findings_and_posts_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    llm = FakeLLM(submit({"summary": "ok", "findings": [make_finding().model_dump(mode="json")]}))
    monkeypatch.setattr(cli, "build_llm", lambda config: llm)
    with respx.mock(base_url="https://api.github.com/repos/octo/app") as api:
        api.get("/pulls/7").respond(
            json={
                "number": 7,
                "title": "T",
                "user": {"login": "dev"},
                "head": {"ref": "f", "sha": "a"},
                "base": {"ref": "main", "sha": "b"},
            }
        )
        api.get("/contents/.ai-review.yml").respond(404)
        patch = "@@ -0,0 +1,2 @@\n+a\n+b"
        api.get("/pulls/7/files").respond(
            json=[{"filename": "app.py", "status": "added", "patch": patch}]
        )
        result = CliRunner().invoke(cli.app, [*ARGS, "--dry-run", "--diff-only"])
        assert {call.request.method for call in api.calls} == {"GET"}
    assert result.exit_code == 0, result.output
    assert "app.py:2-2 [major/bug, 0.90] Off by one" in result.output


def test_missing_key_fails_before_any_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_API_KEY")
    result = CliRunner().invoke(cli.app, ARGS)
    assert result.exit_code == 1
    assert "LLM_API_KEY" in result.output


def test_invalid_setting_is_named_without_its_value(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "oops-value")
    result = CliRunner().invoke(cli.app, ARGS)
    assert result.exit_code == 1
    assert "LLM_PROVIDER" in result.output
    assert "oops-value" not in result.output


@pytest.mark.parametrize(
    ("provider", "expected"),
    [(LLMProvider.GEMINI, OpenAICompatClient), (LLMProvider.ANTHROPIC, AnthropicClient)],
)
def test_build_llm(provider: LLMProvider, expected: type) -> None:
    settings = Settings(
        github_token=SecretStr("t"), llm_provider=provider, llm_api_key=SecretStr("k")
    )
    assert isinstance(cli.build_llm(resolve_llm(settings)), expected)
