"""The `action` command: from the GitHub event to what the bot does."""

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import respx
from conftest import FakeLLM, submit
from typer.testing import CliRunner, Result

from ai_reviewer import cli
from ai_reviewer.config import Settings

API = "https://api.github.com"
BOT = "github-actions[bot]"
CLEAN = {"summary": "Looks fine.", "findings": []}


class Run:
    """One PR on a mocked GitHub, and the environment of a workflow run."""

    def __init__(self, router: respx.MockRouter, tmp_path: Path, patch: pytest.MonkeyPatch) -> None:
        self.router, self.tmp_path, self.patch = router, tmp_path, patch
        self.llm = FakeLLM(submit(CLEAN))
        repo = "/repos/octo/app"
        router.get("/user").respond(403, json={"message": "Resource not accessible"})
        self.pull(fork=False)
        self.config = router.get(f"{repo}/contents/.ai-review.yml", params={"ref": "main"})
        self.config.respond(404)
        self.permission("write")
        router.get(f"{repo}/pulls/7/files").respond(
            json=[{"filename": "a.py", "status": "added", "patch": "@@ -0,0 +1 @@\n+a"}]
        )
        router.get(f"{repo}/tarball/abc").respond(404)
        router.get(f"{repo}/pulls/7/comments").respond(json=[])
        self.summaries()
        self.eyes = router.post(url__regex=r".*/comments/\d+/reactions").respond(json={"id": 1})
        self.post = router.post(f"{repo}/issues/7/comments").respond(json={"id": 2})

    def pull(self, *, fork: bool) -> None:
        head = {"ref": "f", "sha": "abc", "repo": None if fork else {"full_name": "octo/app"}}
        self.router.get("/repos/octo/app/pulls/7").respond(
            json={
                "number": 7,
                "title": "T",
                "user": {"login": "dev"},
                "head": head,
                "base": {"ref": "main", "sha": "b", "repo": {"full_name": "octo/app"}},
            }
        )

    def permission(self, value: str) -> None:
        self.router.get("/repos/octo/app/collaborators/dev/permission").respond(
            json={"permission": value}
        )

    def summaries(self, *bodies: str) -> None:
        self.router.get("/repos/octo/app/issues/7/comments").respond(
            json=[{"id": 5, "user": {"login": BOT}, "body": body} for body in bodies]
        )

    def __call__(self, name: str, **payload: Any) -> Result:
        path = self.tmp_path / "event.json"
        common = {"sender": {"login": "dev"}, "repository": {"full_name": "octo/app"}}
        path.write_text(json.dumps(common | payload))
        self.patch.setenv("GITHUB_EVENT_NAME", name)
        self.patch.setenv("GITHUB_EVENT_PATH", str(path))
        return CliRunner().invoke(cli.app, ["action"])

    def comment(self, body: str, *, on_pr: bool = True) -> Result:
        issue = {"number": 7} | ({"pull_request": {}} if on_pr else {})
        return self("issue_comment", action="created", issue=issue, comment={"id": 3, "body": body})

    def push(self) -> Result:
        pull = {"number": 7, "draft": False, "labels": []}
        return self("pull_request", action="synchronize", pull_request=pull)


@pytest.fixture
def run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Run]:
    monkeypatch.chdir(tmp_path)
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setenv("GITHUB_TOKEN", "t")
    monkeypatch.setenv("LLM_API_KEY", "k")
    with respx.mock(base_url=API, assert_all_called=False) as router:
        run = Run(router, tmp_path, monkeypatch)
        monkeypatch.setattr(cli, "build_llm", lambda config: run.llm)
        yield run


def test_review_command(run: Run) -> None:
    result = run.comment("/ai review")
    assert result.exit_code == 0, result.output
    assert run.eyes.called
    assert b"Looks fine." in run.post.calls.last.request.content


def test_help_works_without_a_key(run: Run) -> None:
    run.patch.setenv("LLM_API_KEY", "")
    assert run.comment("/ai help").exit_code == 0
    assert b"AI review commands" in run.post.calls.last.request.content


@pytest.mark.parametrize("permission", ["read", "none"])
def test_commands_need_write_access(run: Run, permission: str) -> None:
    run.permission(permission)
    assert run.comment("/ai review").exit_code == 0
    assert not run.eyes.called
    assert not run.post.called


def test_forks_are_skipped(run: Run) -> None:
    run.pull(fork=True)
    assert run.comment("/ai review").exit_code == 0
    assert not run.eyes.called
    assert not run.post.called


def test_ordinary_comments_and_issues_are_ignored(run: Run) -> None:
    assert run.comment("nice work").exit_code == 0
    assert run.comment("/ai review", on_pr=False).exit_code == 0
    assert run("push", ref="refs/heads/main").exit_code == 0
    assert run("pull_request", action="opened").exit_code == 0  # malformed
    assert not run.post.called


def test_auto_mode_reviews_each_commit_once(run: Run) -> None:
    assert run.push().exit_code == 0
    assert not run.post.called  # off by default
    run.config.respond(text="triggers: { auto: { enabled: true } }")
    run.summaries("old\n\n<!-- ai-review:summary sha=abc failed -->")
    run.router.patch("/repos/octo/app/issues/comments/5").respond(json={"id": 5})
    assert run.push().exit_code == 0
    assert len(run.llm.requests) == 1  # the failed review was retried
    run.summaries("old\n\n<!-- ai-review:summary sha=abc -->")
    assert run.push().exit_code == 0
    assert len(run.llm.requests) == 1


def test_command_reviews_the_same_commit_again(run: Run) -> None:
    run.summaries("old\n\n<!-- ai-review:summary sha=abc -->")
    run.router.patch("/repos/octo/app/issues/comments/5").respond(json={"id": 5})
    assert run.comment("/ai review").exit_code == 0
    assert len(run.llm.requests) == 1


def test_missing_key_fails_the_run_with_a_reason(run: Run) -> None:
    run.patch.setenv("LLM_API_KEY", "")  # how an unset secret arrives
    result = run.comment("/ai review")
    assert result.exit_code == 1
    assert result.output.count("::error") == 1
    assert "LLM_API_KEY" in result.output
    assert b"LLM_API_KEY" in run.post.calls.last.request.content


def test_a_failed_reaction_does_not_stop_the_command(run: Run) -> None:
    run.eyes.respond(403)
    assert run.comment("/ai review").exit_code == 0
    assert b"Looks fine." in run.post.calls.last.request.content


def test_github_errors_are_reported_on_the_pr(run: Run) -> None:
    run.router.get("/repos/octo/app/pulls/7/files").respond(403)
    assert run.comment("/ai review").exit_code == 1
    assert b"that failed" in run.post.calls.last.request.content


def test_env_file_of_the_checkout_is_not_read(run: Run) -> None:
    (run.tmp_path / ".env").write_text("GITHUB_TOKEN=planted")
    run.patch.delenv("GITHUB_TOKEN")
    assert run.comment("/ai help").exit_code == 1
