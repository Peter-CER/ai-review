import json
from collections.abc import Iterator
from typing import Any

import pytest
import respx
from conftest import FakeLLM

from ai_reviewer.commands import run_command
from ai_reviewer.config import LLMConfig, LLMProvider, RepoConfig
from ai_reviewer.github import GitHubClient
from ai_reviewer.llm import AssistantMessage, Completion, LLMError, ToolCall, UserMessage
from ai_reviewer.models import Explain, Fix, PullRequest, Usage

API = "https://api.github.com"
REPO = "octo/app"
LLM_CONFIG = LLMConfig(
    provider=LLMProvider.GEMINI,
    model="m",
    api_key=None,
    base_url=None,
    max_input_tokens=10_000,
)
PATCH = "@@ -1,2 +1,3 @@\n a = 1\n+b = 2\n c = 3"
TOKEN = "ghp_" + "a1B2" * 9


class Api:
    def __init__(self, router: respx.MockRouter) -> None:
        self.router = router
        router.get(f"/repos/{REPO}/pulls/7/files").respond(
            json=[{"filename": "app.py", "status": "modified", "additions": 1, "patch": PATCH}]
        )
        self.file("a = 1\nb = 2\nc = 3\n")
        self.thread()
        self.issue = router.post(f"/repos/{REPO}/issues/7/comments").respond(json={"id": 1})
        self.reply = router.post(f"/repos/{REPO}/pulls/7/comments/50/replies").respond(
            json={"id": 2}
        )

    def file(self, text: str) -> None:
        self.router.get(f"/repos/{REPO}/contents/app.py", params={"ref": "abc123"}).respond(
            text=text
        )

    def thread(self, **extra: Any) -> None:
        comment = {"id": 50, "user": {"login": "bot"}, "body": "b is wrong", "path": "app.py"}
        self.router.get(f"/repos/{REPO}/issues/7/comments").respond(json=[])
        self.router.get(f"/repos/{REPO}/pulls/7/comments").respond(
            json=[comment | {"line": 2, "side": "RIGHT"} | extra]
        )


@pytest.fixture
def api() -> Iterator[Api]:
    with respx.mock(base_url=API, assert_all_called=False) as router:
        yield Api(router)


def text(answer: str) -> Completion:
    return Completion(message=AssistantMessage(raw={}), text=answer, tool_calls=[], usage=Usage())


def fix(arguments: dict[str, Any] | str) -> Completion:
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    call = ToolCall(id="c", name="submit_fix", arguments=raw)
    return Completion(message=AssistantMessage(raw={}), tool_calls=[call], usage=Usage())


def answer(
    action: Explain | Fix,
    pr: PullRequest,
    route: respx.Route,
    *script: Completion | Exception,
) -> tuple[str, FakeLLM]:
    llm = FakeLLM(*script)
    with GitHubClient("token", sleep=lambda _: None) as gh:
        run_command(action, REPO, pr, RepoConfig(), gh, llm, LLM_CONFIG)
    assert route.call_count == 1
    return str(json.loads(route.calls.last.request.content)["body"]), llm


def prompt(llm: FakeLLM) -> str:
    message = llm.requests[0][0]
    assert isinstance(message, UserMessage)
    return message.text


def test_explain_the_whole_pr(api: Api, pr: PullRequest) -> None:
    body, llm = answer(Explain(pr_number=7), pr, api.issue, text("It adds b. @octo"))
    assert body.startswith("It adds b.")
    assert "@octo" not in body
    assert "b = 2" in prompt(llm)
    assert llm.tools == [[]]


def test_explain_a_line_replies_in_the_thread_with_secrets_masked(
    api: Api, pr: PullRequest
) -> None:
    api.file(f"a = 1\nb = 2\nt = '{TOKEN}'\n")
    action = Explain(pr_number=7, target="app.py:2", reply_to=50)
    _, llm = answer(action, pr, api.reply, text("ok"))
    assert "around line 2" in prompt(llm)
    assert "[REDACTED]" in prompt(llm)
    assert TOKEN not in prompt(llm)


@pytest.mark.parametrize("target", ["nope.py", "../x", "/etc/passwd", "app.py:99", ":3"])
def test_explain_an_unknown_target(api: Api, pr: PullRequest, target: str) -> None:
    api.router.get(url__regex=r".*/contents/(nope|%3A|:).*").respond(404)
    body, llm = answer(Explain(pr_number=7, target=target), pr, api.issue)
    assert "can't find" in body or "only 3 lines" in body
    assert not llm.requests


def test_fix_becomes_a_suggestion(api: Api, pr: PullRequest) -> None:
    done = fix({"explanation": "b must be 3.", "replacement": "b = 3\n"})
    body, llm = answer(Fix(pr_number=7, comment_id=50), pr, api.reply, done)
    assert body == "b must be 3.\n\n```suggestion\nb = 3\n```"
    assert prompt(llm).endswith("# Replace exactly these lines\n    2 b = 2")
    assert "b is wrong" in prompt(llm)


def test_fix_covers_all_lines_of_the_thread(api: Api, pr: PullRequest) -> None:
    api.thread(start_line=1)
    done = fix({"explanation": "e", "replacement": ""})
    body, llm = answer(Fix(pr_number=7, comment_id=50), pr, api.reply, done)
    assert prompt(llm).endswith("these lines\n    1 a = 1\n    2 b = 2")
    assert body.endswith("```suggestion\n```")


@pytest.mark.parametrize(
    "arguments",
    [
        {"explanation": "Do it elsewhere.", "replacement": None},
        {"explanation": "e", "replacement": "t = '[REDACTED]'"},
        {"explanation": "e", "replacement": "<!-- ai-review:summary -->"},
        {"replacement": "b = 3"},
        "not json",
    ],
)
def test_unusable_fix_has_no_suggestion(
    api: Api, pr: PullRequest, arguments: dict[str, Any] | str
) -> None:
    body, _ = answer(Fix(pr_number=7, comment_id=50), pr, api.reply, fix(arguments))
    assert body
    assert "```suggestion" not in body


@pytest.mark.parametrize(
    "place",
    [
        {"line": None},
        {"side": "LEFT"},
        {"line": 9},
        {"path": None},
        {"start_line": 1, "start_side": "LEFT"},
    ],
)
def test_fix_needs_lines_that_still_exist(api: Api, pr: PullRequest, place: dict[str, Any]) -> None:
    api.thread(**place)
    body, llm = answer(Fix(pr_number=7, comment_id=50), pr, api.reply)
    assert "can't suggest" in body
    assert not llm.requests


@pytest.mark.parametrize("line", [f"b = '{TOKEN}'", "b = '" + "x" * 500 + "'"])
def test_fix_refuses_lines_the_model_cannot_fully_see(api: Api, pr: PullRequest, line: str) -> None:
    api.file(f"a = 1\n{line}\nc = 3\n")
    _, llm = answer(Fix(pr_number=7, comment_id=50), pr, api.reply)
    assert not llm.requests


def test_llm_failure_is_reported_in_the_thread(api: Api, pr: PullRequest) -> None:
    body, _ = answer(Fix(pr_number=7, comment_id=50), pr, api.reply, LLMError("down"))
    assert "failed: down" in body


def test_fix_in_a_deleted_thread_answers_on_the_pr(api: Api, pr: PullRequest) -> None:
    api.thread(id=51)
    api.reply.respond(404)
    body, _ = answer(Fix(pr_number=7, comment_id=50), pr, api.issue)
    assert "can't suggest" in body


def test_fix_refuses_a_block_too_long_to_show(api: Api, pr: PullRequest) -> None:
    api.file(("x" * 399 + "\n") * 60)
    api.thread(start_line=1, line=60)
    _, llm = answer(Fix(pr_number=7, comment_id=50), pr, api.reply)
    assert not llm.requests


def test_explain_always_shows_the_wanted_line(api: Api, pr: PullRequest) -> None:
    api.file("".join(f"{n}-{'x' * 390}\n" for n in range(1, 201)))
    _, llm = answer(Explain(pr_number=7, target="app.py:100"), pr, api.issue, text("ok"))
    assert "  100 100-x" in prompt(llm)


def test_explaining_part_of_a_file_says_so(api: Api, pr: PullRequest) -> None:
    api.file("x\n" * 1000)
    body, _ = answer(Explain(pr_number=7, target="app.py"), pr, api.issue, text("ok"))
    assert "lines 1-401 of 1000" in body


def test_explaining_part_of_a_pr_says_so(api: Api, pr: PullRequest) -> None:
    files = [
        {"filename": "app.py", "status": "modified", "additions": 1, "patch": PATCH},
        {"filename": "big.py", "status": "modified", "additions": 9000},
    ]
    api.router.get(f"/repos/{REPO}/pulls/7/files").respond(json=files)
    body, llm = answer(Explain(pr_number=7), pr, api.issue, text("ok"))
    assert "could not (fully) see: 1" in body
    assert "big.py" in prompt(llm)
