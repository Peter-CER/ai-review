from pathlib import Path

import pytest
from conftest import FakeLLM, make_finding, submit, use_tools

from ai_reviewer import agent
from ai_reviewer.agent import build_system_prompt, build_user_prompt, run_agent
from ai_reviewer.config import RepoConfig
from ai_reviewer.llm import AssistantMessage, Completion, ToolMessage, UserMessage
from ai_reviewer.models import FileDiff, FileStatus, PullRequest, Review, Usage
from ai_reviewer.tools import Toolbox

VALID = {"summary": "Fine.", "findings": [make_finding().model_dump(mode="json")]}
TEXT_ONLY = Completion(message=AssistantMessage(raw={"turn": "text"}), text="Looks good!")


def make_file(path: str = "app.py", lines: int = 2) -> FileDiff:
    patch = f"@@ -0,0 +1,{lines} @@\n" + "\n".join(f"+line {n}" for n in range(1, lines + 1))
    return FileDiff(path=path, status=FileStatus.ADDED, additions=lines, patch=patch)


def test_valid_submission(pr: PullRequest) -> None:
    llm = FakeLLM(submit(VALID))
    review = run_agent(pr, [make_file()], llm, RepoConfig(), 10_000)
    assert review.complete
    assert review.findings == [make_finding()]
    assert (review.usage.input_tokens, review.usage.iterations) == (100, 1)
    prompt = llm.requests[0][0]
    assert isinstance(prompt, UserMessage)
    assert "Add totals" in prompt.text
    assert "    1 + line 1" in prompt.text


def test_invalid_submission_is_retried_with_the_error(pr: PullRequest) -> None:
    bad = {"summary": "x", "findings": [VALID["findings"][0] | {"title": "t" * 81}]}  # type: ignore[index]
    llm = FakeLLM(submit(bad, "c9"), submit(VALID))
    review = run_agent(pr, [make_file()], llm, RepoConfig(), 10_000)
    assert review.complete
    assert review.usage.input_tokens == 200
    _, assistant, tool = llm.requests[1]
    assert assistant == AssistantMessage(raw={"turn": "c9"})
    assert isinstance(tool, ToolMessage)
    assert (tool.results[0].call_id, tool.results[0].is_error) == ("c9", True)
    assert "findings.0.title" in tool.results[0].content


def test_text_answer_gets_one_reminder(pr: PullRequest) -> None:
    llm = FakeLLM(TEXT_ONLY, submit(VALID))
    assert run_agent(pr, [make_file()], llm, RepoConfig(), 10_000).complete
    reminder = llm.requests[1][-1]
    assert isinstance(reminder, UserMessage)
    assert "submit_review" in reminder.text


def test_gives_up_after_two_bad_answers(pr: PullRequest) -> None:
    llm = FakeLLM(submit("{not json"), TEXT_ONLY)
    review = run_agent(pr, [make_file()], llm, RepoConfig(), 10_000)
    assert not review.complete
    assert review.findings == []
    assert review.usage.iterations == 2


def test_oversized_diff_is_cut_and_reported(pr: PullRequest) -> None:
    files = [make_file("a_big.py", 5_000), make_file("small.py"), make_file("last.py")]
    prompt, omitted = build_user_prompt(pr, files, max_chars=4_000)
    assert prompt is not None
    assert len(prompt) <= 4_000
    assert omitted == ["a_big.py"]
    assert "### small.py" in prompt
    assert "### last.py" in prompt
    assert "diff truncated" in prompt
    assert "Too large to show in full, or at all: 'a_big.py'" in prompt


def test_budget_too_small_for_any_diff_skips_the_llm(pr: PullRequest) -> None:
    review = run_agent(pr, [make_file()], FakeLLM(), RepoConfig(), 800)
    assert not review.complete
    assert review.omitted == ["app.py"]


def test_empty_turn_is_not_replayed(pr: PullRequest) -> None:
    empty = Completion(message=AssistantMessage(raw={"role": "assistant"}), truncated=True)
    llm = FakeLLM(empty, submit(VALID))
    assert run_agent(pr, [make_file()], llm, RepoConfig(), 10_000).complete
    assert all(isinstance(message, UserMessage) for message in llm.requests[1])


def test_system_prompt_uses_the_repo_config() -> None:
    config = RepoConfig.model_validate(
        {"review": {"language": "sk", "strictness": "high"}, "rules": ["Cost is $5 {x}."]}
    )
    prompt = build_system_prompt(config)
    assert "Slovak" in prompt
    assert "Strictness: high" in prompt
    assert "- Cost is $5 {x}." in prompt
    assert "Team rules" not in build_system_prompt(RepoConfig())


# --- with tools

READ = ("read_file", {"path": "lib.py"})


@pytest.fixture
def toolbox(tmp_path: Path) -> Toolbox:
    (tmp_path / "lib.py").write_text("def helper(): ...\n")
    return Toolbox(tmp_path, lambda: None)


def run_tools(pr: PullRequest, llm: FakeLLM, toolbox: Toolbox, budget: int = 50_000) -> Review:
    return run_agent(pr, [make_file()], llm, RepoConfig(), budget, toolbox)


def answers(llm: FakeLLM, turn: int) -> ToolMessage:
    message = llm.requests[turn][-1]
    assert isinstance(message, ToolMessage)
    return message


def test_tool_results_go_back_to_the_model(pr: PullRequest, toolbox: Toolbox) -> None:
    llm = FakeLLM(use_tools(READ, ("read_file", {"path": "nope.py"})), submit(VALID))
    review = run_tools(pr, llm, toolbox)
    assert review.complete
    assert (review.usage.iterations, review.usage.tool_calls) == (2, 2)
    good, bad = answers(llm, 1).results
    assert (good.call_id, good.is_error) == ("t0", False)
    assert "def helper()" in good.content
    assert (bad.call_id, bad.is_error) == ("t1", True)
    assert llm.requests[1][1] == AssistantMessage(raw={"turn": "tools"})


def test_tools_are_offered_on_every_turn(pr: PullRequest, toolbox: Toolbox) -> None:
    llm = FakeLLM(use_tools(READ), submit(VALID))
    run_tools(pr, llm, toolbox)
    assert "read_file" in llm.tools[0]
    assert llm.tools[0] == llm.tools[1]
    assert "Looking around" in llm.systems[0]


def test_diff_only_mentions_no_tools(pr: PullRequest) -> None:
    llm = FakeLLM(submit(VALID))
    run_agent(pr, [make_file()], llm, RepoConfig(), 50_000)
    assert llm.tools == [["submit_review"]]
    assert "Looking around" not in llm.systems[0]


def test_iteration_budget_ends_with_one_last_chance(pr: PullRequest, toolbox: Toolbox) -> None:
    llm = FakeLLM(*[use_tools(READ)] * (agent.MAX_ITERATIONS - 1), submit(VALID))
    review = run_tools(pr, llm, toolbox)
    assert review.complete
    assert review.usage.iterations == agent.MAX_ITERATIONS
    assert "Budget used up" in answers(llm, -1).results[-1].content
    assert "Budget used up" not in answers(llm, -2).results[-1].content


def test_ignoring_the_last_chance_gives_an_incomplete_review(
    pr: PullRequest, toolbox: Toolbox
) -> None:
    llm = FakeLLM(*[use_tools(READ)] * agent.MAX_ITERATIONS)
    review = run_tools(pr, llm, toolbox)
    assert not review.complete
    assert llm.script == []


def test_calls_over_the_tool_budget_are_answered_but_not_run(
    pr: PullRequest, toolbox: Toolbox
) -> None:
    llm = FakeLLM(use_tools(*[READ] * (agent.MAX_TOOL_CALLS + 2)), submit(VALID))
    review = run_tools(pr, llm, toolbox)
    assert review.usage.tool_calls == agent.MAX_TOOL_CALLS
    results = answers(llm, 1).results
    assert len(results) == agent.MAX_TOOL_CALLS + 2
    assert [r.is_error for r in results[-3:]] == [False, True, True]


def test_time_budget(pr: PullRequest, toolbox: Toolbox, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "MAX_SECONDS", 0)
    llm = FakeLLM(use_tools(READ), submit(VALID))
    assert run_tools(pr, llm, toolbox).complete
    assert "Budget used up" in answers(llm, 1).results[-1].content


def test_token_budget_counts_the_whole_conversation(pr: PullRequest, toolbox: Toolbox) -> None:
    big = use_tools(READ, usage=Usage(input_tokens=49_000, output_tokens=10))
    llm = FakeLLM(big, submit(VALID))
    assert run_tools(pr, llm, toolbox).complete
    assert "Budget used up" in answers(llm, 1).results[-1].content


def test_invalid_submission_next_to_a_tool_call(pr: PullRequest, toolbox: Toolbox) -> None:
    llm = FakeLLM(use_tools(READ, ("submit_review", {"summary": ""})), submit(VALID))
    assert run_tools(pr, llm, toolbox).complete
    read, rejected = answers(llm, 1).results
    assert not read.is_error
    assert rejected.is_error
    assert "summary" in rejected.content


def test_parallel_calls_stay_within_the_token_budget(pr: PullRequest, tmp_path: Path) -> None:
    (tmp_path / "lib.py").write_text(("x" * 99 + "\n") * 400)
    llm = FakeLLM(use_tools(*[READ] * 10), submit(VALID))
    review = run_tools(pr, llm, Toolbox(tmp_path, lambda: None), budget=24_000)
    assert review.complete
    results = answers(llm, 1).results
    assert len(results) == 10
    assert 0 < review.usage.tool_calls < 10
    assert "Not run" in results[-1].content
    prompt = llm.requests[0][0]
    assert isinstance(prompt, UserMessage)
    sent = len(llm.systems[1]) + len(prompt.text) + sum(len(r.content) for r in results)
    assert sent < 24_000 * agent.CHARS_PER_TOKEN


def test_tool_use_in_between_resets_the_rejections(pr: PullRequest, toolbox: Toolbox) -> None:
    llm = FakeLLM(TEXT_ONLY, use_tools(READ), submit("{bad"), submit(VALID))
    assert run_tools(pr, llm, toolbox).complete
