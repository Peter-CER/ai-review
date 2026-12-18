from conftest import FakeLLM, make_finding, submit

from ai_reviewer.agent import build_system_prompt, build_user_prompt, run_agent
from ai_reviewer.config import RepoConfig
from ai_reviewer.llm import AssistantMessage, Completion, ToolMessage, UserMessage
from ai_reviewer.models import FileDiff, FileStatus, PullRequest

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
