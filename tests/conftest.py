import io
import json
import tarfile
from typing import Any

import pytest

from ai_reviewer.llm import AssistantMessage, Completion, Message, ToolCall, ToolSpec
from ai_reviewer.models import Category, Finding, PullRequest, Severity, Usage


class FakeLLM:
    """Plays back scripted completions (or raises scripted errors) and records the requests."""

    def __init__(self, *script: Completion | Exception) -> None:
        self.script = list(script)
        self.systems: list[str] = []
        self.requests: list[list[Message]] = []
        self.tools: list[list[str]] = []

    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> Completion:
        self.systems.append(system)
        self.requests.append(list(messages))
        self.tools.append([tool.name for tool in tools])
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        return step


def submit(arguments: dict[str, Any] | str, call_id: str = "c1") -> Completion:
    """A completion that calls `submit_review`."""
    raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return Completion(
        message=AssistantMessage(raw={"turn": call_id}),
        tool_calls=[ToolCall(id=call_id, name="submit_review", arguments=raw)],
        usage=Usage(input_tokens=100, output_tokens=10),
    )


def use_tools(*calls: tuple[str, dict[str, Any]], usage: Usage | None = None) -> Completion:
    """A completion that calls tools; the call ids are t0, t1, …"""
    return Completion(
        message=AssistantMessage(raw={"turn": "tools"}),
        tool_calls=[
            ToolCall(id=f"t{i}", name=name, arguments=json.dumps(arguments))
            for i, (name, arguments) in enumerate(calls)
        ],
        usage=usage or Usage(input_tokens=100, output_tokens=10),
    )


def make_tarball(entries: list[tarfile.TarInfo | tuple[str, bytes]]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for entry in entries:
            if isinstance(entry, tarfile.TarInfo):
                tar.addfile(entry)
            else:
                name, data = entry
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def make_finding(**overrides: Any) -> Finding:
    data: dict[str, Any] = {
        "path": "app.py",
        "start_line": 2,
        "end_line": 2,
        "severity": Severity.MAJOR,
        "category": Category.BUG,
        "title": "Off by one",
        "body": "The loop skips the last item.",
        "confidence": 0.9,
    }
    return Finding.model_validate(data | overrides)


@pytest.fixture
def pr() -> PullRequest:
    return PullRequest(
        number=7,
        title="Add totals",
        body="Adds a total.",
        author="dev",
        head_sha="abc123",
        base_ref="main",
        base_sha="def456",
    )
