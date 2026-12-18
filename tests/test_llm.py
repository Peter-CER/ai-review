import json
from collections.abc import Callable
from typing import Any

import anthropic
import httpx2
import openai
import pytest

from ai_reviewer.llm import (
    AnthropicClient,
    LLMClient,
    LLMError,
    LLMRateLimitError,
    LLMTimeoutError,
    OpenAICompatClient,
    ToolMessage,
    ToolResult,
    ToolSpec,
    UserMessage,
)

# The SDKs use httpx2, which respx can't mock, so tests plug in httpx2's own mock transport.
type Reply = tuple[int, dict[str, Any]]
TOOL = ToolSpec(name="submit_review", description="Submit.", input_schema={"type": "object"})

OPENAI_REPLY: dict[str, Any] = {
    "id": "x",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [
        {
            "index": 0,
            "finish_reason": "tool_calls",
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "submit_review", "arguments": '{"a": 1}'},
                        "extra_content": {"google": {"thought_signature": "sig"}},
                    }
                ],
            },
        }
    ],
    "usage": {"prompt_tokens": 12, "completion_tokens": 3, "total_tokens": 15},
}
ANTHROPIC_REPLY: dict[str, Any] = {
    "id": "msg_1",
    "type": "message",
    "role": "assistant",
    "model": "m",
    "stop_reason": "tool_use",
    "stop_sequence": None,
    "content": [
        {"type": "thinking", "thinking": "", "signature": "sig"},
        {"type": "text", "text": "Done."},
        {"type": "tool_use", "id": "c1", "name": "submit_review", "input": {"a": 1}},
    ],
    "usage": {"input_tokens": 12, "output_tokens": 3},
}


def transport(sent: list[dict[str, Any]], *replies: Reply) -> httpx2.MockTransport:
    queue = list(replies)

    def handle(request: httpx2.Request) -> httpx2.Response:
        sent.append(json.loads(request.content))
        status, body = queue.pop(0) if len(queue) > 1 else queue[0]
        return httpx2.Response(status, json=body)

    return httpx2.MockTransport(handle)


def openai_client(sent: list[dict[str, Any]], *replies: Reply) -> LLMClient:
    http = openai.DefaultHttpxClient(transport=transport(sent, *replies))
    sdk = openai.OpenAI(api_key="k", base_url="https://llm.test/v1", http_client=http)
    return OpenAICompatClient("m", sdk.with_options(max_retries=0))


def anthropic_client(sent: list[dict[str, Any]], *replies: Reply) -> LLMClient:
    http = anthropic.DefaultHttpxClient(transport=transport(sent, *replies))
    sdk = anthropic.Anthropic(api_key="k", base_url="https://llm.test", http_client=http)
    return AnthropicClient("m", sdk.with_options(max_retries=0))


type Factory = Callable[..., LLMClient]
BOTH = pytest.mark.parametrize(
    ("factory", "reply"),
    [(openai_client, OPENAI_REPLY), (anthropic_client, ANTHROPIC_REPLY)],
    ids=["openai", "anthropic"],
)


@BOTH
def test_completion_is_mapped(factory: Factory, reply: dict[str, Any]) -> None:
    sent: list[dict[str, Any]] = []
    done = factory(sent, (200, reply)).complete("sys", [UserMessage(text="hi")], [TOOL], 500)
    assert [(c.id, c.name, json.loads(c.arguments)) for c in done.tool_calls] == [
        ("c1", "submit_review", {"a": 1})
    ]
    assert (done.usage.input_tokens, done.usage.output_tokens) == (12, 3)
    assert not done.truncated
    assert sent[0]["model"] == "m"
    assert sent[0]["max_tokens"] == 500
    assert "tool_choice" not in sent[0]  # forcing a tool is an error on current Claude models


def test_openai_replays_the_turn_with_its_thought_signature() -> None:
    sent: list[dict[str, Any]] = []
    client = openai_client(sent, (200, OPENAI_REPLY))
    first = client.complete("sys", [UserMessage(text="hi")], [TOOL], 500)
    result = ToolMessage(results=[ToolResult(call_id="c1", content="bad", is_error=True)])
    client.complete("sys", [UserMessage(text="hi"), first.message, result], [TOOL], 500)
    system, user, assistant, tool = sent[1]["messages"]
    assert system == {"role": "system", "content": "sys"}
    assert user == {"role": "user", "content": "hi"}
    assert assistant["tool_calls"] == OPENAI_REPLY["choices"][0]["message"]["tool_calls"]
    assert tool == {"role": "tool", "tool_call_id": "c1", "content": "bad"}


def test_anthropic_replays_the_turn_with_its_thinking_block() -> None:
    sent: list[dict[str, Any]] = []
    client = anthropic_client(sent, (200, ANTHROPIC_REPLY))
    first = client.complete("sys", [UserMessage(text="hi")], [TOOL], 500)
    result = ToolMessage(results=[ToolResult(call_id="c1", content="bad", is_error=True)])
    client.complete("sys", [UserMessage(text="hi"), first.message, result], [TOOL], 500)
    assert sent[1]["system"] == "sys"
    _, assistant, tool = sent[1]["messages"]
    assert assistant == {"role": "assistant", "content": ANTHROPIC_REPLY["content"]}
    assert tool["content"] == [
        {"type": "tool_result", "tool_use_id": "c1", "content": "bad", "is_error": True}
    ]


@BOTH
def test_rate_limit_is_reported(factory: Factory, reply: dict[str, Any]) -> None:
    client = factory([], (429, {"error": {"message": "slow down"}}))
    with pytest.raises(LLMRateLimitError, match="rate limit"):
        client.complete("sys", [UserMessage(text="hi")], [], 500)


@BOTH
def test_http_error_does_not_quote_the_provider(factory: Factory, reply: dict[str, Any]) -> None:
    client = factory([], (401, {"error": {"message": "bad key sk-secret"}}))
    with pytest.raises(LLMError, match="check LLM_API_KEY") as caught:
        client.complete("sys", [UserMessage(text="hi")], [], 500)
    assert "sk-secret" not in str(caught.value)


def test_anthropic_refusal_is_an_error() -> None:
    client = anthropic_client([], (200, ANTHROPIC_REPLY | {"stop_reason": "refusal"}))
    with pytest.raises(LLMError, match="declined"):
        client.complete("sys", [UserMessage(text="hi")], [], 500)


def test_openai_empty_choices_is_an_error() -> None:
    client = openai_client([], (200, OPENAI_REPLY | {"choices": []}))
    with pytest.raises(LLMError, match="empty"):
        client.complete("sys", [UserMessage(text="hi")], [], 500)


def test_openai_web_page_instead_of_json_is_an_error() -> None:
    page = httpx2.MockTransport(lambda _: httpx2.Response(200, html="<html></html>"))
    http = openai.DefaultHttpxClient(transport=page)
    sdk = openai.OpenAI(api_key="k", base_url="https://llm.test", http_client=http)
    with pytest.raises(LLMError, match="LLM_BASE_URL"):
        OpenAICompatClient("m", sdk).complete("sys", [UserMessage(text="hi")], [], 500)


def test_timeout_is_reported() -> None:
    def hang(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ReadTimeout("slow", request=request)

    http = openai.DefaultHttpxClient(transport=httpx2.MockTransport(hang))
    sdk = openai.OpenAI(api_key="k", base_url="https://llm.test", http_client=http, max_retries=0)
    with pytest.raises(LLMTimeoutError, match="in time"):
        OpenAICompatClient("m", sdk).complete("sys", [UserMessage(text="hi")], [], 500)


@pytest.mark.parametrize("effort", [None, "medium"])
def test_reasoning_effort_is_sent_only_if_set(effort: Any) -> None:
    sent: list[dict[str, Any]] = []
    http = openai.DefaultHttpxClient(transport=transport(sent, (200, OPENAI_REPLY)))
    sdk = openai.OpenAI(api_key="k", base_url="https://llm.test", http_client=http)
    OpenAICompatClient("m", sdk, effort).complete("sys", [UserMessage(text="hi")], [], 500)
    assert sent[0].get("reasoning_effort") == effort
    assert ("reasoning_effort" in sent[0]) is (effort is not None)
