"""LLM clients behind one small interface: Anthropic and any OpenAI-compatible API.

Retries (429, 5xx, network) with backoff and Retry-After are done by the SDKs, see `cli.build_llm`.
"""

import json
from typing import Any, Protocol

import anthropic
import openai
from openai.types.chat import ChatCompletion
from pydantic import BaseModel

from ai_reviewer.config import ReasoningEffort
from ai_reviewer.models import Usage


class LLMError(Exception):
    """The model call failed. Messages are safe to show in a PR comment."""


class LLMRateLimitError(LLMError):
    def __init__(self) -> None:
        super().__init__("LLM rate limit reached — try later or configure a paid provider")


class LLMTimeoutError(LLMError):
    def __init__(self) -> None:
        super().__init__("the LLM did not answer in time — try again later")


class ToolSpec(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: str  # raw JSON, validated by the tool's input model


class ToolResult(BaseModel):
    call_id: str
    content: str
    is_error: bool = False


class UserMessage(BaseModel):
    text: str


class AssistantMessage(BaseModel):
    """A model turn in the provider's own format.

    Replayed unchanged: both Claude (thinking blocks) and Gemini (thought signatures) attach data
    to a turn that must come back intact with the tool results.
    """

    raw: Any


class ToolMessage(BaseModel):
    """Results for every tool call of the preceding assistant turn."""

    results: list[ToolResult]


type Message = UserMessage | AssistantMessage | ToolMessage


class Completion(BaseModel):
    message: AssistantMessage
    text: str = ""
    tool_calls: list[ToolCall] = []
    truncated: bool = False  # stopped at max_tokens
    usage: Usage = Usage()


class LLMClient(Protocol):
    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> Completion: ...


class AnthropicClient:
    """Claude through the official SDK."""

    def __init__(self, model: str, client: anthropic.Anthropic) -> None:
        self._model = model
        self._client = client

    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> Completion:
        # tool_choice stays "auto": current Claude models reject forced tool use.
        try:
            response = self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[_to_anthropic(message) for message in messages],
                tools=[
                    {"name": t.name, "description": t.description, "input_schema": t.input_schema}
                    for t in tools
                ]
                or anthropic.omit,
            )
        except anthropic.RateLimitError as exc:
            raise LLMRateLimitError from exc
        except anthropic.APIStatusError as exc:
            raise _status_error(exc.status_code) from exc
        except anthropic.APITimeoutError as exc:
            raise LLMTimeoutError from exc
        except anthropic.APIError as exc:
            raise LLMError(f"LLM request failed ({type(exc).__name__})") from exc
        if response.stop_reason == "refusal":
            raise LLMError("the model declined to review this change")
        return Completion(
            message=AssistantMessage(
                raw=[
                    block.model_dump(mode="json", exclude_unset=True) for block in response.content
                ]
            ),
            text="".join(block.text for block in response.content if block.type == "text"),
            tool_calls=[
                ToolCall(id=block.id, name=block.name, arguments=json.dumps(block.input))
                for block in response.content
                if block.type == "tool_use"
            ],
            truncated=response.stop_reason == "max_tokens",
            usage=Usage(
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            ),
        )


class OpenAICompatClient:
    """Any API that speaks OpenAI chat completions: Gemini, Ollama, NVIDIA, Groq, OpenAI…"""

    def __init__(
        self, model: str, client: openai.OpenAI, reasoning_effort: ReasoningEffort | None = None
    ) -> None:
        self._model = model
        self._reasoning_effort = reasoning_effort
        self._client = client

    def complete(
        self, system: str, messages: list[Message], tools: list[ToolSpec], max_tokens: int
    ) -> Completion:
        converted: list[Any] = [{"role": "system", "content": system}]
        for message in messages:
            converted.extend(_to_openai(message))
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                # Not max_completion_tokens: many compatible servers only know the older name.
                max_tokens=max_tokens,
                messages=converted,
                reasoning_effort=self._reasoning_effort or openai.omit,
                tools=[
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.input_schema,
                        },
                    }
                    for t in tools
                ]
                or openai.omit,  # an empty list is an error for some APIs
            )
        except openai.RateLimitError as exc:
            raise LLMRateLimitError from exc
        except openai.APIStatusError as exc:
            raise _status_error(exc.status_code) from exc
        except openai.APITimeoutError as exc:
            raise LLMTimeoutError from exc
        except openai.APIError as exc:
            raise LLMError(f"LLM request failed ({type(exc).__name__})") from exc
        # A wrong base URL can answer 200 with a web page, which the SDK hands back as a string.
        if not isinstance(response, ChatCompletion):
            raise LLMError("the LLM endpoint sent an unexpected reply — check LLM_BASE_URL")
        if not response.choices:
            raise LLMError("the LLM returned an empty response")
        choice = response.choices[0]
        usage = response.usage
        return Completion(
            message=AssistantMessage(raw=choice.message.model_dump(mode="json", exclude_none=True)),
            text=choice.message.content or "",
            tool_calls=[
                ToolCall(id=call.id, name=call.function.name, arguments=call.function.arguments)
                for call in choice.message.tool_calls or []
                if call.type == "function"
            ],
            truncated=choice.finish_reason == "length",
            usage=Usage(
                input_tokens=usage.prompt_tokens if usage else 0,
                output_tokens=usage.completion_tokens if usage else 0,
            ),
        )


def _status_error(status: int) -> LLMError:
    # Only the status: provider messages can quote the request, which holds repository code.
    hint = {
        401: " — check LLM_API_KEY",
        403: " — check LLM_API_KEY and its permissions",
        404: " — check LLM_MODEL and LLM_BASE_URL",
        413: " — lower LLM_MAX_INPUT_TOKENS",
    }.get(status, "")
    return LLMError(f"LLM request failed (HTTP {status}){hint}")


def _to_anthropic(message: Message) -> Any:
    match message:
        case UserMessage():
            return {"role": "user", "content": message.text}
        case AssistantMessage():
            return {"role": "assistant", "content": message.raw}
        case ToolMessage():
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": result.call_id,
                    "content": result.content,
                    "is_error": result.is_error,
                }
                for result in message.results
            ]
            return {"role": "user", "content": blocks}


def _to_openai(message: Message) -> list[Any]:
    match message:
        case UserMessage():
            return [{"role": "user", "content": message.text}]
        case AssistantMessage():
            return [message.raw]
        case ToolMessage():
            return [
                {"role": "tool", "tool_call_id": result.call_id, "content": result.content}
                for result in message.results
            ]
