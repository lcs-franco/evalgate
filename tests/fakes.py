import json
from typing import Any

import yaml
from conftest import EXAMPLE_FEATURE_DIR

from evalgate.contracts import LLMRequest, LLMResponse

EXAMPLE_JUDGE_MODEL: str = next(
    scorer["model"]
    for scorer in yaml.safe_load((EXAMPLE_FEATURE_DIR / "feature.yaml").read_text())["scorers"]
    if scorer["type"] == "judge"
)


def model_reply(category: str, summary: str = "A summary.") -> str:
    return json.dumps({"category": category, "summary": summary})


def judge_reply(rating: int, justification: str = "Says what the expected summary says.") -> str:
    return json.dumps({"rating": rating, "justification": justification})


JUDGE_REPLY_WHEN_UNSCRIPTED = judge_reply(5)


class ScriptedLLM:
    def __init__(
        self,
        replies_by_message_snippet: dict[str, str],
        *,
        judge_replies_by_message_snippet: dict[str, str] | None = None,
        input_tokens: int = 120,
        output_tokens: int = 30,
        latency_ms: float = 42.0,
    ) -> None:
        self._replies_by_message_snippet = replies_by_message_snippet
        self._judge_replies_by_message_snippet = judge_replies_by_message_snippet
        self._input_tokens = input_tokens
        self._output_tokens = output_tokens
        self._latency_ms = latency_ms

    async def complete(self, request: LLMRequest) -> LLMResponse:
        last_message = request.messages[-1].content

        if request.model != EXAMPLE_JUDGE_MODEL:
            reply = _only_reply_for(last_message, self._replies_by_message_snippet)
        elif self._judge_replies_by_message_snippet is None:
            reply = JUDGE_REPLY_WHEN_UNSCRIPTED
        else:
            reply = _only_reply_for(last_message, self._judge_replies_by_message_snippet)

        return LLMResponse(
            raw_text=reply,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            latency_ms=self._latency_ms,
        )


def _only_reply_for(message: str, replies_by_message_snippet: dict[str, str]) -> str:
    matching_replies = [
        reply for snippet, reply in replies_by_message_snippet.items() if snippet in message
    ]

    if len(matching_replies) != 1:
        raise AssertionError(f"{len(matching_replies)} scripted replies for: {message!r}")

    return matching_replies[0]


def golden_case(
    case_id: str, subject: str, category: str, *, summary: str = "A summary.", **overrides: Any
) -> dict[str, Any]:
    return {
        "id": case_id,
        "input": {"subject": subject, "body": f"Body of {subject}."},
        "expected": {"category": category, "summary": summary},
        "expected_difficulty": "easy",
        "why": "exercises the pipeline",
        **overrides,
    }
