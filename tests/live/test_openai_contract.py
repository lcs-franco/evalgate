import asyncio
from pathlib import Path

import pytest
from pydantic import BaseModel

from evalgate.config import load_config
from evalgate.contracts import LLMRequest, Message
from evalgate.judge import JudgeRating
from evalgate.providers.openai import OpenAIClient
from evalgate.scorers import JudgeConfig

pytestmark = pytest.mark.live

EXAMPLE_CONFIG = (
    Path(__file__).parents[2] / "examples" / "support_email_classifier" / "feature.yaml"
)


class Answer(BaseModel):
    city: str
    country_code: str


def test_adapter_returns_raw_structured_output_with_tokens_and_latency() -> None:
    request = LLMRequest(
        model=load_config(EXAMPLE_CONFIG).model,
        system="Answer with the capital city and its ISO 3166-1 alpha-2 country code.",
        messages=(Message(role="user", content="What is the capital of France?"),),
        output_type=Answer,
    )

    response = asyncio.run(OpenAIClient().complete(request))

    answer = Answer.model_validate_json(response.raw_text)
    assert answer.country_code == "FR"
    assert response.input_tokens > 0
    assert response.output_tokens > 0
    assert response.latency_ms > 0


def test_the_judge_rating_schema_is_accepted_in_strict_mode() -> None:
    judge_model = next(
        scorer.model
        for scorer in load_config(EXAMPLE_CONFIG).scorers
        if isinstance(scorer, JudgeConfig)
    )
    request = LLMRequest(
        model=judge_model,
        system="Rate from 1 to 5 how well the output matches the expected text, and justify it.",
        messages=(
            Message(
                role="user",
                content="Expected:\nThe customer wants a refund.\n\nOutput:\nWants money back.",
            ),
        ),
        output_type=JudgeRating,
    )

    response = asyncio.run(OpenAIClient().complete(request))

    rating = JudgeRating.model_validate_json(response.raw_text)
    assert 1 <= rating.rating <= 5
    assert rating.justification
