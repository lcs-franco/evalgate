import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from evalgate.contracts import InvalidOutputError, LLMClient, Message, PromptVersion, StructuredLLM
from evalgate.golden import Case
from evalgate.prompts import load_prompt_version
from evalgate.record import JudgeRecord
from evalgate.scorers import JudgeConfig, JudgeResult

JUDGE_PROMPTS_DIR = "judge_prompts"


class JudgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    case_input: dict[str, Any]
    expected: str
    output: str


class JudgeRating(BaseModel):
    rating: int = Field(ge=1, le=5)
    justification: str


@dataclass(frozen=True)
class Judge:
    config: JudgeConfig
    prompt: PromptVersion
    prompt_hash: str

    async def rate(self, case: Case, output: BaseModel, client: LLMClient) -> JudgeResult:
        messages: list[Message] = []

        for shot in self.prompt.few_shot:
            shot_input = JudgeInput.model_validate(shot.input)

            messages.append(Message(role="user", content=self._render(shot_input)))
            messages.append(Message(role="assistant", content=json.dumps(shot.output)))

        judge_input = JudgeInput(
            case_input=case.input.model_dump(mode="json"),
            expected=str(getattr(case.expected, self.config.field)),
            output=str(getattr(output, self.config.field)),
        )

        messages.append(Message(role="user", content=self._render(judge_input)))

        judge_llm = StructuredLLM(client, self.config.model)
        judge_rating: JudgeRating | None = None
        error_reason: str | None = None

        try:
            judge_rating = await judge_llm.generate(
                system=self.prompt.system_prompt, messages=messages, output_type=JudgeRating
            )
        except InvalidOutputError as error:
            error_reason = f"the judge's output is invalid: {error.reason}"

        rating = None if judge_rating is None else judge_rating.rating

        return JudgeResult(
            scorer=self.config.name,
            blocking=self.config.blocking,
            passed=rating is not None and rating >= self.config.min_rating,
            rating=rating,
            justification=None if judge_rating is None else judge_rating.justification,
            error=error_reason,
            input_tokens=judge_llm.usage.input_tokens,
            output_tokens=judge_llm.usage.output_tokens,
        )

    def record(self) -> JudgeRecord:
        return JudgeRecord(
            scorer=self.config.name,
            model=self.config.model,
            prompt_version=self.prompt.id,
            prompt_hash=self.prompt_hash,
        )

    def _render(self, judge_input: JudgeInput) -> str:
        field = self.config.field

        return (
            f"Input:\n{json.dumps(judge_input.case_input, indent=2)}\n\n"
            f"Expected {field}:\n{judge_input.expected}\n\n"
            f"Output {field}:\n{judge_input.output}"
        )


def load_judge(config: JudgeConfig, feature_dir: Path) -> Judge:
    prompt, prompt_hash = load_prompt_version(
        feature_dir / JUDGE_PROMPTS_DIR, config.prompt_version, JudgeInput, JudgeRating
    )

    return Judge(config=config, prompt=prompt, prompt_hash=prompt_hash)
