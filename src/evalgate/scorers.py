from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class _ScorerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class ExactMatchConfig(_ScorerConfig):
    type: Literal["exact_match"]
    field: str
    blocking: bool = True

    @property
    def name(self) -> str:
        return f"exact_match:{self.field}"


class JudgeConfig(_ScorerConfig):
    type: Literal["judge"]
    field: str
    model: str
    prompt_version: str
    min_rating: int = Field(default=3, ge=1, le=5)
    blocking: bool = True

    @property
    def name(self) -> str:
        return f"judge:{self.field}"


class _MeasurementConfig(_ScorerConfig):
    blocking: bool = False

    @field_validator("blocking")
    @classmethod
    def _never_blocking(cls, blocking: bool) -> bool:
        if blocking:
            raise ValueError("latency and token usage are never blocking")

        return blocking


class LatencyConfig(_MeasurementConfig):
    type: Literal["latency"]


class TokenUsageConfig(_MeasurementConfig):
    type: Literal["token_usage"]


ScorerConfig = Annotated[
    ExactMatchConfig | JudgeConfig | LatencyConfig | TokenUsageConfig,
    Field(discriminator="type"),
]


class _PassFailResult(BaseModel):
    scorer: str
    blocking: bool
    passed: bool

    def fails_the_case(self) -> bool:
        return self.blocking and not self.passed


class ExactMatchResult(_PassFailResult):
    type: Literal["exact_match"] = "exact_match"


class JudgeResult(_PassFailResult):
    type: Literal["judge"] = "judge"
    rating: int | None
    justification: str | None
    error: str | None
    input_tokens: int
    output_tokens: int


class _MeasurementResult(BaseModel):
    blocking: Literal[False] = False

    def fails_the_case(self) -> bool:
        return False


class LatencyResult(_MeasurementResult):
    type: Literal["latency"] = "latency"
    scorer: Literal["latency"] = "latency"
    latency_ms: float


class TokenUsageResult(_MeasurementResult):
    type: Literal["token_usage"] = "token_usage"
    scorer: Literal["token_usage"] = "token_usage"
    input_tokens: int
    output_tokens: int


ScoreResult = Annotated[
    ExactMatchResult | JudgeResult | LatencyResult | TokenUsageResult,
    Field(discriminator="type"),
]
