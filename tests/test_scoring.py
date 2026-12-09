import hashlib
import json
from pathlib import Path
from typing import Any

from conftest import CopyExampleFeature
from fakes import EXAMPLE_JUDGE_MODEL, ScriptedLLM, golden_case, judge_reply, model_reply

from evalgate.run import run_feature


def run_and_read_record(config: Path, llm: ScriptedLLM, out_dir: Path) -> dict[str, Any]:
    record_path = run_feature(config, llm=llm, out_dir=out_dir)
    record: dict[str, Any] = json.loads(record_path.read_text())
    return record


def scores_by_type(case: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {score["type"]: score for score in case["scores"]}


def test_the_judge_rates_the_summary_and_the_record_holds_its_rating_and_prompt_version(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature(
        [golden_case("b-1", "Double charge", "billing", summary="Charged twice, wants a refund.")]
    )
    llm = ScriptedLLM(
        {"Double charge": model_reply("billing", "Customer was billed two times.")},
        judge_replies_by_message_snippet={
            "Customer was billed two times.": judge_reply(4, "Misses the refund request."),
        },
    )

    record = run_and_read_record(config, llm, tmp_path / "runs")
    judge_prompt = config.parent / "judge_prompts" / "summary-v1.yaml"

    judge_score = scores_by_type(record["cases"][0])["judge"]
    assert judge_score["scorer"] == "judge:summary"
    assert judge_score["blocking"] is True
    assert judge_score["rating"] == 4
    assert judge_score["justification"] == "Misses the refund request."
    assert judge_score["passed"] is True
    assert record["judges"] == [
        {
            "scorer": "judge:summary",
            "model": EXAMPLE_JUDGE_MODEL,
            "prompt_version": "summary-v1",
            "prompt_hash": hashlib.sha256(judge_prompt.read_bytes()).hexdigest(),
        }
    ]


def test_a_case_with_the_right_category_fails_when_the_judge_rates_the_summary_below_3(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature(
        [
            golden_case("b-1", "Double charge", "billing"),
            golden_case("b-2", "Refund please", "billing"),
        ]
    )
    llm = ScriptedLLM(
        {
            "Double charge": model_reply("billing", "Vague summary."),
            "Refund please": model_reply("billing", "Good enough summary."),
        },
        judge_replies_by_message_snippet={
            "Vague summary.": judge_reply(2, "Does not say what the customer wants."),
            "Good enough summary.": judge_reply(3),
        },
    )

    vague, good_enough = run_and_read_record(config, llm, tmp_path / "runs")["cases"]

    assert scores_by_type(vague)["exact_match"]["passed"] is True
    assert scores_by_type(vague)["judge"]["passed"] is False
    assert vague["passed"] is False
    assert good_enough["passed"] is True


def test_a_judge_output_that_cannot_be_validated_fails_the_case_with_the_reason(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature([golden_case("b-1", "Double charge", "billing")])
    llm = ScriptedLLM(
        {"Double charge": model_reply("billing")},
        judge_replies_by_message_snippet={"Double charge": judge_reply(7)},
    )

    case = run_and_read_record(config, llm, tmp_path / "runs")["cases"][0]

    judge_score = scores_by_type(case)["judge"]
    assert judge_score["rating"] is None
    assert "rating: Input should be less than or equal to 5" in judge_score["error"]
    assert case["passed"] is False


def test_latency_and_token_usage_are_recorded_for_every_case_and_never_decide_a_pass(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature(
        [
            golden_case("b-1", "Double charge", "billing"),
            golden_case("b-2", "Broken json", "billing"),
        ]
    )
    llm = ScriptedLLM(
        {"Double charge": model_reply("billing"), "Broken json": "not json"},
        input_tokens=900_000,
        output_tokens=500_000,
        latency_ms=600_000.0,
    )

    passing, broken = run_and_read_record(config, llm, tmp_path / "runs")["cases"]

    assert passing["passed"] is True

    for case in (passing, broken):
        scores = scores_by_type(case)
        assert scores["latency"] == {
            "type": "latency",
            "scorer": "latency",
            "blocking": False,
            "latency_ms": 600_000.0,
        }
        assert scores["token_usage"] == {
            "type": "token_usage",
            "scorer": "token_usage",
            "blocking": False,
            "input_tokens": 900_000,
            "output_tokens": 500_000,
        }

    assert broken["passed"] is False
    assert set(scores_by_type(broken)) == {"latency", "token_usage"}
