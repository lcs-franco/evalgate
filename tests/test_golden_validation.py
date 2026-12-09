from pathlib import Path

import pytest
from conftest import CopyExampleFeature
from fakes import EXAMPLE_JUDGE_MODEL, ScriptedLLM, golden_case

from evalgate.errors import EvalgateConfigError
from evalgate.run import run_feature


def config_error_message(config: Path, out_dir: Path) -> str:
    with pytest.raises(EvalgateConfigError) as error:
        run_feature(config, llm=ScriptedLLM({}), out_dir=out_dir)
    assert not out_dir.exists(), "no run record is written for an invalid golden dataset"
    return str(error.value)


def test_duplicate_case_ids_are_config_error_message(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature(
        [
            golden_case("b-1", "One", "billing"),
            golden_case("t-1", "Two", "technical"),
            golden_case("b-1", "Three", "billing"),
        ]
    )

    message = config_error_message(config, tmp_path / "runs")

    assert "golden.yaml: invalid golden dataset" in message
    assert "case 3 ('b-1'): duplicate id, already used by case 1" in message


def test_missing_fields_are_config_error_message(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    no_why = golden_case("b-1", "One", "billing")
    del no_why["why"]
    no_summary = golden_case("b-2", "Two", "billing")
    del no_summary["expected"]["summary"]

    message = config_error_message(copy_example_feature([no_why, no_summary]), tmp_path / "runs")

    assert "case 1 ('b-1'): why: Field required" in message
    assert "case 2 ('b-2'): expected.summary: Field required" in message


def test_unknown_categories_are_config_error_message(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature(
        [golden_case("b-1", "One", "billing"), golden_case("r-1", "Two", "refunds")]
    )

    message = config_error_message(config, tmp_path / "runs")

    assert (
        "case 2 ('r-1'): expected.category: Input should be "
        "'billing', 'technical', 'account' or 'general'"
    ) in message
    assert "case 1" not in message


def test_a_judge_model_equal_to_the_feature_model_is_a_config_error(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature([golden_case("b-1", "One", "billing")], model=EXAMPLE_JUDGE_MODEL)

    message = config_error_message(config, tmp_path / "runs")

    assert (
        f"feature.yaml: scorer 'judge:summary': the judge model must differ from the"
        f" feature's model ({EXAMPLE_JUDGE_MODEL!r})"
    ) in message


@pytest.mark.parametrize("measurement", ["latency", "token_usage"])
def test_a_blocking_latency_or_token_usage_scorer_is_a_config_error(
    copy_example_feature: CopyExampleFeature, tmp_path: Path, measurement: str
) -> None:
    config = copy_example_feature(
        [golden_case("b-1", "One", "billing")],
        scorers=[
            {"type": "exact_match", "field": "category"},
            {"type": measurement, "blocking": True},
        ],
    )

    message = config_error_message(config, tmp_path / "runs")

    assert "latency and token usage are never blocking" in message


def test_a_judge_on_a_field_that_is_not_free_text_is_a_config_error(
    copy_example_feature: CopyExampleFeature, tmp_path: Path
) -> None:
    config = copy_example_feature(
        [golden_case("b-1", "One", "billing")],
        scorers=[
            {
                "type": "judge",
                "field": "category",
                "model": EXAMPLE_JUDGE_MODEL,
                "prompt_version": "summary-v1",
            }
        ],
    )

    message = config_error_message(config, tmp_path / "runs")

    assert "scorer 'judge:category': the judge rates free text, but 'category' is not a str" in (
        message
    )
