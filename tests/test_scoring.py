import os

import pytest

# Set SCORING_MODULE=exercises.scoring to run these tests against your own rewrite.
scoring = pytest.importorskip(os.environ.get("SCORING_MODULE", "toolcall.scoring"))

WEATHER = {"name": "get_weather", "parameters": {
    "type": "object", "required": ["city"],
    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}


def call(name, **arguments):
    body = ", ".join(f'"{k}": {v}' for k, v in arguments.items())
    return f'<tool_call>\n{{"name": "{name}", "arguments": {{{body}}}}}\n</tool_call>'


def gold(name, **accepted):
    return {"name": name, "arguments": accepted}


def record(*calls):
    return {"tools": [WEATHER], "gold": list(calls)}


def score(output, *calls):
    return scoring.score_example(output, record(*calls))


def test_exact_call_is_correct():
    assert score(call("get_weather", city='"Pune"'), gold("get_weather", city=["Pune"]))["correct"]


def test_string_match_ignores_case_and_spaces():
    assert score(call("get_weather", city='" pune "'), gold("get_weather", city=["Pune"]))["correct"]


def test_wrong_value_is_wrong_but_name_is_right():
    result = score(call("get_weather", city='"Delhi"'), gold("get_weather", city=["Pune"]))
    assert not result["correct"] and result["names_correct"] and result["decision_correct"]


def test_extra_argument_is_wrong():
    output = call("get_weather", city='"Pune"', days=3)
    assert not score(output, gold("get_weather", city=["Pune"]))["correct"]


def test_optional_argument_may_be_omitted():
    expected = gold("get_weather", city=["Pune"], days=[1, ""])
    assert score(call("get_weather", city='"Pune"'), expected)["correct"]


def test_missing_required_value_is_wrong():
    assert not score(call("get_weather"), gold("get_weather", city=["Pune"]))["correct"]


def test_order_of_parallel_calls_does_not_matter():
    output = call("get_weather", city='"Delhi"') + call("get_weather", city='"Pune"')
    assert score(output, gold("get_weather", city=["Pune"]), gold("get_weather", city=["Delhi"]))["correct"]


def test_repeated_call_does_not_cover_two_gold_calls():
    output = call("get_weather", city='"Pune"') * 2
    assert not score(output, gold("get_weather", city=["Pune"]), gold("get_weather", city=["Delhi"]))["correct"]


def test_text_reply_is_correct_when_no_call_is_needed():
    assert score("I cannot do that.")["correct"]


def test_call_is_wrong_when_no_call_is_needed():
    result = score(call("get_weather", city='"Pune"'))
    assert not result["correct"] and not result["decision_correct"]


def test_broken_json_counts_as_a_malformed_attempt():
    result = score('<tool_call>\n{"name": "get_weather", </tool_call>')
    assert result["called"] and not result["well_formed"] and not result["correct"]


def test_schema_check_rejects_wrong_type_and_unknown_tool():
    expected = gold("get_weather", city=["Pune"], days=[2])
    assert not score(call("get_weather", city='"Pune"', days='"2"'), expected)["schema_valid"]
    assert not score(call("get_time"), expected)["schema_valid"]


def test_boolean_is_not_a_number():
    assert not scoring.values_match(True, 1)


def test_summary_uses_only_applicable_examples():
    summary = scoring.summarise([score("Hello"), score(call("get_weather", city='"Pune"'),
                                                       gold("get_weather", city=["Pune"]))])
    assert summary["exact_match"] == {"value": 1.0, "n": 2}
    assert summary["function_name_accuracy"]["n"] == 1
