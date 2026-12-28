"""Exercise 1: score a model's output. Check yourself with:

    $env:SCORING_MODULE = "exercises.scoring"; pytest tests/test_scoring.py
"""


def parse_output(text):
    """Return (calls, well_formed) from text holding <tool_call>{json}</tool_call> blocks."""
    raise NotImplementedError


def values_match(predicted, expected):
    """Ignore case and outer spaces in strings; never treat True as 1."""
    raise NotImplementedError


def call_matches(predicted, gold):
    """gold["arguments"] maps each name to a list of accepted values; "" means optional."""
    raise NotImplementedError


def calls_match(predicted, gold):
    """True if the two lists pair off one-to-one in any order."""
    raise NotImplementedError


def schema_valid(call, tools):
    raise NotImplementedError


def score_example(output, record):
    """Keys: correct, decision_correct, called, should_call, and when they apply
    names_correct, well_formed, schema_valid."""
    raise NotImplementedError


def summarise(results):
    """{metric: {"value": rate, "n": count}} over the examples each metric applies to."""
    raise NotImplementedError
