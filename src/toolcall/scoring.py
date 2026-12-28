"""Score a model's raw text output against the gold calls."""
import json
import re

_BLOCK = re.compile(r"<tool_call>(.*?)(?:</tool_call>|\Z)", re.S)


def parse_output(text):
    """Return (calls, well_formed). A broken block still counts as an attempted call."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)
    calls, well_formed = [], True
    for block in _BLOCK.findall(text):
        try:
            call = json.loads(block.strip())
            name, arguments = call["name"], call.get("arguments", {})
            if not isinstance(name, str) or not isinstance(arguments, dict):
                raise ValueError
            calls.append({"name": name, "arguments": arguments})
        except (ValueError, KeyError, TypeError):
            well_formed = False
            calls.append({"name": None, "arguments": {}})
    return calls, well_formed


def values_match(predicted, expected):
    if isinstance(expected, bool) or isinstance(predicted, bool):
        return predicted is expected
    if isinstance(expected, (int, float)):
        return isinstance(predicted, (int, float)) and predicted == expected
    if isinstance(expected, str):
        return isinstance(predicted, str) and predicted.strip().casefold() == expected.strip().casefold()
    if isinstance(expected, list):
        return (isinstance(predicted, list) and len(predicted) == len(expected)
                and all(map(values_match, predicted, expected)))
    if isinstance(expected, dict):
        return (isinstance(predicted, dict) and predicted.keys() <= expected.keys()
                and all(_key_matches(predicted, key, value) for key, value in expected.items()))
    return predicted == expected


def _key_matches(predicted, key, expected):
    # BFCL nests lists of accepted values inside objects; "" means "may be omitted".
    options = expected if isinstance(expected, list) else [expected]
    if key not in predicted:
        return "" in options
    return values_match(predicted[key], expected) or any(values_match(predicted[key], o) for o in options)


def call_matches(predicted, gold):
    if predicted["name"] != gold["name"]:
        return False
    arguments, accepted = predicted["arguments"], gold["arguments"]
    if not arguments.keys() <= accepted.keys():
        return False
    for key, options in accepted.items():
        if key not in arguments:
            if "" not in options:
                return False
        elif not any(values_match(arguments[key], option) for option in options):
            return False
    return True


def calls_match(predicted, gold):
    """True if the calls pair off one-to-one, in any order."""
    if len(predicted) != len(gold):
        return False
    if not predicted:
        return True
    first, rest = predicted[0], predicted[1:]
    return any(call_matches(first, g) and calls_match(rest, gold[:i] + gold[i + 1:])
               for i, g in enumerate(gold))


_JSON_TYPES = {"string": str, "integer": int, "number": (int, float),
               "boolean": bool, "array": list, "object": dict}


def schema_valid(call, tools):
    """Does the call name a real tool, fill required arguments and use the right types?"""
    tool = next((t for t in tools if t["name"] == call["name"]), None)
    if tool is None:
        return False
    parameters = tool.get("parameters") or {}
    properties = parameters.get("properties") or {}
    if any(key not in call["arguments"] for key in parameters.get("required") or []):
        return False
    for key, value in call["arguments"].items():
        if key not in properties:
            return False
        kind = properties[key].get("type")
        expected = _JSON_TYPES.get(kind) if isinstance(kind, str) else None
        if expected and (not isinstance(value, expected)
                         or (isinstance(value, bool) and kind in ("integer", "number"))):
            return False
    return True


def score_example(output, record):
    calls, well_formed = parse_output(output)
    gold = record["gold"]
    result = {
        "correct": well_formed and calls_match(calls, gold),
        "decision_correct": bool(calls) == bool(gold),
        "called": bool(calls),
        "should_call": bool(gold),
    }
    if gold:
        result["names_correct"] = sorted(str(c["name"]) for c in calls) == sorted(c["name"] for c in gold)
    if calls:
        result["well_formed"] = well_formed
        result["schema_valid"] = well_formed and all(schema_valid(c, record["tools"]) for c in calls)
    return result


def summarise(results):
    """Each rate is taken over the examples where that check applies."""
    def rate(key, rows):
        values = [r[key] for r in rows if key in r]
        return {"value": round(sum(values) / len(values), 4), "n": len(values)} if values else None

    return {
        "exact_match": rate("correct", results),
        "call_or_not_accuracy": rate("decision_correct", results),
        "function_name_accuracy": rate("names_correct", results),
        "exact_match_when_call_needed": rate("correct", [r for r in results if r["should_call"]]),
        "no_call_accuracy": rate("correct", [r for r in results if not r["should_call"]]),
        "well_formed_calls": rate("well_formed", results),
        "schema_valid_calls": rate("schema_valid", results),
    }
