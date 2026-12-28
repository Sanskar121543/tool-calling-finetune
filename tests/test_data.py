import hashlib
import json
from pathlib import Path

import pytest

from toolcall import data

ROOT = Path(__file__).resolve().parents[1]


def load(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def tool_names(records):
    return {t["name"].lower() for r in records for t in r["tools"]}


def test_bracket_calls_with_spaces_and_quotes():
    calls = data.parse_bracket_calls('[Get Price(symbol="A(B), C", live=true), Get Price(symbol="D")]',
                                     ["Get Price"])
    assert [c["arguments"] for c in calls] == [{"symbol": "A(B), C", "live": True}, {"symbol": "D"}]


def test_malformed_bracket_calls_are_rejected():
    assert data.parse_bracket_calls("[Get Price(symbol=)]", ["Get Price"]) is None
    assert data.parse_bracket_calls("[Other(a=1)]", ["Get Price"]) is None


def test_test_files_match_their_recorded_hashes():
    manifest = json.loads((ROOT / "results" / "data_manifest.json").read_text())
    for name, expected in manifest["sha256"].items():
        assert hashlib.sha256((ROOT / "data" / "test" / name).read_bytes()).hexdigest() == expected, name


@pytest.mark.skipif(not (ROOT / "data" / "processed" / "train.jsonl").exists(), reason="run build_data.py")
def test_no_function_name_leaks_from_train_into_a_test_set():
    train = tool_names(load(ROOT / "data" / "processed" / "train.jsonl"))
    for name in ["unseen_tools.jsonl", "bfcl.jsonl", "call_decision.jsonl"]:
        assert not train & tool_names(load(ROOT / "data" / "test" / name)), name
