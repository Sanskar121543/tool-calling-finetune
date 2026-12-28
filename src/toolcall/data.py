"""Turn each raw dataset into one shared record format.

A record is one decision point:
    {"id", "source", "tools": [schema], "messages": [...], "gold": [call]}
The last message is always from the user. "gold" is empty when the right move is
to answer in text. In "gold", every argument value is a list of accepted values.
"reference" holds the original assistant turn, used only for training.
"""
import ast
import json
import random
import re

_TYPE_NAMES = {"dict": "object", "float": "number", "int": "integer", "list": "array",
               "str": "string", "bool": "boolean", "tuple": "array"}


def normalise_schema(node):
    if isinstance(node, dict):
        return {k: (_TYPE_NAMES.get(v, v) if k == "type" and isinstance(v, str) else normalise_schema(v))
                for k, v in node.items() if not (k == "required" and v is None)}
    if isinstance(node, list):
        return [normalise_schema(v) for v in node]
    return node


def _tool(spec):
    spec = spec.get("function", spec)
    return {"name": spec["name"], "description": spec.get("description", ""),
            "parameters": normalise_schema(spec.get("parameters", {}))}


def _json_objects(text):
    """Every top-level JSON object found in a string, in order."""
    decoder, found, start = json.JSONDecoder(), [], text.find("{")
    while start != -1:
        try:
            obj, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            return None
        found.append(obj)
        start = text.find("{", end)
    return found


def _loads(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return None


def _record(source, index, tools, history, calls, text):
    names = {t["name"] for t in tools}
    if any(c["name"] not in names or not isinstance(c["arguments"], dict) for c in calls):
        return None
    if not calls and not text.strip():
        return None
    return {
        "id": f"{source}-{index}",
        "source": source,
        "tools": tools,
        "messages": history,
        "gold": [{"name": c["name"], "arguments": {k: [v] for k, v in c["arguments"].items()}} for c in calls],
        "reference": {"calls": calls, "text": "" if calls else text.strip()},
    }


def _pick_turn(turns, rng):
    """Choose one assistant turn that directly answers a user message."""
    options = [i for i in range(1, len(turns))
               if turns[i]["role"] == "assistant" and turns[i - 1]["role"] == "user"]
    return rng.choice(options) if options else None


_GLAIVE_TURN = re.compile(r"^(USER|ASSISTANT|FUNCTION RESPONSE):", re.M)
_GLAIVE_CALL = re.compile(r'^<functioncall>\s*\{\s*"name":\s*"([^"]+)",\s*"arguments":\s*\'(.*)\'\s*\}$', re.S)
_GLAIVE_ROLES = {"USER": "user", "ASSISTANT": "assistant", "FUNCTION RESPONSE": "tool"}


def glaive(rows, rng):
    for index, row in enumerate(rows):
        specs = _json_objects(row["system"])
        if not specs or not all("name" in s for s in specs):
            continue
        parts = _GLAIVE_TURN.split(row["chat"])[1:]
        turns = [{"role": _GLAIVE_ROLES[r], "content": c.replace("<|endoftext|>", "").strip()}
                 for r, c in zip(parts[::2], parts[1::2])]
        for turn in turns:
            match = _GLAIVE_CALL.match(turn["content"]) if turn["role"] == "assistant" else None
            if match:
                turn["calls"] = [{"name": match[1], "arguments": _loads(match[2])}]
                turn["content"] = ""
        chosen = _pick_turn(turns, rng)
        if chosen is None:
            continue
        target = turns[chosen]
        if "<functioncall>" in target["content"]:
            continue
        history = [_message(t) for t in turns[:chosen]]
        record = _record("glaive", index, [_tool(s) for s in specs], history,
                         target.get("calls", []), target["content"])
        if record:
            yield record


def _message(turn):
    message = {"role": turn["role"], "content": turn["content"]}
    if turn.get("calls"):
        message["tool_calls"] = [{"type": "function", "function": c} for c in turn["calls"]]
    return message


class _Literals(ast.NodeTransformer):
    VALUES = {"true": True, "false": False, "null": None}

    def visit_Name(self, node):
        return ast.Constant(self.VALUES[node.id]) if node.id in self.VALUES else node


def _closing_paren(text, start):
    depth, quote, i = 0, None, start
    while i < len(text):
        char = text[i]
        if quote:
            if char == "\\":
                i += 1
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def parse_bracket_calls(text, names):
    """Parse ToolACE's `[Tool Name(a="x", b=2), ...]`. Returns None if malformed."""
    text = text.strip()
    if not (text.startswith("[") and text.endswith("]")):
        return None
    body, calls = text[1:-1].strip(), []
    ordered = sorted(names, key=len, reverse=True)
    while body:
        name = next((n for n in ordered if body.startswith(n + "(")), None)
        if name is None:
            return None
        end = _closing_paren(body, len(name))
        if end == -1:
            return None
        try:
            tree = _Literals().visit(ast.parse(f"f({body[len(name) + 1:end]})", mode="eval")).body
            if tree.args:
                return None
            arguments = {kw.arg: ast.literal_eval(kw.value) for kw in tree.keywords}
        except (ValueError, SyntaxError, TypeError):
            return None
        calls.append({"name": name, "arguments": arguments})
        body = body[end + 1:].lstrip(", \n")
    return calls or None


def toolace(rows, rng):
    for index, row in enumerate(rows):
        system = row["system"]
        start = system.find("[{")
        if start == -1:
            continue
        try:
            specs, _ = json.JSONDecoder().raw_decode(system, start)
        except json.JSONDecodeError:
            continue
        if not all("name" in s.get("function", s) for s in specs):
            continue
        tools = [_tool(s) for s in specs]
        names = [t["name"] for t in tools]
        turns = []
        for turn in row["conversations"]:
            message = {"role": turn["from"], "content": turn["value"].strip()}
            if message["role"] == "assistant":
                calls = parse_bracket_calls(message["content"], names)
                if calls:
                    message = {"role": "assistant", "content": "", "calls": calls}
            turns.append(message)
        chosen = _pick_turn(turns, rng)
        if chosen is None:
            continue
        target = turns[chosen]
        if target["content"].startswith("["):
            continue
        record = _record("toolace", index, tools, [_message(t) for t in turns[:chosen]],
                         target.get("calls", []), target["content"])
        if record:
            yield record


_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


def hermes(rows, rng):
    for index, row in enumerate(rows):
        specs = _loads(row["tools"]) if isinstance(row["tools"], str) else row["tools"]
        if not specs:
            continue
        roles = {"human": "user", "gpt": "assistant", "tool": "tool"}
        turns = []
        for turn in row["conversations"]:
            if turn["from"] not in roles:
                continue
            message = {"role": roles[turn["from"]], "content": turn["value"].strip()}
            if message["role"] == "assistant" and "<tool_call>" in message["content"]:
                calls = [_loads(block) for block in _TOOL_CALL.findall(message["content"])]
                if calls and all(isinstance(c, dict) and "name" in c and "arguments" in c for c in calls):
                    message = {"role": "assistant", "content": "", "calls": calls}
            turns.append(message)
        chosen = _pick_turn(turns, rng)
        if chosen is None:
            continue
        target = turns[chosen]
        if "<tool_call>" in target["content"]:
            continue
        record = _record("hermes", index, [_tool(s) for s in specs], [_message(t) for t in turns[:chosen]],
                         target.get("calls", []), target["content"])
        if record:
            yield record


def bfcl(category, questions, answers):
    truth = {a["id"]: a["ground_truth"] for a in answers}
    for row in questions:
        gold = []
        for call in truth.get(row["id"], []):
            (name, arguments), = call.items()
            gold.append({"name": name, "arguments": arguments})
        yield {"id": row["id"], "source": f"bfcl_{category}", "tools": [_tool(f) for f in row["function"]],
               "messages": row["question"][0], "gold": gold}


CONVERTERS = {"glaive": glaive, "toolace": toolace, "hermes": hermes}


def convert(source, rows, seed=0):
    return CONVERTERS[source](rows, random.Random(f"{seed}-{source}"))
