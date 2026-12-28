"""Turn a record into the exact text the model reads and is trained to write."""
import json

BASE_MODEL = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
END = "<|im_end|>"


def render_prompt(tokenizer, record):
    return tokenizer.apply_chat_template(
        record["messages"],
        tools=[{"type": "function", "function": tool} for tool in record["tools"]],
        add_generation_prompt=True,
        enable_thinking=False,
        tokenize=False,
    )


def render_target(record):
    reference = record["reference"]
    if reference["calls"]:
        body = "\n".join(
            f"<tool_call>\n{json.dumps(call, ensure_ascii=False)}\n</tool_call>" for call in reference["calls"])
    else:
        body = reference["text"]
    return body + END
