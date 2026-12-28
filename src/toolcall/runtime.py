"""Model loading, seeding and run metadata shared by the scripts."""
import platform
import subprocess
from pathlib import Path

import peft
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from toolcall.prompting import BASE_MODEL, BASE_REVISION
from toolcall.quantize import quantize_decoder

ROOT = Path(__file__).resolve().parents[2]


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, revision=BASE_REVISION)
    tokenizer.padding_side = "left"
    return tokenizer


def load_model(quantize=None, adapter=None, dtype=torch.bfloat16, path=None):
    """`path` is a local merged model; without it the pinned base model is loaded."""
    options = {"dtype": dtype, "device_map": "cuda"}
    if not path:
        options["revision"] = BASE_REVISION
    if quantize == "nf4":
        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    elif quantize == "int8":
        options["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    model = AutoModelForCausalLM.from_pretrained(path or BASE_MODEL, **options)
    if adapter:
        model = peft.PeftModel.from_pretrained(model, adapter)
    if quantize == "rtn4":
        quantize_decoder(model)
    return model


def environment():
    def git(*arguments):
        done = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    return {
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "peft": peft.__version__,
        "os": platform.platform(),
        "git_commit": git("rev-parse", "--short", "HEAD"),
        "uncommitted_code": bool(git("status", "--porcelain", "--", "src", "scripts")),
    }
