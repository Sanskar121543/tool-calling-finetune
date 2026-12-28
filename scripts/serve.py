"""    python scripts/serve.py --mode continuous --model models/merged"""
import argparse

import torch
import uvicorn
from transformers import AutoModelForCausalLM, AutoTokenizer

from toolcall import runtime
from toolcall.prompting import BASE_MODEL
from toolcall.serve.app import Engine, create_app
from toolcall.serve.backend import TorchBackend
from toolcall.serve.scheduler import MODES, Scheduler

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=None, help="local merged model; base model if omitted")
    parser.add_argument("--mode", choices=MODES, default="continuous")
    parser.add_argument("--max-batch", type=int, default=16)
    parser.add_argument("--quantize", choices=["int8", "nf4"])
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    if args.model:
        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="cuda")
    else:
        tokenizer = runtime.load_tokenizer()
        model = runtime.load_model(args.quantize)

    backend = TorchBackend(model, tokenizer.pad_token_id)
    engine = Engine(Scheduler(backend, args.mode, args.max_batch))
    app = create_app(engine, tokenizer, args.model or BASE_MODEL)
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
