"""HTTP server with the same /v1/completions shape as vLLM, so one load test fits both."""
import asyncio
import json
import queue
import threading
import time

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from toolcall.serve.scheduler import Request


class Completion(BaseModel):
    prompt: str
    max_tokens: int = 256
    stream: bool = False
    ignore_eos: bool = False
    model: str | None = None
    temperature: float = 0.0


class Engine:
    """Runs the scheduler on its own thread so the GPU loop never blocks HTTP."""

    def __init__(self, scheduler, batch_wait_ms=5):
        self.scheduler = scheduler
        self.batch_wait = batch_wait_ms / 1000
        self.inbox = queue.Queue()
        threading.Thread(target=self._loop, daemon=True).start()

    def submit(self, request):
        self.inbox.put(request)

    def _loop(self):
        while True:
            if self.scheduler.idle:
                self.scheduler.submit(self.inbox.get())
                # Give requests arriving together a chance to share the first batch.
                if self.scheduler.mode != "sequential":
                    time.sleep(self.batch_wait)
            while not self.inbox.empty():
                self.scheduler.submit(self.inbox.get())
            try:
                self.scheduler.step()
            except Exception as error:
                self._fail_all(error)

    def _fail_all(self, error):
        print(f"batch failed: {error!r}", flush=True)
        for request in [*self.scheduler.active, *self.scheduler.waiting]:
            request.finish_reason = "error"
            request.on_done(request)
        self.scheduler.active.clear()
        self.scheduler.waiting.clear()
        self.scheduler.backend.keep([])


def create_app(engine, tokenizer, model_name, max_context=4096):
    app = FastAPI()
    stop = frozenset({tokenizer.convert_tokens_to_ids("<|im_end|>"), tokenizer.eos_token_id})

    @app.get("/health")
    def health():
        return {"status": "ok", "mode": engine.scheduler.mode}

    @app.post("/v1/completions")
    async def completions(body: Completion):
        if body.temperature != 0:
            raise HTTPException(400, "only greedy decoding (temperature 0) is supported")
        prompt = tokenizer(body.prompt, add_special_tokens=False)["input_ids"]
        if not prompt or body.max_tokens < 1 or len(prompt) + body.max_tokens > max_context:
            raise HTTPException(400, f"prompt plus max_tokens must be between 2 and {max_context} tokens")

        loop, events = asyncio.get_running_loop(), asyncio.Queue()

        def push(item):
            loop.call_soon_threadsafe(events.put_nowait, item)

        engine.submit(Request(
            prompt=prompt, max_tokens=body.max_tokens,
            stop=frozenset() if body.ignore_eos else stop,
            on_token=lambda request, token: push(("token", token)),
            on_done=lambda request: push(("done", request.finish_reason))))

        def response(text, reason, tokens=None):
            payload = {"object": "text_completion", "model": model_name,
                       "choices": [{"index": 0, "text": text, "finish_reason": reason}]}
            if tokens is not None:
                payload["usage"] = {"prompt_tokens": len(prompt), "completion_tokens": tokens,
                                    "total_tokens": len(prompt) + tokens}
            return payload

        async def pieces():
            output, sent = [], ""
            while True:
                kind, value = await events.get()
                if kind == "done":
                    if value == "error":
                        raise HTTPException(500, "generation failed")
                    yield "", value, len(output)
                    return
                output.append(value)
                text = tokenizer.decode([t for t in output if t not in stop])
                # Hold back half-decoded characters until the next token completes them.
                if not text.endswith("\ufffd"):
                    piece, sent = text[len(sent):], text
                    yield piece, None, len(output)

        if body.stream:
            async def sse():
                async for text, reason, count in pieces():
                    yield f"data: {json.dumps(response(text, reason, count if reason else None))}\n\n"
                yield "data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        text, reason, count = "", None, 0
        async for piece, reason, count in pieces():
            text += piece
        return response(text, reason, count)

    return app
