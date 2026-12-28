"""Decides which requests run together. It knows nothing about models or HTTP.

    sequential  one request at a time
    static      fill a batch, run it until every request in it has finished
    continuous  refill a slot as soon as its request finishes

The backend holds one row of state per running request, in the same order as
`Scheduler.active`:
    prefill(prompts) -> first token of each new row, appended at the end
    decode(tokens)   -> next token of every row
    keep(rows)       -> drop all other rows
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

MODES = ("sequential", "static", "continuous")


@dataclass(eq=False)
class Request:
    prompt: list
    max_tokens: int
    stop: frozenset = frozenset()
    on_token: Callable = lambda request, token: None
    on_done: Callable = lambda request: None
    output: list = field(default_factory=list)
    finish_reason: str | None = None


class Scheduler:
    def __init__(self, backend, mode="continuous", max_batch=16, max_prefill=None):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.backend = backend
        self.mode = mode
        self.max_batch = 1 if mode == "sequential" else max_batch
        # Admitting many prompts at once stalls every running request for longer.
        self.max_prefill = max_prefill or self.max_batch
        self.waiting = deque()
        self.active = []

    def submit(self, request):
        self.waiting.append(request)

    @property
    def idle(self):
        return not self.waiting and not self.active

    def step(self):
        """One token for every running request, then admit new ones."""
        if self.active:
            tokens = self.backend.decode([r.output[-1] for r in self.active])
            self._record(self.active, tokens)
        self._admit()

    def _free_slots(self):
        if self.mode == "static" and self.active:
            return 0
        return self.max_batch - len(self.active)

    def _admit(self):
        count = min(self._free_slots(), self.max_prefill if self.mode == "continuous" else self.max_batch,
                    len(self.waiting))
        if count <= 0:
            return
        new = [self.waiting.popleft() for _ in range(count)]
        tokens = self.backend.prefill([r.prompt for r in new])
        self.active += new
        self._record(new, tokens)

    def _record(self, requests, tokens):
        for request, token in zip(requests, tokens):
            if request.finish_reason:
                continue  # a finished row still computed in a static batch
            request.output.append(token)
            request.on_token(request, token)
            if token in request.stop:
                request.finish_reason = "stop"
            elif len(request.output) >= request.max_tokens:
                request.finish_reason = "length"
            if request.finish_reason:
                request.on_done(request)
        self._release()

    def _release(self):
        running = [i for i, r in enumerate(self.active) if not r.finish_reason]
        if len(running) == len(self.active):
            return
        # A static batch keeps finished rows until the whole batch is done, which is its cost.
        if self.mode == "static" and running:
            return
        self.backend.keep(running)
        self.active = [self.active[i] for i in running]
