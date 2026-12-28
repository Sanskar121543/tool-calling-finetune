"""Exercise 3: the batching scheduler. Check yourself with:

    $env:SCHEDULER_MODULE = "exercises.scheduler"; pytest tests/test_scheduler.py
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Callable


@dataclass(eq=False)
class Request:
    prompt: list
    max_tokens: int
    stop: frozenset = frozenset()
    on_token: Callable = lambda request, token: None
    on_done: Callable = lambda request: None
    output: list = field(default_factory=list)
    finish_reason: str | None = None  # "stop" or "length"


class Scheduler:
    """mode: "sequential", "static" or "continuous".

    backend keeps one row per running request, in the order you track them:
        prefill(prompts) -> first token of each new row, appended at the end
        decode(tokens)   -> next token of every row
        keep(rows)       -> drop all other rows
    """

    def __init__(self, backend, mode="continuous", max_batch=16):
        self.backend = backend
        self.mode = mode
        self.max_batch = max_batch
        self.waiting = deque()
        self.active = []

    def submit(self, request):
        raise NotImplementedError

    @property
    def idle(self):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError
