import importlib
import os

import pytest

# Set SCHEDULER_MODULE=exercises.scheduler to run these tests against your own rewrite.
module = importlib.import_module(os.environ.get("SCHEDULER_MODULE", "toolcall.serve.scheduler"))
Request, Scheduler = module.Request, module.Scheduler

STOP = 0


class CountingBackend:
    """Each row counts down from its prompt's first number, so outputs are predictable."""

    def __init__(self):
        self.rows, self.batch_sizes = [], []

    def prefill(self, prompts):
        first = [p[0] - 1 for p in prompts]
        self.rows += first
        return first

    def decode(self, tokens):
        # A finished row in a static batch keeps repeating its last (stop) token.
        in_step = len(tokens) == len(self.rows) and all(t in (row, STOP) for t, row in zip(tokens, self.rows))
        assert in_step, "scheduler and backend rows are out of step"
        self.batch_sizes.append(len(tokens))
        self.rows = [t - 1 for t in tokens]
        return list(self.rows)

    def keep(self, rows):
        self.rows = [self.rows[i] for i in rows]


def run(mode, lengths, max_batch=2):
    backend = CountingBackend()
    scheduler = Scheduler(backend, mode, max_batch)
    requests = [Request(prompt=[n], max_tokens=100, stop=frozenset({STOP})) for n in lengths]
    finished = []
    for request in requests:
        request.on_done = finished.append
        scheduler.submit(request)
    steps = 0
    while not scheduler.idle:
        scheduler.step()
        steps += 1
        assert steps < 500
    return requests, backend, finished, steps


@pytest.mark.parametrize("mode", ["sequential", "static", "continuous"])
def test_every_mode_gives_each_request_the_same_output(mode):
    requests, *_ = run(mode, [3, 7, 2, 5, 4])
    assert [r.output for r in requests] == [list(range(n - 1, -1, -1)) for n in [3, 7, 2, 5, 4]]
    assert all(r.finish_reason == "stop" for r in requests)


def test_sequential_never_batches():
    _, backend, _, _ = run("sequential", [3, 3, 3])
    assert set(backend.batch_sizes) == {1}


def test_continuous_refills_a_slot_before_the_batch_is_done():
    requests, _, finished, _ = run("continuous", [10, 2, 2])
    assert finished.index(requests[2]) < finished.index(requests[0])


def test_static_waits_for_the_whole_batch():
    requests, _, finished, _ = run("static", [10, 2, 2])
    assert finished.index(requests[2]) > finished.index(requests[0])


def test_continuous_needs_fewer_steps_than_static():
    lengths = [12, 2, 2, 2, 2, 2]
    assert run("continuous", lengths)[3] < run("static", lengths)[3]


def test_length_limit():
    scheduler = Scheduler(CountingBackend(), "continuous", 2)
    request = Request(prompt=[50], max_tokens=3, stop=frozenset({STOP}))
    scheduler.submit(request)
    while not scheduler.idle:
        scheduler.step()
    assert request.output == [49, 48, 47] and request.finish_reason == "length"
