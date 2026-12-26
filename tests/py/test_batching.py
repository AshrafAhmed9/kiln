from collections import deque
from threading import Event

import numpy as np
import pytest

from kiln_py import _C
from kiln_py.runtime.batching import BatchService, Request, Row, Scheduler


def greedy():
    config = _C.SamplerConfig()
    config.temperature = 0
    return config


class Model:
    slots = 2
    context = 8

    def forward(self, rows):
        return np.eye(10, dtype=np.float32)[[row.tokens[-1] + 1 for row in rows]]


class Tokenizer:
    def encode(self, prompt):
        return [int(c) for c in prompt]


def test_refill_during_decode_and_chunked_prompt():
    scheduler = Scheduler(Model(), 2)
    a = Request([1], 3, greedy(), 0)
    b = Request([2], 1, greedy(), 0)
    c = Request([3, 4, 5], 2, greedy(), 0)
    pending = deque([a, b, c])
    scheduler.admit(pending)
    scheduler.step()
    scheduler.admit(pending)
    assert scheduler.active[0] is a and scheduler.active[1] is c
    scheduler.step()
    assert c.position == 2 and c.output.empty()
    scheduler.step()
    scheduler.step()
    assert not scheduler.active
    assert list(a.receive()) == [2, 3, 4]
    assert list(b.receive()) == [3]
    assert list(c.receive()) == [6, 7]


def test_cancel_active_and_pending_requests():
    scheduler = Scheduler(Model(), 2)
    a, b, c = (Request([i], 3, greedy(), 0) for i in range(3))
    scheduler.admit(deque([a]))
    scheduler.step()
    tokens = a.receive()
    assert next(tokens) == 1
    tokens.close()
    b.cancelled.set()
    scheduler.admit(deque([b, c]))
    assert scheduler.active == {0: c}


def test_arrival_during_forward_and_worker_recovery():
    entered, resume = Event(), Event()

    class BlockingModel(Model):
        def forward(self, rows):
            if not entered.is_set():
                entered.set()
                assert resume.wait(5)
                raise RuntimeError("failed step")
            return super().forward(rows)

    service = BatchService(BlockingModel(), Tokenizer(), 2)
    a = service.submit("1", 1, greedy(), 0)
    assert entered.wait(5)
    b = service.submit("2", 2, greedy(), 0)
    resume.set()
    with pytest.raises(RuntimeError, match="failed step"):
        next(a.receive())
    assert list(b.receive()) == [3, 4]


def test_invalid_request_does_not_start_worker():
    service = BatchService(Model(), Tokenizer(), 1)
    for prompt, limit in [("", 1), ("1", 0), ("12345678", 2)]:
        with pytest.raises(ValueError):
            service.submit(prompt, limit, greedy(), 0)
    assert not service.running
