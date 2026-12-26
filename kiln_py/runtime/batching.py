"""Continuous batching with one worker owning the model and all KV slots."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field
from queue import SimpleQueue
from typing import Iterator, Protocol

import numpy as np

from kiln_py import _C


@dataclass
class Row:
    slot: int
    start: int
    tokens: list[int]


class BatchModel(Protocol):
    slots: int
    context: int

    def forward(self, rows: list[Row]) -> np.ndarray: ...


@dataclass
class Request:
    prompt: list[int]
    limit: int
    sampler: _C.SamplerConfig
    seed: int
    output: SimpleQueue[int | Exception] = field(default_factory=SimpleQueue)
    cancelled: threading.Event = field(default_factory=threading.Event)
    position: int = 0
    generated: int = 0
    last_token: int = 0

    def receive(self) -> Iterator[int]:
        try:
            for _ in range(self.limit):
                item = self.output.get()
                if isinstance(item, Exception):
                    raise item
                yield item
        finally:
            self.cancelled.set()


class Scheduler:
    """Advance at most one prompt chunk or one decode token per live slot."""

    def __init__(self, model: BatchModel, chunk_size: int):
        if chunk_size <= 0 or model.slots <= 0:
            raise ValueError("chunk size and slot count must be positive")
        self.model = model
        self.chunk_size = chunk_size
        self.active: dict[int, Request] = {}

    def admit(self, pending: deque[Request]) -> None:
        for slot, req in list(self.active.items()):
            if req.cancelled.is_set():
                del self.active[slot]
        for slot in range(self.model.slots):
            if slot in self.active:
                continue
            while pending:
                req = pending.popleft()
                if not req.cancelled.is_set():
                    self.active[slot] = req
                    break

    def step(self) -> None:
        rows = []
        for slot, req in self.active.items():
            start = req.position
            tokens = (
                req.prompt[start : start + self.chunk_size]
                if start < len(req.prompt)
                else [req.last_token]
            )
            rows.append(Row(slot, start, tokens))
        if not rows:
            return

        logits = self.model.forward(rows)
        for row, scores in zip(rows, logits, strict=True):
            req = self.active[row.slot]
            req.position += len(row.tokens)
            if req.position < len(req.prompt):
                continue
            req.last_token = _C.sample(scores, req.sampler, req.seed + req.generated)
            req.output.put(req.last_token)
            req.generated += 1
            if req.generated == req.limit:
                del self.active[row.slot]


class BatchService:
    def __init__(self, model: BatchModel, tokenizer: _C.BpeTokenizer, chunk_size: int):
        self.scheduler = Scheduler(model, chunk_size)
        self.tokenizer = tokenizer
        self.pending: deque[Request] = deque()
        self.lock = threading.Lock()
        self.running = False

    def submit(self, prompt: str, limit: int, sampler: _C.SamplerConfig, seed: int) -> Request:
        ids = self.tokenizer.encode(prompt)
        if not ids or limit <= 0:
            raise ValueError("prompt and output must contain at least one token")
        if len(ids) + limit - 1 > self.scheduler.model.context:
            raise ValueError("request exceeds the configured context length")
        if not 0 <= seed <= 2**32 - limit:
            raise ValueError("seed plus generation steps must fit in uint32")
        req = Request(ids, limit, sampler, seed)
        with self.lock:
            self.pending.append(req)
            if not self.running:
                self.running = True
                threading.Thread(target=self._run, name="kiln-batch").start()
        return req

    def _run(self) -> None:
        while True:
            with self.lock:
                self.scheduler.admit(self.pending)
                if not self.scheduler.active:
                    self.running = False
                    return
            try:
                self.scheduler.step()
            except Exception as exc:
                # Never continue with a partially updated cache.
                for req in self.scheduler.active.values():
                    req.output.put(exc)
                self.scheduler.active.clear()
