"""Replay the same eight-request burst with serial, fixed and continuous GPU batches."""

import argparse
import json
import statistics
import time
from collections import deque
from pathlib import Path

import torch

from kiln_py import _C
from kiln_py.runtime.batching import Request, Scheduler
from kiln_py.runtime.torch_batch import TorchBatch

PROMPTS = [
    "What is a cache?",
    "Write a short explanation of gravity for a child.",
    "The capital of Japan is",
    "Give three examples of concurrent programming in daily life.",
    "How does a neural network learn?",
    "When water freezes,",
    "Explain the difference between latency and throughput with an example.",
    "A good database index",
]
LIMITS = [32, 8, 16, 24, 8, 16, 24, 32]


def replay(model, prompts, mode):
    sampler = _C.SamplerConfig()
    sampler.temperature = 0
    requests = [Request(ids, n, sampler, 0) for ids, n in zip(prompts, LIMITS)]
    pending = deque(requests)
    scheduler = Scheduler(model, 8)
    stamps = [[] for _ in requests]
    tokens = [[] for _ in requests]
    sizes = []
    start = time.perf_counter()
    while pending or scheduler.active:
        if mode == "serial":
            if not scheduler.active:
                scheduler.admit(deque([pending.popleft()]))
        elif mode == "continuous" or not scheduler.active:
            scheduler.admit(pending)
        sizes.append(len(scheduler.active))
        scheduler.step()  # Includes logits copied back to the host and sampling.
        now = time.perf_counter() - start
        for i, req in enumerate(requests):
            if not req.output.empty():
                tokens[i].append(req.output.get_nowait())
                stamps[i].append(now)
    assert list(map(len, tokens)) == LIMITS
    gaps = [b - a for row in stamps for a, b in zip(row, row[1:])]
    return tokens, dict(
        mode=mode,
        steps=len(sizes),
        peak=max(sizes),
        output_tok_s=sum(LIMITS) / now,
        elapsed_s=now,
        median_first_ms=statistics.median(s[0] for s in stamps) * 1000,
        longest_gap_ms=max(gaps) * 1000,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", choices=["cuda", "mps"], required=True)
    args = parser.parse_args()
    tokenizer = _C.BpeTokenizer.load(str(args.checkpoint / "tokenizer.json"))
    prompts = [tokenizer.encode(p) for p in PROMPTS]
    model = TorchBatch(args.checkpoint, args.device, 4, 256)
    print(
        json.dumps(
            dict(
                torch=torch.__version__,
                device=str(model.cache.device),
                prompt_lengths=list(map(len, prompts)),
                output_lengths=LIMITS,
            )
        )
    )
    results = []
    baseline = None
    modes = ["serial", "fixed", "continuous"]
    for trial in range(7):
        # Warm up each mode, then rotate first position twice per mode.
        for mode in modes[trial % 3 :] + modes[: trial % 3]:
            tokens, metrics = replay(model, prompts, mode)
            if baseline is None:
                baseline = tokens
            if tokens != baseline:
                raise RuntimeError("greedy tokens differ from the serial run")
            if trial:
                results.append(metrics)
                print(json.dumps(dict(trial=trial, **metrics)), flush=True)
    for mode in modes:
        print(
            json.dumps(
                {
                    "mode": mode,
                    "median": {
                        key: statistics.median(r[key] for r in results if r["mode"] == mode)
                        for key in results[0]
                        if key != "mode"
                    },
                }
            )
        )


if __name__ == "__main__":
    main()
