"""CPU benchmark on a small model with random weights: decoding with a KV
cache vs recomputing the whole sequence at every step. It measures speed,
not answer quality. The numbers are timed by running the code, and the seed
is fixed so runs are repeatable. The GPU INT8 speed test is separate:
bench/int8_gemm_cuda_benchmark.cu.

Usage: PYTHONPATH=. python3 bench/run_benchmarks.py [--json out.json]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from kiln_py import _C


def _toy_config(vocab_size=1000, hidden=64, layers=4, heads=4, kv_heads=2,
                 head_dim=16, ffn=256, max_seq_len=256):
    config = _C.ModelConfig()
    config.vocab_size = vocab_size
    config.hidden_size = hidden
    config.n_layers = layers
    config.n_heads = heads
    config.n_kv_heads = kv_heads
    config.head_dim = head_dim
    config.ffn_hidden = ffn
    config.max_seq_len = max_seq_len
    config.rms_eps = 1e-5
    config.rope_theta = 10000.0
    return config


def bench_naive_vs_kv_cache(num_new_tokens: int = 20) -> dict:
    """Naive: every new token recomputes the ENTIRE sequence so far from
    scratch (no cache). KV cache: every new token only costs the work for
    that one new token. Both produce identical output (the KV-cache tests already
    prove that); this measures the real wall-clock cost of the
    optimization, not just that the code runs.
    """
    config = _toy_config()
    model = _C.Model.load_random(config, 1)
    prompt = list(range(5))

    # Naive: no cache at all -- recompute the whole growing sequence every step.
    context = list(prompt)
    start = time.perf_counter()
    for _ in range(num_new_tokens):
        tokens = np.array(context, dtype=np.int32)
        logits = model.forward(tokens)
        context.append(int(np.argmax(logits[-1])))
    naive_seconds = time.perf_counter() - start

    # KV cache: prefill once, then one new token per step.
    cache = _C.KVCache(config.n_layers, config.max_seq_len, config.n_kv_heads,
                        config.head_dim)
    tokens = np.array(prompt, dtype=np.int32)
    start = time.perf_counter()
    logits = model.forward(tokens, 0, cache)
    for i in range(num_new_tokens):
        next_token = int(np.argmax(logits[-1]))
        one = np.array([next_token], dtype=np.int32)
        logits = model.forward(one, len(prompt) + i, cache)
    cached_seconds = time.perf_counter() - start

    return {
        "naive_tokens_per_sec": num_new_tokens / naive_seconds,
        "cached_tokens_per_sec": num_new_tokens / cached_seconds,
        "speedup": naive_seconds / cached_seconds,
    }


SEED = 1234


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", help="also write the results to this file")
    args = parser.parse_args()

    print("Kiln benchmark -- CPU, toy (untrained) model, fixed seed", SEED)
    print("\n-- naive (no cache) vs KV cache: throughput --")
    result = bench_naive_vs_kv_cache()
    print(result)

    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
