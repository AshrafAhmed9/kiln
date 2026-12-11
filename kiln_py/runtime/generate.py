"""Generation loop. The math is in the C++ model."""
from __future__ import annotations

from typing import Iterator

import numpy as np

from kiln_py import _C


def generate_stream(model, tokenizer, prompt: str, max_new_tokens: int,
                    sampler_config, seed: int = 0) -> Iterator[int]:
    """Yields new token ids (not the prompt's). The first call reads the whole prompt;
    after that only the newest token is passed and the KV cache holds the rest.
    """
    prompt_ids = tokenizer.encode(prompt)
    all_tokens = list(prompt_ids)
    prompt_array = np.array(prompt_ids, dtype=np.int32)

    # GPU model owns its cache; the CPU model needs one passed in.
    uses_gpu_cache = hasattr(model, "forward_cached")
    if uses_gpu_cache:
        logits = model.forward_cached(prompt_array, 0)
    else:
        config = model.config
        cache = _C.KVCache(config.n_layers, config.max_seq_len,
                           config.n_kv_heads, config.head_dim)
        logits = model.forward(prompt_array, 0, cache)

    for step in range(max_new_tokens):
        # last row = next-token logits
        next_token = _C.sample(logits[-1], sampler_config, seed + step)
        all_tokens.append(next_token)
        yield next_token

        one_token = np.array([next_token], dtype=np.int32)
        position = len(all_tokens) - 1
        if uses_gpu_cache:
            logits = model.forward_cached(one_token, position)
        else:
            logits = model.forward(one_token, position, cache)


def generate(model, tokenizer, prompt: str, max_new_tokens: int,
             sampler_config, seed: int = 0) -> str:
    """Same as generate_stream, joined into one string."""
    new_tokens = list(generate_stream(model, tokenizer, prompt, max_new_tokens,
                                      sampler_config, seed))
    # Tokens are bytes and may not be valid UTF-8 (random weights); replace, don't fail.
    return tokenizer.decode(new_tokens).decode("utf-8", errors="replace")
