"""Optional checkpoint test against Kiln's uncached C++ forward pass."""

import os
from pathlib import Path

import numpy as np
import pytest

from kiln_py.api.real_checkpoint import load_real_model_and_tokenizer
from kiln_py.runtime.batching import Row


@pytest.mark.skipif(not os.getenv("KILN_BATCH_TEST_CHECKPOINT"), reason="needs Llama weights")
def test_mixed_batch_logits_and_reused_slot():
    from kiln_py.runtime.torch_batch import TorchBatch

    checkpoint = Path(os.environ["KILN_BATCH_TEST_CHECKPOINT"])
    model = TorchBatch(checkpoint, os.getenv("KILN_BATCH_TEST_DEVICE", "cpu"), 4, 256)
    reference, tokenizer = load_real_model_and_tokenizer(checkpoint, "cpu")
    a = tokenizer.encode("The city of Paris is in")
    b = tokenizer.encode("The capital of Japan is")
    steps = [
        ([Row(2, 0, a), Row(0, 0, b[:2])], [a, b[:2]]),
        ([Row(0, 2, b[2:]), Row(2, len(a), [5])], [b, a + [5]]),
        ([Row(2, 0, [7]), Row(0, len(b), [3])], [[7], b + [3]]),
    ]
    for rows, sequences in steps:
        for actual, tokens in zip(model.forward(rows), sequences, strict=True):
            expected = reference.forward(np.array(tokens, dtype=np.int32))[-1]
            np.testing.assert_allclose(actual, expected, atol=5e-4, rtol=1e-4)
            assert actual.argmax() == expected.argmax()
