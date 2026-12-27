# Who waits when a second prompt arrives?

**Kiln technical report · 27 December 2026 · Local replication**

The [cross-engine study](../documents/README.md) extends this experiment to
two different documents, two arrival points and llama.cpp.

Reading a 512-token document in eight chunks gave the ongoing answer more frequent
turns. Across both model sizes, all 20 paired comparisons showed a shorter worst
pause for that answer and a longer wait for the new document's first output.
The tradeoff was visible before HTTP delivery.

## Measured results

Each entry is a median across ten trials, in milliseconds. The worst pause
is the largest interval between consecutive token receipts from token 16 to 80.
The new request's clock starts immediately before the HTTP call.

| SmolLM2-Instruct | Tokens per step | Worst pause at client | Worst pause at server queue | New request to first token | Time left in ongoing answer |
|---|---:|---:|---:|---:|---:|
| 135M | Alone | 13.3 | 13.2 | N/A | 737 |
| 135M | 512 | 70.1 | 70.2 | 85.8 | 838 |
| 135M | 64 | 23.5 | 23.5 | 176.9 | 883 |
| 360M | Alone | 22.8 | 22.7 | N/A | 1,272 |
| 360M | 512 | 155.5 | 155.5 | 179.5 | 1,468 |
| 360M | 64 | 38.3 | 38.2 | 299.1 | 1,442 |

## How consistent was the difference?

For each block subtract the 512-token measurement from the 64-token measurement.
These are medians of paired differences with the full observed range in brackets.
A negative value means less waiting. The ranges describe these runs only.

| Model | Worst pause | New request to first token | Time left |
|---|---:|---:|---:|
| 135M | −47.8 [−105.8, −8.3] | +91.0 [+78.1, +129.5] | +4.4 [−769.6, +212.3] |
| 360M | −116.7 [−122.3, −116.0] | +119.6 [+102.6, +142.1] | −16.9 [−135.0, +40.8] |

Completion time was noisy, especially on 135M. All trials were retained.
A blanket claim that smaller chunks make the answer finish faster would be misleading.

## Where does the pause occur?

The scheduler advances each active request once per step. Processing all 512
prompt tokens in one step takes a longer turn. At 64 tokens per step, the
other request can advance between chunks, but the incoming prompt needs
eight steps before sampling its first output.

The server recorded each token just before enqueueing it after sampling.
The client recorded each streamed event on receipt. Both used the same
monotonic clock. For each overlapping trial, I compared the client's worst
interval with the server interval for the same token pair. The median absolute
difference was below 0.2 ms in every model and chunk combination, and the largest
was 2.61 ms. Most of the measured stall was already present at enqueue.
These timestamps cannot separate GPU execution from CPU scheduling and sampling.

## Study design and limits

The [original experiment](../stream-overlap.md) motivated the choice of 64 and
512. The [plan](protocol.md) preceded these runs. An HTTP client sent a seven-token
prompt and requested 80 tokens. On receipt of token 16 it sent a repeated sentence
of 512 tokens requesting eight output tokens. A control omitted the second request.
The client and Uvicorn server shared a process on localhost. Each condition
ran once per randomly ordered block after one warmup block. All output IDs
matched within each model and request type, and the new request's first token
arrived before the initial answer finished in all overlap trials.

This tests one prompt pair, one arrival point, one machine and one model family.
It establishes neither an optimal chunk size nor a perceived quality improvement.
It does not validate Vidur predictions for an A100. Independent replication on another machine and testing with real traffic remain open.

## Reproduce

Kiln bd5edcb plus the local benchmark changes, Apple M5, 16 GB, macOS 27.2.1,
PyTorch 2.14.1, FP32 Metal, CPU sampling, two slots of 1,024 positions.
The first line of each [135M](135.jsonl) and [360M](360.jsonl) file records
the exact Hugging Face checkpoint revision. Use a fresh process per model.
Run from Kiln's root after installing the [build dependencies](../../README.md#try-it).

```bash
pip install -e '.[dev,batch]'
export PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0
python bench/paired/run.py "$CKPT_135" > /tmp/kiln-135.jsonl
python bench/paired/run.py "$CKPT_360" > /tmp/kiln-360.jsonl
python bench/paired/analyze.py
```

The last command validates the archived runs. For new runs, copy analyze.py
and both outputs into a separate directory as analyze.py, 135.jsonl and
360.jsonl. Run that copy. Columns after each metric are control, 64, 512,
then the median, minimum and maximum within-block difference and count below zero.

AI assistance was used for benchmark implementation, execution and analysis.
