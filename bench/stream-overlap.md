# What happens to an answer when a long prompt arrives?

On an Apple M5, reading a 512-token prompt in eight chunks of 64 reduced
the median worst pause in an ongoing stream from 72 to 23 ms. The second
request waited 183 ms for its first token instead of 89 ms.

## Two requests over localhost HTTP

Kiln served SmolLM2-135M-Instruct in FP32 on Metal with two slots. An
HTTP client sent a seven-token prompt requesting 80 tokens. As soon as
it received token 16, it submitted a synthetic 512-token document (a
repeated sentence) requesting eight tokens. The control ran alone.

| Prompt tokens per step | Worst gap in first stream (ms) | Time left in first stream (ms) | Second request to first token (ms) |
| ---: | ---: | ---: | ---: |
| Alone | 17.4 | 852 | |
| 16 | 22.0 | 1,010 | 557 |
| 64 | 23.0 | 921 | 183 |
| 256 | 46.6 | 938 | 104 |
| 512 | 71.8 | 909 | 89 |

Each cell is the median of five trials after one warmup per condition.
The order rotated each round. The client recorded each SSE token on
receipt, including the gap from token 16 to 17 and every subsequent gap.
Time left runs from token 16 to 80. The second timer starts just before
the HTTP call. Greedy output pieces matched between runs.

The 64-token setting reduced the longest pause in all five paired rounds
compared with 512. It didn't shorten the median time left in the stream.
At 16 tokens, the median pause improved by only another millisecond.
Individual maxima varied from 19 to 50 ms at 16 and 23 to 46 ms at 64
(rounded). Five trials give little reason to prefer 16 for that difference.

## Does the trend hold in simulation?

| Prompt tokens per step | Simulated worst gap (ms) | Simulated second request to first token (ms) |
| ---: | ---: | ---: |
| Alone | 10.3 | |
| 16 | 12.2 | 380.9 |
| 64 | 13.6 | 115.3 |
| 256 | 28.7 | 67.1 |
| 512 | 44.0 | 54.2 |

Vidur reproduced the direction of the tradeoff. These are single simulations
of Llama 3 8B on an A100 using Sarathi. The second request arrives at
simulated token 16. Sarathi's budget includes one decode token in addition
to the prompt chunk. Timestamps come from simulated batch completions.
The models, devices, schedulers and timing boundaries differ, so the
difference in milliseconds cannot measure simulator error or HTTP overhead.

## Reproduce

Use the [Kiln install and checkpoint](../README.md#when-should-the-next-request-start).
The benchmark runs a temporary server on loopback in the client process.

```bash
PYTHONPATH=. PYTORCH_ENABLE_MPS_FALLBACK=0 python bench/stream_overlap.py "$CKPT"
```

For the simulation, activate the environment for this
[Vidur revision](https://github.com/AshrafAhmed9/vidur/tree/040450d51d291f11070ed595f04f816c8f7a7b96)
and run from its checkout with KILN set to the absolute Kiln directory.

```bash
bash "$KILN/bench/vidur_overlap.sh" | grep '^{"chunk"'
```

[Measured timestamps](results/m5-stream-overlap.jsonl) ·
[Simulated timestamps](results/vidur-stream-overlap.jsonl).
Chunk zero denotes the control.
