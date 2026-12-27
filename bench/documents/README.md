# Streaming two requests on an Apple M5

**Kiln and llama.cpp · 27 December 2026**

In all eight scenarios with matching output, Kiln's 64-token chunks gave
the ongoing response a shorter median worst pause. **llama.cpp started the
new answer sooner in all eight** and had shorter pauses when serving one
request alone. The choice of metric changes which configuration looks best.

For example, when a 503-token hiring brief arrived after token 8 on the 360M
continuation, Kiln 64 reduced the median worst gap from 76.8 ms with llama.cpp
to 36.6 ms. The second request waited 292.3 ms instead of 89.6 ms.
That cost matters if the second user is also waiting interactively.

## What the comparison tests

The [previous study](../paired/README.md) used a repeated sentence at a fixed
arrival point. Here a 188-token handoff or 503-token brief arrives after token
8 or 32. Across all 36 within-Kiln pairs, reducing the chunk limit from 512
to 64 shortened the longest pause and delayed the new response. That finding
held for both arrival points. The 512-token limit fits either document in one step.

[Methods, checkpoints and reproduction commands](method.md) cover all 135
timed runs. These are local HTTP results for two fictional documents and
one llama.cpp configuration. Three trials per cell are too few to infer
a reliable advantage from the roughly 1 ms differences on the small handoff.
We did not measure human perception, production traffic or overall throughput.

## Results

Each cell shows **worst pause in the ongoing answer / time to first token
for the incoming document**, both in milliseconds. Lower is better.
Each number is a median across three runs. The first two tables match
the output text across engines. The original 360M run is included last
because the engines handled an end marker differently. The follow-up
used a different seven-token lead-in selected for matching output.

### SmolLM2-135M-Instruct (original)

| Document | Arrival token | Kiln 64 | Kiln 512 | llama.cpp |
|---|---:|---:|---:|---:|
| handoff | 8 | 16.8 / 62.4 | 28.1 / 40.8 | 18.1 / 23.7 |
| handoff | 32 | 17.1 / 63.2 | 27.8 / 41.3 | 18.1 / 23.6 |
| brief | 8 | 24.3 / 164.1 | 67.6 / 81.3 | 32.0 / 37.5 |
| brief | 32 | 21.5 / 169.2 | 67.0 / 82.2 | 32.2 / 37.8 |

Alone at token 8, median worst gap in column order (ms) 13.5, 12.7, 6.0.

Every engine and setting returned identical text for each of the three prompts.

Kiln 64 vs 512, smaller gap in 12/12 pairs.

Kiln 64 vs 512, longer wait in 12/12 pairs.

### SmolLM2-360M-Instruct (continuation)

| Document | Arrival token | Kiln 64 | Kiln 512 | llama.cpp |
|---|---:|---:|---:|---:|
| handoff | 8 | 31.4 / 112.0 | 57.2 / 78.2 | 39.6 / 52.3 |
| handoff | 32 | 31.1 / 111.7 | 57.1 / 78.2 | 39.5 / 52.4 |
| brief | 8 | 36.6 / 292.3 | 145.4 / 168.6 | 76.8 / 89.6 |
| brief | 32 | 37.1 / 290.9 | 145.4 / 169.0 | 77.4 / 91.1 |

Alone at token 8, median worst gap in column order (ms) 21.1, 21.9, 14.0.

Every engine and setting returned identical text for each of the three prompts.

Kiln 64 vs 512, smaller gap in 12/12 pairs.

Kiln 64 vs 512, longer wait in 12/12 pairs.

### SmolLM2-360M-Instruct (original)

| Document | Arrival token | Kiln 64 | Kiln 512 | llama.cpp |
|---|---:|---:|---:|---:|
| handoff | 8 | 31.2 / 112.6 | 57.4 / 78.8 | 39.9 / 53.4 |
| handoff | 32 | 31.1 / 112.0 | 57.4 / 79.4 | 39.7 / 52.3 |
| brief | 8 | 37.7 / 308.7 | 146.1 / 170.5 | 77.0 / 89.7 |
| brief | 32 | 37.0 / 296.5 | 145.6 / 168.9 | 77.5 / 90.4 |

Alone at token 8, median worst gap in column order (ms) 21.2, 22.4, 14.7.

Distinct output text hashes for short, handoff and brief 2, 1, 1.

Kiln 64 vs 512, smaller gap in 12/12 pairs.

Kiln 64 vs 512, longer wait in 12/12 pairs.

AI assistance was used to write and run the benchmark and analyze the results.
