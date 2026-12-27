## Workload and timing

Two fictional documents replace the earlier repeated sentence. The [support
handoff](handoff.txt) has 188 tokens and the [hiring brief](brief.txt) has
503. Neither contains customer data. During an answer to “Explain how a search
engine works.” the client submits one document immediately after receiving
token 8 or 32 of 56. The document gets eight output tokens. A fifth case
streams the answer alone. All requests use greedy decoding to a fixed length.

For each trial the client records the largest interval between adjacent events
from the trigger token through token 56, including the first interval after
the trigger. The other metric runs from the second HTTP call to its first
token. These are client measurements over loopback. The client and server
are separate processes. Timing excludes model startup.

Each model has three blocks. Each block runs all three configurations, rotating
which goes first. One server runs at a time. Every launch warms up on both
documents before the same five cases in a reproducibly shuffled order within a
block. That gives 90 original timed runs and 45 follow-up runs, including 27 controls overall. Cases in the same block
have the same position within their respective server runs. At three samples
per cell the medians are descriptive. Long pauses can also reflect OS activity.

## Why the second 360M prompt?

On the original prompt the first 360M token differed. A separate check found
token 2 (an end marker) in Kiln and 198 (a newline) in llama.cpp. Kiln samples
through the end marker to reach the token limit. llama.cpp's ignore_eos setting
suppresses it. The document responses still matched. Treat those original
360M rows as equal-length workloads with different generated content.

For the follow-up, three seven-token continuations were screened for matching
output in isolation. The first, “A search engine is a computer program”, was
selected before timing. The follow-up repeats all 45 cases for 360M with only
that prompt changed. The original 360M results remain in the report. Compare
engines within each table, since the matched 135M and 360M runs have different
prompts.

## Comparison boundaries

Both engines use the same SmolLM2-Instruct checkpoints as the [replication](../paired/README.md).
Weights and KV caches use FP32 storage. Kernel arithmetic can differ.
The benchmark checks input token IDs through llama.cpp's tokenizer and counts
every streamed output event. Each record includes the SHA-256 of the received
text, not an accuracy score. Kiln serves its completions API with the PyTorch
Metal backend. llama.cpp uses its native completion API, GPU layer offload,
continuous batching, flash attention off, no prompt reuse, and a 1,024-token
batch and microbatch limit. Both use two slots of 1,024 positions.

The 64 versus 512 comparison changes one Kiln setting. The cross-engine
comparison changes the entire server, including HTTP serialization, memory
layout, kernels and scheduling. It cannot isolate a scheduler effect. The
llama.cpp configuration is one reference point. No tuning sweep, WAN clients,
real traffic, independent lab replication or matched A100 simulation was involved.

## Reproduce on Apple Silicon

Tested with an M5, 16 GB, PyTorch 2.14.1, llama-server build 11146
(7fe450e19) and [converter 98c20e64](https://github.com/ggml-org/llama.cpp/tree/98c20e64da451b9e75f34ee8312b7e922ae8c3fc).
Use Kiln's [build dependencies](../../README.md#try-it), install the converter's
Python requirements and put llama-server on PATH. Set LLAMA_CPP to that converter
checkout and CKPT_135 and CKPT_360 to the local Hugging Face snapshot directories.
Run from the repository root. Use the same snapshot for conversion and inference.

| SmolLM2-Instruct | Hugging Face revision |
|---|---|
| 135M | 12fd25f77366fa6b3b4b768ec3050bf629380bac |
| 360M | a10cc1512eabd3dde888204e902eca88bddb4951 |

```bash
pip install -e '.[dev,batch]'
mkdir -p build/replay
cp bench/documents/analyze.py build/replay/
export PYTHONPATH=.
for size in 135 360; do
  ckpt="$CKPT_135"
  if [ "$size" = 360 ]; then ckpt="$CKPT_360"; fi
  python "$LLAMA_CPP/convert_hf_to_gguf.py" "$ckpt" --outtype f32 --outfile "build/replay/$size.gguf"
  nice -n 10 python bench/documents/run.py "$size" "$ckpt" "build/replay/$size.gguf" > "build/replay/$size.jsonl"
done
KILN_CONTINUATION=1 nice -n 10 python bench/documents/run.py 360 "$CKPT_360" build/replay/360.gguf > build/replay/360-continuation.jsonl
python build/replay/analyze.py
```

To check the archived [135M](135.jsonl), [360M](360.jsonl) and [360M continuation](360-continuation.jsonl) runs without
a GPU or any model files, run `python bench/documents/analyze.py`.
