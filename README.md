# Kiln

Kiln serves text completions over an OpenAI-compatible HTTP API. The native
engine loads raw weights and runs inference in C++ with optional CUDA kernels.
A separate PyTorch backend batches requests on Apple Metal or CUDA and uses
Kiln's C++ tokenizer and sampler.

It's a learning project, not a production system. The goal was to build each
layer of an inference stack myself and check it against a reference instead of
assuming it works.

## How it fits together

![Kiln architecture: a prompt goes through the web API and tokenizer into the model, which contains the weights, forward pass, KV cache, GPU kernels and quantization; the text comes back out](assets/architecture.svg)

## What's in it

| Piece | Where |
|---|---|
| Weight loading (safetensors) | `csrc/loader/` |
| Byte-pair-encoding tokenizer | `csrc/tokenizer/` |
| Forward pass: attention, RMSNorm, SwiGLU, RoPE, sampling | `csrc/executor/` |
| KV cache: contiguous, and paged with shared prefixes | `csrc/kv/` |
| INT8 quantization | `csrc/quant/` |
| CUDA kernels: attention, RMSNorm, RoPE, INT8 GEMM + dequant | `csrc/kernels/cuda/` |
| OpenAI-compatible API | `kiln_py/api/` |
| Hugging Face comparison | `tools/hf_parity.py` |

GEMM goes through cuBLAS on purpose; writing a faster one by hand isn't a good
use of time. The INT8 path uses cuBLAS integer matmul plus a custom dequantize
kernel.

## Results

**Real model, real GPU.** `SmolLM2-135M-Instruct` served through the HTTP API on
a GeForce GTX 1660 Ti: 219.2, 231.4 and 230.8 tok/s over 200-token runs
(wall-clock, including HTTP). One request at a time.

**Matches Hugging Face.** Final-logit difference against Hugging Face on 10
prompts is about 6×10⁻⁵ for both `SmolLM2-135M` and `SmolLM2-360M`. Both
sides compute in FP32, and the gap comes from the two doing their additions
in a different order.

**INT8 GEMM: 1.60× faster than FP32** on the same GPU
(`kiln_int8_gemm_cuda_benchmark`: 0.489 ms vs 0.305 ms). This card has no INT8
tensor cores, so the gain is smaller than a datacenter GPU would show.

**CPU benchmark** (`PYTHONPATH=. python3 bench/run_benchmarks.py`, small
randomly initialized model, so it measures speed, not quality):

| Optimization | Result |
|---|---|
| KV cache vs recomputing every step | 11.2× faster decode |

### How many cache blocks can eight requests share?

I ran eight 128-token sequences through the C++ CPU model. The baseline
processes every token independently. The second run computes the common
prefix once, forks the sequence seven times, then interleaves the eight
different continuations one token at a time.

| Common prefix (tokens) | Independent blocks | Shared-prefix blocks |
|---:|---:|---:|
| 0 | 64 | 64 |
| 64 | 64 | 36 |
| 95 | 64 | 29 |
| 96 | 64 | 22 |

Why does one extra token save seven blocks? Each block holds 16 tokens.
At 95 tokens the last shared block still has a free slot. When the
requests diverge, seven need a private copy. At 96 tokens the first six
blocks stay shared and each request needs two private blocks. That's
6 + 8 × 2 = 22 occupied blocks. The pool reserves 64 in both runs.

```sh
cmake -S . -B build-prefix -DCMAKE_BUILD_TYPE=Release -DKILN_BUILD_PYBIND=OFF
cmake --build build-prefix --target kiln_prefix_benchmark -j 2
./build-prefix/kiln_prefix_benchmark
```

The benchmark uses a small randomly initialized two-layer model (seed 42).
It checks every sequence's final logits against the independent run and
verifies that releasing all sequences returns every block. It prints median
CPU time over nine runs after a warmup, including prefix processing and
forks. The model tests also compare each step against full recomputation.
The benchmark assumes the common prefix is known. The GPU batcher uses
private slots and does not share prefixes.

### When should the next request start?

A fixed batch waits for its slowest request before admitting more work.
Continuous batching fills each free slot at the next step. Each active
request processes one prompt chunk or generates one token per step.

On an Apple M5 with SmolLM2-135M-Instruct in FP32, eight requests arrived
together. All three modes produced the same 160 greedy output tokens.

| Admission policy | Steps | Output tokens/s | Median first token | Longest token gap |
| --- | ---: | ---: | ---: | ---: |
| Serial | 163 | 79.6 | 867 ms | 17.8 ms |
| Fixed groups of four | 64 | 196.6 | 224 ms | 14.1 ms |
| Continuous, four slots | 57 | 219.2 | 80 ms | 14.6 ms |

These are [medians over six runs](bench/results/m5-smollm2-135m.jsonl)
after one warmup per policy, rotating the order. Each run measures first
token times from burst arrival and the largest gap within any response.
The clock includes queueing, GPU inference, logits transfer and CPU sampling.
It excludes model loading, tokenization and HTTP. Prompts were only 4 to 11
tokens long. Refilling slots improved throughput by 11.5% over fixed groups
on this burst, with little change in the longest gap.

To reproduce with checkpoint revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`,
set `CKPT` to its local directory and use the build dependencies below.

```bash
pip install -e '.[dev,batch]'
export PYTORCH_ENABLE_MPS_FALLBACK=0
PYTHONPATH=. python bench/continuous.py "$CKPT" --device mps
KILN_BATCH_TEST_CHECKPOINT="$CKPT" KILN_BATCH_TEST_DEVICE=mps python -m pytest tests/py/test_gpu_batch.py
KILN_CHECKPOINT_DIR="$CKPT" KILN_DEVICE=torch-mps KILN_BATCH_SIZE=4 KILN_CONTEXT=256 KILN_CHUNK_SIZE=8 uvicorn kiln_py.api.app:app
```

The server defaults to four slots, 2,048 positions per slot and 32 tokens
per prompt chunk. The batcher expects a single model.safetensors file,
bias-free Llama layers, standard RoPE and SiLU. It generates to the requested
token limit. The PyTorch CUDA option (`torch-cuda`, benchmark device `cuda`)
hasn't been tested on NVIDIA hardware.

### Can a long prompt stall another stream?

In a [two-request HTTP experiment](bench/stream-overlap.md) on the M5,
splitting a 512-token prompt into chunks of 64 cut the ongoing stream's
median worst pause from 72 to 23 ms. The new request waited 183 ms for
its first token instead of 89 ms.

The [two-model replication](bench/paired/README.md) tracks the same tokens
at the server queue and HTTP client. The [llama.cpp comparison](bench/documents/README.md)
uses a support handoff and a hiring brief arriving at different points in a
stream. Both studies include raw timestamps and scripts to check the results.

## Limits

- The native CPU and CUDA paths still serve one request at a time.
- No multi-GPU support.
- Not deployed, no real users.

## Try it

One command runs everything: build, tests, benchmarks, the HTTP API, and the
Hugging Face comparison (it uses a cached SmolLM2-135M-Instruct if it finds one):

```bash
bash demo.sh
```

Or step by step:

```bash
brew install cmake ninja nlohmann-json icu4c pybind11   # macOS build deps

pip install -e ".[dev]"                                  # builds the C++ side
cmake -B build -G Ninja && cmake --build build
ctest --test-dir build --output-on-failure
python -m pytest tests/py

# Serve a real checkpoint (add KILN_DEVICE=cuda on a CUDA build)
KILN_CHECKPOINT_DIR=<path-to-checkpoint> uvicorn kiln_py.api.app:app
curl localhost:8000/v1/completions -d '{"prompt": "The capital of France is", "max_tokens": 20, "temperature": 0.0}'
```

Compare against Hugging Face: `pip install -e '.[oracle]'`, then
`PYTHONPATH=. python tools/hf_parity.py --model-dir PATH --prompts-file tools/fixtures/hf_parity_prompts.txt`.

## Layout

```
csrc/      C++/CUDA
kiln_py/   Python API and runtime
tests/     cpp/ (GoogleTest), py/ (pytest)
tools/     Hugging Face comparison
bench/     benchmarks (CPU KV cache script, and a GPU INT8 vs FP32 test)
assets/    the architecture diagram
demo.sh    runs everything in one command
```
