"""Measure client-visible stalls while a second prompt joins a Kiln stream."""

import argparse
import asyncio
import json
import os
import socket
import statistics
import time
from pathlib import Path

import httpx
import torch
import uvicorn

SHORT = "Explain how a search engine works."
DOCUMENT = (
    " The team built a search service and measured how long requests waited in the queue." * 32
)
TRIGGER = 16
MODES = [0, 16, 64, 256, 512]


async def replay(client, chunk, origin=None):
    if origin is None:
        origin = time.perf_counter()
    ready = asyncio.Event()

    def ms():
        return round(1000 * (time.perf_counter() - origin), 4)

    async def stream(prompt, limit, first):
        if not first:
            await asyncio.wait_for(ready.wait(), 30)
        start = ms()
        stamps, pieces = [], []
        body = dict(prompt=prompt, max_tokens=limit, temperature=0, stream=True)
        async with client.stream("POST", "/v1/completions", json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                if line == "data: [DONE]":
                    break
                stamps.append(ms())
                pieces.append(json.loads(line.removeprefix("data: "))["choices"][0]["text"])
                if first and len(stamps) == TRIGGER:
                    ready.set()
            else:
                raise RuntimeError("missing stream terminator")
        if len(stamps) != limit:
            raise RuntimeError("incomplete output")
        return start, stamps, pieces

    tasks = [stream(SHORT, 80, True)]
    if chunk:
        tasks.append(stream(DOCUMENT, 8, False))
    results = await asyncio.gather(*tasks)
    _, short, pieces = results[0]
    row = dict(
        chunk=chunk,
        short_ms=short,
        max_gap_ms=max(b - a for a, b in zip(short[TRIGGER - 1 :], short[TRIGGER:])),
        remaining_ms=short[-1] - short[TRIGGER - 1],
    )
    if chunk:
        start, long, other = results[1]
        if start >= short[-1]:
            raise RuntimeError("requests did not overlap")
        row.update(sent_ms=start, long_ms=long, first_ms=long[0] - start)
    return row, pieces, other if chunk else None


async def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        parser.error("set PYTORCH_ENABLE_MPS_FALLBACK=0 before starting Python")
    os.environ.update(
        KILN_DEVICE="torch-mps",
        KILN_CHECKPOINT_DIR=str(args.checkpoint),
        KILN_BATCH_SIZE="2",
        KILN_CONTEXT="1024",
        KILN_CHUNK_SIZE="512",
    )
    from kiln_py.api.app import app, _service

    scheduler = _service.scheduler
    lengths = [len(_service.tokenizer.encode(p)) for p in (SHORT, DOCUMENT)]
    if lengths[1] != 512 or lengths[0] > 16:
        raise ValueError(f"expected SmolLM2 tokenizer, got {lengths}")
    print(
        json.dumps(
            dict(
                device=str(scheduler.model.cache.device),
                torch=torch.__version__,
                lengths=lengths,
                trigger=TRIGGER,
            )
        ),
        flush=True,
    )
    rows = []
    refs = [None, None]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    await task
                    raise RuntimeError("server failed")
                await asyncio.sleep(0.01)
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            async with httpx.AsyncClient(base_url=url, timeout=60, trust_env=False) as client:
                for trial in range(6):
                    for chunk in MODES[trial:] + MODES[:trial]:
                        # Reconfigure only between completed pairs of streams.
                        scheduler.chunk_size = chunk or 512
                        row, short, long = await replay(client, chunk)
                        for i, output in enumerate([short, long]):
                            if output is not None:
                                if refs[i] is None:
                                    refs[i] = output
                                if output != refs[i]:
                                    raise RuntimeError("greedy stream text changed")
                        if trial:
                            rows.append(row)
                            print(json.dumps(dict(trial=trial, **row)), flush=True)
        finally:
            server.should_exit = True
            await task
    for chunk in MODES:
        group = [r for r in rows if r["chunk"] == chunk]
        print(
            json.dumps(
                dict(
                    chunk=chunk,
                    median={
                        key: round(statistics.median(r[key] for r in group), 2)
                        for key in ("max_gap_ms", "remaining_ms", "first_ms")
                        if key in group[0]
                    },
                )
            )
        )


if __name__ == "__main__":
    asyncio.run(main())
