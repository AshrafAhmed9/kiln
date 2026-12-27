"""Paired M5 measurements. Run one checkpoint per fresh process."""

import asyncio
import json
import os
import platform
import random
import socket
import sys
import time
from pathlib import Path
from queue import SimpleQueue
from unittest.mock import patch

import httpx
import torch
import uvicorn
from bench.stream_overlap import DOCUMENT, SHORT, replay
from kiln_py.runtime import batching

real_request = batching.Request


async def measure(client, chunk):
    recorded = {}
    origin = time.perf_counter()

    class TraceQueue(SimpleQueue):
        def put(self, token):
            self.trace.append((1000 * (time.perf_counter() - origin), token))
            super().put(token)

    def request(prompt, limit, sampler, seed):
        queue = TraceQueue()
        queue.trace = recorded[limit] = []
        return real_request(prompt, limit, sampler, seed, output=queue)

    with patch.object(batching, "Request", request):
        row, _, _ = await replay(client, chunk, origin)
    for limit, key in [(80, "short"), (8, "long")]:
        if limit == 8 and not chunk:
            continue
        stamps, tokens = zip(*recorded[limit])
        assert len(tokens) == limit
        assert all(a <= b + 0.0001 for a, b in zip(stamps, row[key + "_ms"]))
        row[key + "_engine"] = [round(t, 4) for t in stamps]
        row[key + "_ids"] = tokens
    if chunk:
        assert row["long_ms"][0] < row["short_ms"][-1]
    return row


async def main(checkpoint):
    assert os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    os.environ.update(
        KILN_CHECKPOINT_DIR=str(checkpoint),
        KILN_DEVICE="torch-mps",
        KILN_CONTEXT="1024",
        KILN_BATCH_SIZE="2",
    )
    from kiln_py.api.app import app, _service

    scheduler = _service.scheduler
    assert [len(_service.tokenizer.encode(x)) for x in (SHORT, DOCUMENT)] == [7, 512]
    print(
        json.dumps(
            dict(
                model=checkpoint.parents[1].name,
                revision=checkpoint.name,
                torch=torch.__version__,
                os=platform.mac_ver()[0],
                device=str(scheduler.model.cache.device),
            )
        ),
        flush=True,
    )
    rng = random.Random(20261227)
    refs = {}
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        try:
            while not server.started:
                if task.done():
                    raise RuntimeError("server failed")
                await asyncio.sleep(0.01)
            url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            async with httpx.AsyncClient(base_url=url, timeout=60, trust_env=False) as client:
                for trial in range(11):
                    order = [0, 64, 512]
                    rng.shuffle(order)
                    for chunk in order:
                        scheduler.chunk_size = chunk or 512
                        row = await measure(client, chunk)
                        for key in ("short_ids", "long_ids"):
                            if key in row:
                                assert refs.setdefault(key, row[key]) == row[key], key
                        if trial:
                            print(json.dumps(dict(trial=trial, **row)), flush=True)
        finally:
            server.should_exit = True
            await task


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
