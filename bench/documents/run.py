"""Compare streamed HTTP responses across separately launched local servers."""

import asyncio
import hashlib
import json
import os
import random
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from kiln_py import _C

ROOT = Path(__file__).parent
SHORT = (
    "A search engine is a computer program"
    if os.getenv("KILN_CONTINUATION") == "1"
    else "Explain how a search engine works."
)
DOCS = {name: (ROOT / f"{name}.txt").read_text() for name in ("handoff", "brief")}
MODES = ["kiln64", "kiln512", "llama"]


async def replay(client, mode, ids, doc, trigger):
    origin = time.perf_counter()
    event = asyncio.Event()

    def now():
        return round((time.perf_counter() - origin) * 1000, 4)

    async def stream(prompt, limit):
        llama = mode == "llama"
        body = dict(prompt=prompt, stream=True, temperature=0)
        if llama:
            body.update(
                n_predict=limit, cache_prompt=False, ignore_eos=True, return_tokens=True
            )
        else:
            body.update(max_tokens=limit)
        times, pieces = [], []
        if limit == 8:
            await asyncio.wait_for(event.wait(), 30)
        sent = now()
        async with client.stream(
            "POST", "/completion" if llama else "/v1/completions", json=body
        ) as r:
            r.raise_for_status()
            async for line in r.aiter_lines():
                if not line:
                    continue
                stamp = now()
                if line == "data: [DONE]":
                    break
                obj = json.loads(line.removeprefix("data: "))
                if llama:
                    if obj["stop"]:
                        assert obj["tokens_evaluated"] == len(ids[prompt])
                        break
                    assert len(obj["tokens"]) == 1
                    pieces.append(obj["content"])
                else:
                    pieces.append(obj["choices"][0]["text"])
                times.append(stamp)
                if limit == 56 and len(times) == trigger:
                    event.set()
            else:
                raise RuntimeError("stream truncated")
        assert len(times) == limit
        return dict(
            sent=sent, t=times, sha256=hashlib.sha256("".join(pieces).encode()).hexdigest()
        )

    tasks = [stream(SHORT, 56)]
    if doc:
        tasks.append(stream(DOCS[doc], 8))
    result = await asyncio.gather(*tasks)
    if doc:
        assert result[0]["t"][trigger - 1] <= result[1]["sent"] < result[0]["t"][-1]
    return dict(doc=doc, trigger=trigger, short=result[0], long=result[1] if doc else None)


async def block(model, gguf, mode, trial, ids, size):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = str(sock.getsockname()[1])
    env = dict(
        os.environ,
        PYTORCH_ENABLE_MPS_FALLBACK="0",
        KILN_DEVICE="torch-mps",
        KILN_CONTEXT="1024",
        KILN_BATCH_SIZE="2",
        KILN_CHUNK_SIZE=mode[4:],
        KILN_CHECKPOINT_DIR=model,
    )
    if mode == "llama":
        cmd = (
            ["llama-server", "-m", gguf, "--port", port]
            + "-lv 4 -ngl 99 -ctk f32 -ctv f32 -fa off -np 2 -c 2048 -b 1024 -ub 1024 -cram 0 -cb".split()
        )
    else:
        cmd = [sys.executable, "-m", "uvicorn", "kiln_py.api.app:app", "--port", port]
    log = Path(f"build/{size}-{mode}-{trial}.log")
    with log.open("w") as f:
        proc = subprocess.Popen(cmd, env=env, stdout=f, stderr=f)
        try:
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=30
            ) as client:
                for _ in range(400):
                    if proc.poll() is not None:
                        raise RuntimeError(log)
                    try:
                        if (
                            await client.get("/health" if mode == "llama" else "/healthz")
                        ).is_success:
                            break
                    except httpx.ConnectError:
                        pass
                    await asyncio.sleep(0.1)
                else:
                    raise TimeoutError(log)
                if mode == "llama":
                    assert "Apple M5" in log.read_text()
                    for text, expected in ids.items():
                        response = await client.post(
                            "/tokenize", json=dict(content=text, add_special=False)
                        )
                        assert response.json()["tokens"] == expected, text[:20]
                cases = [(d, t) for d in DOCS for t in (8, 32)] + [(None, 8)]
                random.Random(710 + trial).shuffle(cases)
                for d in DOCS:
                    await replay(client, mode, ids, d, 8)
                for d, t in cases:
                    row = await replay(client, mode, ids, d, t)
                    print(
                        json.dumps(
                            dict(
                                size=size,
                                mode=mode,
                                trial=trial,
                                revision=Path(model).name,
                                input_tokens=len(ids[DOCS[d]]) if d else 0,
                                **row,
                            )
                        ),
                        flush=True,
                    )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


async def main():
    size, model, gguf = sys.argv[1:]
    tokenizer = _C.BpeTokenizer.load(str(Path(model) / "tokenizer.json"))
    ids = {s: tokenizer.encode(s) for s in [SHORT, *DOCS.values()]}
    assert list(map(len, ids.values())) == [7, 188, 503]
    for trial in range(3):
        order = MODES[trial:] + MODES[:trial]
        for mode in order:
            await block(model, gguf, mode, trial, ids, size)


if __name__ == "__main__":
    asyncio.run(main())
