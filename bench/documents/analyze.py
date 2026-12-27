"""Validate the experiment logs and print Markdown median tables."""

import json
from pathlib import Path
from statistics import median
from collections import defaultdict

ROOT = Path(__file__).parent
MODES = ("kiln64", "kiln512", "llama")
CASES = [("handoff", 8), ("handoff", 32), ("brief", 8), ("brief", 32)]


def validate(rows, size):
    data = {}
    hashes = defaultdict(set)
    assert len(rows) == 45
    revisions = {
        "135": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "360": "a10cc1512eabd3dde888204e902eca88bddb4951",
    }
    assert all(row["revision"] == revisions[size] for row in rows)
    for row in rows:
        assert row["size"] == size
        d, t, m, i = (row[k] for k in ("doc", "trigger", "mode", "trial"))
        assert row["input_tokens"] == {None: 0, "handoff": 188, "brief": 503}[d]
        for key, limit in [("short", 56), ("long", 8)]:
            stream = row[key]
            if not d and key == "long":
                assert stream is None
                continue
            times = stream["t"]
            assert len(times) == limit and times == sorted(times) and times[0] >= stream["sent"]
            hashes[d if key == "long" else "short"].add(stream["sha256"])
        s = row["short"]["t"]
        gap = max(b - a for a, b in zip(s[t - 1 :], s[t:]))
        first = None
        if d:
            other = row["long"]
            assert s[t - 1] <= other["sent"] <= other["t"][0] < s[-1]
            first = other["t"][0] - other["sent"]
        data[d, t, m, i] = (gap, first, s[-1] - s[t - 1])
    assert set(data) == {
        (d, t, m, i) for d, t in CASES + [(None, 8)] for m in MODES for i in range(3)
    }
    return data, hashes


def pair(values):
    return " / ".join(f"{median(v):.1f}" for v in list(zip(*values))[:2])


if __name__ == "__main__":
    for name in ("135", "360-continuation", "360"):
        size = name.split("-")[0]
        label = "continuation" if "-" in name else "original"
        rows = [json.loads(line) for line in (ROOT / f"{name}.jsonl").read_text().splitlines()]
        data, hashes = validate(rows, size)
        print(f"### SmolLM2-{size}M-Instruct ({label})\n")
        print("| Document | Arrival token | Kiln 64 | Kiln 512 | llama.cpp |")
        print("|---|---:|---:|---:|---:|")
        for d, t in CASES:
            print(
                f"| {d} | {t} | "
                + " | ".join(pair([data[d, t, m, i] for i in range(3)]) for m in MODES)
                + " |"
            )
        print(
            "\nAlone at token 8, median worst gap in column order (ms) "
            + ", ".join(f"{median(data[None,8,m,i][0] for i in range(3)):.1f}" for m in MODES)
            + "."
        )
        if all(len(v) == 1 for v in hashes.values()):
            print(
                "\nEvery engine and setting returned identical text for each of the three prompts."
            )
        else:
            print(
                "\nDistinct output text hashes for short, handoff and brief "
                + ", ".join(str(len(hashes[k])) for k in ("short", "handoff", "brief"))
                + "."
            )
        for k, label in enumerate(("smaller gap", "longer wait")):
            direction = 1 if k == 0 else -1
            n = sum(
                direction * (data[d, t, "kiln64", i][k] - data[d, t, "kiln512", i][k]) < 0
                for d, t in CASES
                for i in range(3)
            )
            print(f"\nKiln 64 vs 512, {label} in {n}/12 pairs.")
        print()
