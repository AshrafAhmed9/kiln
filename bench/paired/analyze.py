"""Validate and summarize raw paired measurements. Standard library only."""

import json
from pathlib import Path
from statistics import median


def gap(times):
    assert len(times) == 80 and times == sorted(times)
    return max(b - a for a, b in zip(times[15:], times[16:]))


for size in (135, 360):
    records = [
        json.loads(line)
        for line in Path(__file__).with_name(f"{size}.jsonl").read_text().splitlines()
    ]
    print(records.pop(0))
    assert len(records) == 30
    groups = {c: {} for c in (0, 64, 512)}
    refs = {}
    for row in records:
        c, t = row["chunk"], row["trial"]
        s = row["short_ms"]
        assert abs(gap(s) - row["max_gap_ms"]) < 0.001
        assert abs(s[-1] - s[15] - row["remaining_ms"]) < 0.001
        if c:
            assert s[15] <= row["sent_ms"] < row["long_ms"][0] < s[-1]
            assert abs(row["long_ms"][0] - row["sent_ms"] - row["first_ms"]) < 0.001
        for stream in ["short", "long"] if c else ["short"]:
            ids = row[stream + "_ids"]
            assert refs.setdefault(stream, ids) == ids
            observed, engine = row[stream + "_ms"], row[stream + "_engine"]
            assert len(observed) == len(engine) == len(ids) == (80 if stream == "short" else 8)
            assert all(a <= b + 0.0001 for a, b in zip(engine, observed))
        row["engine_gap"] = gap(row["short_engine"])
        row["delivery"] = median(b - a for a, b in zip(row["short_engine"][15:], s[15:]))
        groups[c][t] = row
    for g in groups.values():
        assert set(g) == set(range(1, 11))
    for key in ["max_gap_ms", "first_ms", "remaining_ms", "engine_gap", "delivery"]:
        d = [groups[64][i][key] - groups[512][i][key] for i in range(1, 11)]
        print(
            key,
            *(
                round(median(r[key] for r in g.values()), 2) if key in g[1] else "-"
                for g in groups.values()
            ),
            "diff",
            round(median(d), 2),
            round(min(d), 2),
            round(max(d), 2),
            "lower",
            sum(x < 0 for x in d),
        )
    for c in (64, 512):
        errors = []
        for row in groups[c].values():
            x, y = row["short_ms"], row["short_engine"]
            i = max(range(16, 80), key=lambda j: x[j] - x[j - 1])
            errors.append(abs((x[i] - x[i - 1]) - (y[i] - y[i - 1])))
        print(
            "matched gap absolute difference",
            c,
            "median",
            round(median(errors), 3),
            "max",
            round(max(errors), 3),
        )
