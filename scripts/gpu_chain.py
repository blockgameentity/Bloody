#!/usr/bin/env python3
"""Compare compute stages in the same GPU timestamp windows.

Example: scripts/shell python3 -I scripts/gpu_chain.py 151fe94a,7de70a3e target/loop/w157-hot
Read VICTORY_GPU_TIME_ALL=1 output. Bind counts cannot establish equal indirect grids.
"""
import argparse
import csv
import re
from pathlib import Path


def windows(rows, prefixes):
    result = {}
    seen = {}
    for row in rows:
        number = int(row["window"])
        stages = result.setdefault(number, [[0.0, 0] for _ in prefixes])
        if not row["label"].startswith("compute:"):
            continue
        shader = row["label"][8:].split("(")[0]
        for i, prefix in enumerate(prefixes):
            if shader.startswith(prefix):
                if seen.setdefault(prefix, shader) != shader:
                    raise ValueError(f"ambiguous compute prefix {prefix}")
                stages[i][0] += float(row["ms"])
                stages[i][1] += int(row["binds"])
    return result


def report(path, prefixes, last):
    with path.open() as f:
        data = windows(csv.DictReader(f, delimiter="\t"), prefixes)
    numbers = sorted(data)[-last:]
    if not numbers:
        raise ValueError(f"empty timeline in {path}")
    print(path, "  ms/bind (binds)  ", *prefixes)
    totals = [[0.0, 0] for _ in prefixes]
    for number in numbers:
        for total, (ms, count) in zip(totals, data[number]):
            total[0] += ms
            total[1] += count
        show(number, data[number])
    show("avg", totals)


def show(label, stages):
    values = [f"{ms / n:8.3f} ({n:4})" if n else "       missing" for ms, n in stages]
    print(f"{label:>4}", *values, "check counts" if len({n for _, n in stages}) > 1 else "")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefixes", help="comma-separated compute shader hashes or unique prefixes")
    parser.add_argument("runs", type=Path, nargs="+", help="run directories or individual GPU time TSVs")
    parser.add_argument("--last", type=int, default=5)
    args = parser.parse_args()
    prefixes = args.prefixes.lower().split(",")
    if args.last < 1 or not all(re.fullmatch(r"[a-f0-9]{1,16}", p) for p in prefixes):
        parser.error("provide hexadecimal shader prefixes and a positive window count")
    for run in args.runs:
        report(run / "gpu-time-all-1-1.tsv" if run.is_dir() else run, prefixes, args.last)
