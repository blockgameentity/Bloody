#!/usr/bin/env python3
"""Join the strand visibility buffer, eight GPU resolve grids and G-buffer by frame.

Run with python3 -I scripts/hair_grids.py target/loop/w170-hair
See docs/status/hair-p3-2026-12-20.md for the capture switches.
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

RESOLVES = "5ec293de cdb1c998 437225db 605bfbd2 aa59e082 89a8bd57 2566af88 7b77163f".split()
DISPATCH = re.compile(r"before-dispatch hash=(\w{8})\w* frame=(\d+).*?words=\[(\d+), (\d+), (\d+)\]")
MATERIAL = re.compile(r"lit-world\s+(at-\d+):.*hair (\d+) px, skin (\d+) px.*\(frame (\d+)\)")


def grids(lines):
    result = defaultdict(dict)
    for line in lines:
        match = DISPATCH.search(line)
        if match and match[1] in RESOLVES:
            shader, frame, x, y, z = match.groups()
            frame_grids = result[int(frame)]
            # Multiple dispatches with one frame label cannot be paired unambiguously.
            frame_grids[shader] = None if shader in frame_grids else int(x) * int(y) * int(z)
    return result


def visibility(folder, frame):
    inputs = list(folder.glob("*-CS_HairTileClassify-r1s0-srv.cells.txt"))
    if len(inputs) != 1:
        return None
    lines = inputs[0].read_text().splitlines()
    if len(lines) < 4 or f" frame {frame} " not in lines[0] or "vkfmt=101 2560x1440 " not in lines[1]:
        return None
    count = re.search(r"non-zero texels (\d+) of 3686400 ", lines[3])
    return int(count[1]) if count else None


def report(run):
    with (run / "run-1-1.log").open() as log:
        captures = grids(log)
    print(run, "frame visibility groups[0..7] hair skin")
    rows = MATERIAL.findall((run / "report.txt").read_text())
    if not rows:
        raise ValueError(f"{run}: no hair counts in report")
    for folder, hair, skin, frame in rows:
        counts = captures[int(frame)]
        visible = visibility(run / folder / "images", frame)
        fields = [visible, *(counts.get(h) for h in RESOLVES)]
        print(folder, frame, *("?" if v is None else v for v in fields), hair, skin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    for run in parser.parse_args().runs:
        report(run)
