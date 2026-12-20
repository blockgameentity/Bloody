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


def samples(run):
    """Match the actual image frame, even when two dump rounds straddle a shot."""
    result = defaultdict(dict)
    for pattern, kind in [("*-CS_HairTileClassify-r1s0-srv.cells.txt", "visibility"),
                          ("*-VS_HairStrandGeometry-rt0.cells.txt", "draw")]:
        for path in run.glob("at-*/images/" + pattern):
            with path.open() as f:
                title, desc, fmt, stats = [f.readline() for _ in range(4)]
            frame = re.search(r"\bsubmit_frame=(\d+)\b", desc) or re.search(r" frame (\d+) ", title)
            if not frame:
                continue
            row = result[int(frame[1])]
            image = re.search(r"\bvk_image=(0x[0-9a-fA-F]+)\b", desc)
            count = re.match(r"non-zero texels (\d+) of 3686400 ", stats)
            valid = (re.search(r"\bvkfmt=101\b", desc) and "2560x1440," in fmt
                     and image and count and int(count[1]) <= 3686400)
            if kind == "draw" and "4b064902" not in title:
                continue
            row[kind] = (image[1], int(count[1])) if valid and kind not in row else None
    return result


def coverage(row):
    draw, visible = row.get("draw"), row.get("visibility")
    # Only attribute an early draw to the classifier if both see the same image.
    first = draw[1] if draw and visible and draw[0] == visible[0] else None
    return first, visible[1] if visible else None


def report(run):
    with (run / "run-1-1.log").open() as log:
        captures = grids(log)
    images = samples(run)
    print(run, "frame first_draw visibility groups[0..7] hair skin")
    rows = MATERIAL.findall((run / "report.txt").read_text())
    if not rows:
        raise ValueError(f"{run}: no hair counts in report")
    for folder, hair, skin, frame in rows:
        counts = captures[int(frame)]
        fields = [*coverage(images[int(frame)]), *(counts.get(h) for h in RESOLVES)]
        print(folder, frame, *("?" if v is None else v for v in fields), hair, skin)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    for run in parser.parse_args().runs:
        report(run)
