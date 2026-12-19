#!/usr/bin/env python3
"""PS_SmhLocalShadow (5a0f06bd) 2x2 kill masks of a frame dump.

usage: scripts/shell python3 -I scripts/smh_masks.py <frame-dump.txt> <views dir (views/f<frame>)>

The program kills fragment (x, y) unless bit ((y & 1) << 1 | (x & 1)) of byte 3 of record word +0x8c is set;
the records are the SRV at table 0 +0xa20 (648 dwords), element = the draw's s13, stride 336. Prints, per distinct
record array of the dump's 5a0f06bd blocks, every element's mask (0xf = keep all four pixels).
"""
import re, struct, sys

dump, views = sys.argv[1], sys.argv[2]
blocks, cur = [], None
for line in open(dump, errors="replace"):
    if "[VIEWS]" in line:
        cur = "5a0f06bd" in line and "same views" not in line
        continue
    if cur and "table0+0xa20 slot" in line:
        m = re.search(r"len=(\d+) stride=(\d+).*host=(0x[0-9a-f]+)", line)
        blocks.append((m.group(3), int(m.group(1)), int(m.group(2)), None))
    elif cur and blocks and blocks[-1][3] is None and line.strip().startswith("bin:"):
        f = re.search(r" in (\S+\.bin)", line)
        if f:
            blocks[-1] = blocks[-1][:3] + (f.group(1),)
seen = {}
for host, ln, stride, f in blocks:
    seen.setdefault((host, ln, stride, f), 0)
    seen[(host, ln, stride, f)] += 1
print(f"{len(blocks)} blocks, {len(seen)} distinct record arrays")
for (host, ln, stride, f), n in seen.items():
    if not f:
        print(f"{host}: {n} blocks, no bin (unreadable)"); continue
    d = open(f"{views}/{f}", "rb").read()
    masks = [struct.unpack_from("<I", d, i * stride + 0x8C)[0] >> 24 if i * stride + 0x90 <= len(d) else None
             for i in range(ln // stride)]
    hist = {}
    for m in masks:
        hist[m] = hist.get(m, 0) + 1
    print(f"{host} {f}: {n} blocks, {len(masks)} records, mask histogram "
          + ", ".join(f"{'oob' if k is None else hex(k)}: {v}" for k, v in sorted(hist.items(), key=lambda kv: -kv[1])))
