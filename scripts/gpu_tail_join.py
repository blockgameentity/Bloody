#!/usr/bin/env python3
"""Join gpu_tail.py's TSV (compute rows) with one frame dump's dispatch list and the cached SPIR-V.

usage: gpu_tail_join.py <gpu-tail.tsv> <frame-dump.txt> <spirv-cache-dir> [--out joined.tsv]
Per compute pipeline: dispatches and groups in the dumped frame (direct grids and indirect `words=[x,y,z]`),
the entry's LocalSize (threads/group), module facts from the SPIR-V (words, global loads `OpLoad ... Aligned`,
OpFunctionCall, OpControlBarrier, Workgroup variables, atomics, image ops, loops) and the model
ideal_us = threads x console_instrs / 41e12 (RTX 4090 FP32 floor).
"""
import re, sys, subprocess, struct, argparse, collections
ap = argparse.ArgumentParser()
ap.add_argument("tsv"); ap.add_argument("dump"); ap.add_argument("cache"); ap.add_argument("--out")
a = ap.parse_args()
groups = collections.defaultdict(lambda: [0, 0, 0])  # hash -> dispatches, groups, indirect
d_re = re.compile(r"compute:([0-9a-f]{16})\(.*?\) (?:(\d+)x(\d+)x(\d+)|indirect .*words=\[(\d+),(\d+),(\d+)\])")
for l in open(a.dump, errors="replace"):
    if not l.startswith("  #"): continue
    m = d_re.search(l)
    if not m: continue
    g = groups[m[1]]; g[0] += 1
    if m[2]: g[1] += int(m[2]) * int(m[3]) * int(m[4])
    else: g[1] += int(m[5]) * int(m[6]) * int(m[7]); g[2] += 1
def module(h):
    p = f"{a.cache}/{h[:2]}/{h}.zst"
    try: d = subprocess.run(["zstd", "-dc", p], capture_output=True, check=True).stdout
    except Exception: return None
    n = len(d) // 4; w = struct.unpack("<%dI" % n, d[:n * 4])
    i = 5; c = collections.Counter(); local = None; last = 5
    while i < n:
        wc, op = w[i] >> 16, w[i] & 0xffff
        if wc == 0 or op > 6000 or i + wc > n: break
        if op == 16 and w[i + 2] == 17: local = (w[i + 3], w[i + 4], w[i + 5])
        if op == 59 and w[i + 3] == 4: c["lds"] += 1
        if op == 61 and wc >= 5 and (w[i + 4] & 2): c["aligned_loads"] += 1
        if op == 57: c["calls"] += 1
        if op == 224: c["barriers"] += 1
        if 227 <= op <= 242: c["atomics"] += 1
        if op in (87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113): c["imgops"] += 1
        if op == 246: c["loops"] += 1
        if op not in (54, 55, 56, 248): c["instrs"] += 1
        i += wc
        if op == 56: last = i
    return local, c
rows = []
for l in open(a.tsv).read().splitlines()[1:]:
    p = l.split("\t")
    if p[4] != "compute": continue
    h = re.search(r"compute:([0-9a-f]{16})", p[6])[1]
    rows.append((int(p[0]), float(p[1]), float(p[2]), float(p[3]), int(p[5]), h, p[6]))
out = []
for rank, mspf, bpf, usb, cin, h, lab in rows:
    m = module(h)
    g = groups.get(h)
    local = m[0] if m else None
    thr = (local[0] * local[1] * local[2]) if local else 0
    c = m[1] if m else {}
    disp = g[0] if g else 0
    grp = g[1] if g else 0
    ideal_us = (grp * thr * cin / 41e12 * 1e6 / disp) if disp and thr else 0.0
    out.append((rank, mspf, bpf, usb, h, thr, disp, grp / disp if disp else 0, cin, ideal_us, c.get("instrs", 0), c.get("aligned_loads", 0), c.get("calls", 0), c.get("barriers", 0), c.get("lds", 0), c.get("atomics", 0), c.get("loops", 0), lab))
hdr = "rank\tms_per_frame\tbinds_per_frame\tus_per_bind\thash\tthreads\tdump_dispatches\tgroups_per_disp\tconsole_instrs\tideal_us\tspirv_instrs\tglobal_loads\tcalls\tbarriers\tlds\tatomics\tloops\tlabel"
if a.out:
    with open(a.out, "w") as f:
        f.write(hdr + "\n")
        for r in out: f.write("\t".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in r) + "\n")
print(f"{len(out)} compute pipelines, {sum(1 for r in out if r[6])} seen in the dump frame, {sum(1 for r in out if r[5])} with a LocalSize")
