#!/usr/bin/env python3
"""Estimated live values of a translated compute kernel (text order of `spirv-dis` output, no register allocator).

    python3 -I scripts/spirv_live.py <module.dis> [label]

Per value: the dwords of its type (scalar 32-bit 1, 64-bit 2, vector N*, bool 0: a predicate).  A value
defined outside a loop and used inside it stays live to the loop's merge block; a phi operand defined after
its phi (a back edge) stays live to the merge of that loop.  Reports the peak over `main`, the peak and the
live-in of the hottest (longest) loop, and its instruction count.  An estimate for A/B of one change, not a
register count: the driver CSEs, rematerialises and keeps uniform values in uniform registers.
"""
import re, sys
from collections import defaultdict

path = sys.argv[1]
label = sys.argv[2] if len(sys.argv) > 2 else path
lines = open(path).read().split("\n")
width = {}
ty_of = {}
dre = re.compile(r"^\s*(%[\w.]+) = (Op\w+)\s*(.*)$")
for ln in lines:
    m = dre.match(ln)
    if not m:
        continue
    r, op, rest = m.groups()
    t = rest.split()
    if op in ("OpTypeInt", "OpTypeFloat"):
        width[r] = 2 if t[0] == "64" else 1
    elif op == "OpTypeBool":
        width[r] = 0
    elif op in ("OpTypeVector", "OpTypeArray"):
        n = int(t[1]) if op == "OpTypeVector" else 1
        width[r] = width.get(t[0], 1) * n
    elif op == "OpTypeStruct":
        width[r] = sum(width.get(x, 1) for x in t)
    elif op == "OpTypePointer":
        width[r] = 0
# main body
start = next(i for i, l in enumerate(lines) if re.search(r"= OpFunction ", l) and "%main" in l or (re.search(r"= OpFunction ", l) and "main" in l))
end = next(i for i in range(start, len(lines)) if lines[i].strip() == "OpFunctionEnd")
dline = {}
dwords = {}
for i in range(start, end):
    m = dre.match(lines[i])
    if not m:
        continue
    r, op, rest = m.groups()
    if op in ("OpLabel", "OpVariable", "OpFunctionParameter", "OpFunction") or op.startswith("OpConstant") or op == "OpUndef":
        continue
    t = rest.split()
    if not t:
        continue
    w = width.get(t[0], None)
    if w is None:
        continue
    if op == "OpAccessChain" or op == "OpInBoundsAccessChain" or op == "OpCopyObject" and width.get(t[0], 0) == 0:
        continue
    dline[r] = i
    dwords[r] = w
label_line = {}
for i in range(start, end):
    m = re.match(r"^\s*(%[\w.]+) = OpLabel", lines[i])
    if m:
        label_line[m.group(1)] = i
loops = []
for i in range(start, end):
    m = re.match(r"^\s*OpLoopMerge (%[\w.]+) ", lines[i])
    if m:
        hdr = i
        while not re.match(r"^\s*(%[\w.]+) = OpLabel", lines[hdr]):
            hdr -= 1
        loops.append((hdr, label_line.get(m.group(1), end)))
last = {}
idre = re.compile(r"%[\w.]+")
for i in range(start, end):
    ln = lines[i]
    m = dre.match(ln)
    body = ln.split("=", 1)[1] if m else ln
    isphi = bool(m and m.group(2) == "OpPhi")
    for r in idre.findall(body):
        d = dline.get(r)
        if d is None:
            continue
        e = i
        for (h, mg) in loops:
            if h <= i < mg and d < h:
                e = max(e, mg)
            if isphi and d > i and h <= i < mg:
                e = max(e, mg)
        last[r] = max(last.get(r, d), e)
ev = defaultdict(int)
for r, d in dline.items():
    l = last.get(r, d)
    if l > d and dwords[r]:
        ev[d] += dwords[r]
        ev[l] -= dwords[r]
live = 0
peak = 0
at = 0
series = {}
for i in range(start, end):
    live += ev.get(i, 0)
    series[i] = live
    if live > peak:
        peak, at = live, i
out = f"{label}: peak live {peak} dwords at line {at + 1}"
for h, mg in sorted(loops, key=lambda l: l[0] - l[1])[:2]:
    hp = max(series[i] for i in range(h, mg))
    livein = sum(dwords[r] for r, d in dline.items() if d < h and last.get(r, d) > h)
    n = sum(1 for i in range(h, mg) if dre.match(lines[i]))
    out += f"; loop @{h + 1} ({n} values): live-in {livein}, peak inside {hp}"
print(out)

if len(sys.argv) > 3 and sys.argv[3] == "--livein":
    h = sorted(loops, key=lambda l: l[0] - l[1])[1][0]
    from collections import Counter
    c = Counter()
    for r, d in dline.items():
        if d < h and last.get(r, d) > h:
            m = dre.match(lines[d])
            op = m.group(2)
            rest = m.group(3).split()
            key = op
            if op == "OpFunctionCall":
                key += " " + rest[1]
            elif op == "OpPhi":
                key += " (header phi)" if False else ""
            c[(key, dwords[r])] += 1
    for (k, w), n in sorted(c.items(), key=lambda x: -x[0][1] * x[1]):
        print(f"  {n:4d} x {w} dw  {k}")
