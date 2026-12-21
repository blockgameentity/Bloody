#!/usr/bin/env python3
"""Register-pressure census of a translated compute kernel (text of `spirv-dis`, no allocator).

    python3 -I scripts/spirv_pressure.py <module.dis> [label] [--loop=N] [--top=K] [--peak] [--structs]

Improves on scripts/spirv_live.py:
  * `Function` variables are values (store -> last load; live through a loop that reads them before writing),
  * a struct value (a resolve result, a typed record) counts only the fields that are read through
    OpCompositeExtract anywhere in `main` (whole size when it is passed or stored on as a whole),
  * the loop is chosen with --loop=N (0 = longest, 1 = the next one, ...),
  * --peak lists what is live at the peak line of that loop, grouped by producer and by whether it is live-in.
Reports peak live of `main`, the loop's live-in and peak, and the live-in grouped by producer.  An estimate for
ordering variants (NVIDIA CSEs, rematerialises, keeps uniform values in uniform registers).
"""
import re, sys
from collections import defaultdict

pos = [a for a in sys.argv[1:] if not a.startswith("--")]
opts = {a[2:].split("=")[0]: (a.split("=")[1] if "=" in a else "1") for a in sys.argv[1:] if a.startswith("--")}
path = pos[0]
label = pos[1] if len(pos) > 1 else path.rsplit("/", 1)[-1]
lines = open(path).read().split("\n")
dre = re.compile(r"^\s*(%[\w.]+) = (Op\w+)\s*(.*)$")
idre = re.compile(r"%[\w.]+")

width, members, ptr_to = {}, {}, {}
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
    elif op == "OpTypeVector":
        width[r] = width.get(t[0], 1) * int(t[1])
    elif op == "OpTypeArray":
        width[r] = width.get(t[0], 1)
    elif op == "OpTypeStruct":
        members[r] = t
        width[r] = sum(width.get(x, 1) for x in t)
    elif op == "OpTypePointer":
        width[r] = 0
        ptr_to[r] = t[1]

start = next(i for i, l in enumerate(lines) if re.search(r"= OpFunction ", l) and "%main" in l)
end = next(i for i in range(start, len(lines)) if lines[i].strip() == "OpFunctionEnd")
S = start
defline, dtype, dop, drest, labels = {}, {}, {}, {}, {}
for i in range(start, end):
    m = dre.match(lines[i])
    if not m:
        continue
    r, op, rest = m.groups()
    t = rest.split()
    if op == "OpLabel":
        labels[r] = i
        continue
    if op.startswith("OpConstant") or op in ("OpUndef", "OpFunctionParameter", "OpAccessChain", "OpInBoundsAccessChain"):
        continue
    defline[r], dop[r], drest[r], dtype[r] = i, op, t, (t[0] if t else None)

loops = []
for i in range(start, end):
    m = re.match(r"^\s*OpLoopMerge (%[\w.]+) ", lines[i])
    if m:
        h = i
        while not re.match(r"^\s*(%[\w.]+) = OpLabel", lines[h]):
            h -= 1
        loops.append((h, labels.get(m.group(1), end)))
by_size = sorted(loops, key=lambda l: l[1] - l[0], reverse=True)

vars_ = {r for r in defline if dop[r] == "OpVariable"}
vtype = {r: ptr_to.get(dtype[r]) for r in vars_}
vstores, vloads = defaultdict(list), defaultdict(list)
loadvar = {}          # load result -> variable
for i in range(start, end):
    ln = lines[i]
    m = re.match(r"^\s*OpStore (%[\w.]+) (%[\w.]+)", ln)
    if m and m.group(1) in vars_:
        vstores[m.group(1)].append(i)
    m = dre.match(ln)
    if m and m.group(2) == "OpLoad":
        p = m.group(3).split()[1]
        if p in vars_:
            vloads[p].append(i)
            loadvar[m.group(1)] = p

alias = {}
for r in list(defline):
    if dop[r] in ("OpBitcast", "OpCopyObject") and len(drest[r]) > 1:
        src = drest[r][1]
        if src in defline and width.get(dtype[r], -1) == width.get(dtype.get(src), -2) and width.get(dtype[r], 0) > 0:
            while src in alias:
                src = alias[src]
            alias[r] = src

uses = defaultdict(list)        # value -> use lines (excluding stores into variables of the value itself counted as uses)
extracts = defaultdict(set)     # struct value -> fields extracted
whole = set()                   # struct values used as a whole
for i in range(start, end):
    ln = lines[i]
    m = dre.match(ln)
    body = ln.split("=", 1)[1] if m else ln
    toks = [alias.get(x, x) for x in idre.findall(body)]
    for r in toks:
        if r in defline:
            uses[r].append(i)
    if m and m.group(2) == "OpCompositeExtract":
        t = m.group(3).split()
        extracts[t[1]].add(int(t[2]))
        continue
    if m and m.group(2) == "OpLoad" and m.group(3).split()[1] in vars_:
        continue
    for r in toks[1:] if m else toks:
        if r in defline and dtype.get(r) in members and dop[r] != "OpVariable":
            whole.add(r)

def sz(t, flds=None):
    if flds is not None and t in members:
        return sum(width.get(members[t][k], 1) for k in flds)
    return width.get(t, 1)

# variable struct fields: union over loads of the variable
vfields = defaultdict(set)
vwhole = set()
for l, v in loadvar.items():
    if l in whole:
        vwhole.add(v)
    vfields[v] |= extracts.get(l, set())

# build intervals
iv = {}   # id -> (start, end, dwords, class)
def cls(r):
    k = dop[r]
    if k == "OpFunctionCall":
        k += " " + drest[r][1]
    return k
for r, d in defline.items():
    if dop[r] in ("OpVariable", "OpSelectionMerge"):
        continue
    t = dtype[r]
    if t not in width or width[t] == 0 or r in alias:
        continue
    w = sz(t, None if (r in whole or t not in members) else extracts.get(r, set()))
    if r in loadvar and loadvar[r] in vars_:
        # a load of a variable is a use of the variable's interval, not a new value, unless the value outlives it
        pass
    last = max(uses[r], default=d)
    iv[r] = [d, last, w, cls(r)]
varuse = defaultdict(list)    # variable -> lines where its value is consumed (the loads and the uses of the loaded ids)
for l, v in loadvar.items():
    varuse[v].append(defline[l])
    varuse[v].extend(uses[l])
for v in vars_:
    t = vtype[v]
    if t not in width or width[t] == 0:
        continue
    if not varuse[v] or not vstores[v]:
        continue
    s, e = min(vstores[v]), max(varuse[v])
    w = sz(t, None if (t not in members or v in vwhole) else vfields[v])
    for (h, mg) in loops:
        li = [i for i in varuse[v] if h <= i < mg]
        if not li:
            continue
        si = [i for i in vstores[v] if h <= i < mg]
        if (s < h and (not si or min(li) < min(si))) or (s >= h and si and min(li) < min(si)):
            s, e = min(s, h), max(e, mg)
    iv[v] = [s, max(e, s), w, "var " + ("struct" if t in members else "scalar")]
# loads of a variable that are consumed right away are covered by the variable; drop their own interval
for l in loadvar:
    iv.pop(l, None)
# extend: value defined before a loop and used inside it lives to the merge; phi back-edge operands
for r, it in iv.items():
    if r in vars_:
        continue
    d = it[0]
    for (h, mg) in loops:
        if d < h and any(h <= u < mg for u in uses[r]):
            it[1] = max(it[1], mg)
        if dop[r] == "OpPhi" and h <= d < mg:
            pass
for r, it in iv.items():
    if r in defline and dop[r] == "OpPhi":
        for (h, mg) in loops:
            if h <= it[0] < mg:
                for x in idre.findall(lines[it[0]].split("=", 1)[1]):
                    if x in defline and defline[x] > it[0] and h <= defline[x] < mg:
                        iv[x][1] = max(iv[x][1], mg) if x in iv else 0

ev = defaultdict(int)
for r, (s, e, w, c) in iv.items():
    if e > s and w:
        ev[s] += w
        ev[e] -= w
live, series = 0, {}
for i in range(start, end):
    live += ev.get(i, 0)
    series[i] = live
peak_i = max(series, key=series.get)
want = int(opts.get("loop", "0"))
if not by_size:
    # a program without a loop: main peak only
    print(f"{label}: {len(lines)} lines, no loop | main peak {series[peak_i]} dw")
    sys.exit(0)
H, M = by_size[want]
loop_peak_i = max(range(H, M), key=lambda i: series[i])
livein = {r: it for r, it in iv.items() if it[0] < H and it[1] > H and it[2]}
print(f"{label}: main peak {series[peak_i]} dw @{peak_i + 1}; loop#{want} @{H + 1}..{M + 1} ({M - H} lines): "
      f"live-in {sum(it[2] for it in livein.values())} dw ({len(livein)} values), peak inside {series[loop_peak_i]} dw @{loop_peak_i + 1}")
if "sinkbound" in opts:
    # optimistic bound of sinking pure single-result values to their first use when every operand stays live to there
    cheap = {"OpIAdd","OpISub","OpIMul","OpBitwiseAnd","OpBitwiseOr","OpBitwiseXor","OpShiftLeftLogical","OpShiftRightLogical","OpShiftRightArithmetic","OpNot","OpFNegate","OpSNegate","OpSelect","OpUConvert","OpSConvert","OpFAdd","OpFSub","OpFMul","OpExtInst","OpCompositeExtract","OpConvertSToF","OpConvertUToF","OpConvertFToS","OpConvertFToU","OpFDiv","OpBitcast"}
    new = {r: list(it) for r, it in iv.items()}
    moved = 0; mdw = 0
    for r, it in iv.items():
        if r not in defline or r in vars_ or dop[r] not in cheap or r in alias:
            continue
        us = [u for u in uses[r] if u > it[0]]
        if not us:
            continue
        tgt = min(us)
        if tgt - it[0] < 40:
            continue
        ops = [alias.get(x, x) for x in idre.findall(lines[defline[r]].split("=", 1)[1])[1:]]
        ok = True
        for x in ops:
            if x in iv and x in defline and x not in vars_ and iv[x][1] < tgt:
                ok = False   # operand would have to live on
        if not ok:
            continue
        new[r][0] = tgt
        moved += 1; mdw += it[2]
    ev2 = defaultdict(int)
    for r, (s_, e_, w, c) in new.items():
        if e_ > s_ and w:
            ev2[s_] += w; ev2[e_] -= w
    cur = 0; pk = 0; series2 = {}
    for i in range(start, end):
        cur += ev2.get(i, 0); series2[i] = cur
        pk = max(pk, cur)
    print(f"{label}: sink bound: {moved} values ({mdw} dw) movable; main peak {series[peak_i]} -> {pk} dw; peak inside loop#{want} {series[loop_peak_i]} -> {max(series2[i] for i in range(H, M))}")
    sys.exit(0)
if "summary" in opts:
    # one line for A/B tables: size, calls, global loads, main peak, and the biggest live-in / loop peak over loops >= 500 lines
    big = [(h, mg) for (h, mg) in loops if mg - h >= 500]
    best = (0, 0, 0)
    for (h, mg) in big:
        li = sum(it[2] for it in iv.values() if it[0] < h and it[1] > h and it[2])
        lp = max(series[i] for i in range(h, mg))
        best = max(best, (li, lp, mg - h))
    nl = sum(1 for x in lines[start:end] if "OpLoad" in x and "Aligned" in x)
    nc = sum(1 for x in lines[start:end] if "OpFunctionCall" in x)
    print(f"{label}: {end - start} lines, {nc} calls, {nl} global loads | main peak {series[peak_i]} dw | biggest loop live-in {best[0]} dw, its peak {best[1]} dw ({best[2]} lines)")
    sys.exit(0)

def table(sel, title):
    agg = defaultdict(lambda: [0, 0])
    for r, it in sel.items():
        a = agg[it[3]]; a[0] += 1; a[1] += it[2]
    print(title)
    for k, (n, w) in sorted(agg.items(), key=lambda x: -x[1][1])[: int(opts.get("top", "12"))]:
        print(f"  {n:4d} values {w:4d} dw  {k}")
table(livein, "live into the loop, by producer:")
if "peak" in opts:
    at = {r: it for r, it in iv.items() if it[0] <= loop_peak_i < it[1] and it[2]}
    table({r: it for r, it in at.items() if it[0] >= H}, "live at the loop's peak line, defined inside the loop:")
if "ranges" in opts:
    # live at the peak, bucketed by how long ago it was defined and how many lines it still lives
    at = {r: it for r, it in iv.items() if it[0] <= loop_peak_i < it[1] and it[2]}
    b = defaultdict(lambda: [0, 0])
    for r, it in at.items():
        age = loop_peak_i - it[0]
        rem = it[1] - loop_peak_i
        k = ("def before loop" if it[0] < H else "def in loop") + f", {'age<100' if age < 100 else 'age<2000' if age < 2000 else 'age>=2000'}, {'rest<100' if rem < 100 else 'rest<2000' if rem < 2000 else 'rest>=2000'}"
        b[k][0] += 1; b[k][1] += it[2]
    print(f"live at peak line {loop_peak_i + 1}: {sum(v[1] for v in b.values())} dw")
    for k, (n, w) in sorted(b.items(), key=lambda x: -x[1][1]):
        print(f"  {n:4d} values {w:4d} dw  {k}")
if "longlocal" in opts:
    at = {r: it for r, it in iv.items() if it[0] <= loop_peak_i < it[1] and it[2] and it[0] >= H and loop_peak_i - it[0] >= 2000 and it[1] - loop_peak_i >= 2000}
    table(at, "defined in the loop >= 2000 lines before the peak and live >= 2000 lines after it:")
    for r, it in sorted(at.items(), key=lambda x: x[1][0])[: int(opts.get("show", "25"))]:
        print("   ", r, it[3], it[2], "dw", f"def @{it[0] + 1} last use @{it[1] + 1}", lines[defline[r]].strip()[:90] if r in defline else "")
if "list" in opts:
    for r, it in sorted(livein.items(), key=lambda x: x[1][0]):
        if it[3] == opts["list"] or it[3].startswith(opts["list"]):
            print("   ", r, it[3], it[2], "dw def @", it[0] + 1, lines[defline[r]].strip()[:110] if r in defline else "", "| uses in loop", sum(1 for u in uses[r] if H <= u < M))
if "structs" in opts:
    for r, it in sorted(livein.items(), key=lambda x: -x[1][2]):
        if it[2] > 2:
            print("   ", r, it[3], it[2], "dw", sorted(extracts.get(r, vfields.get(r, ()))) if r not in whole else "whole")
