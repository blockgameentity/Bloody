"""scripts/spirv_loads.py <module.dis> [line_lo line_hi]: the global (PhysicalStorageBuffer) loads of main, grouped by
canonical address expression. Shows how many loads in a region are repeats of an earlier load in it (same base and
same offset computation), and how many addresses depend on nothing the region changes (loop invariant)."""
import re
import sys
from collections import Counter, defaultdict

path = sys.argv[1]
lines = open(path).read().split('\n')
start = next(i for i, l in enumerate(lines) if '%main = OpFunction' in l)
lo = int(sys.argv[2]) if len(sys.argv) > 2 else start
hi = int(sys.argv[3]) if len(sys.argv) > 3 else len(lines)
defs = {}
for i, l in enumerate(lines[start:], start):
    m = re.match(r'\s*(%\S+) = (Op\w+) (\S+)\s*(.*)$', l)
    if m:
        defs[m.group(1)] = (m.group(2), m.group(3), m.group(4).split(), i)
consts = {}
for l in lines[:start]:
    m = re.match(r'\s*(%\S+) = OpConstant (\S+) (\S+)', l)
    if m:
        consts[m.group(1)] = m.group(3)

memo = {}
variant = {}


def canon(x, depth=0):
    if x in consts:
        return consts[x]
    if x not in defs or depth > 12:
        return x
    if x in memo:
        return memo[x]
    op, ty, args, ln = defs[x]
    if op in ('OpPhi', 'OpLoad', 'OpFunctionCall', 'OpCompositeExtract') and op != 'OpCompositeExtract':
        r = f"{x}" if op != 'OpLoad' else f"LD({x})"
    elif op == 'OpCompositeExtract':
        r = f"ext({canon(args[0], depth + 1)},{','.join(args[1:])})"
    else:
        r = f"{op[2:]}(" + ','.join(canon(a, depth + 1) if a.startswith('%') else a for a in args) + ')'
    memo[x] = r
    return r


def deps(x, seen):
    """the ids of region-variant leaves (phi, variable loads, calls) an expression reads"""
    if x in seen or x not in defs:
        return set()
    seen.add(x)
    op, ty, args, ln = defs[x]
    if op in ('OpPhi', 'OpLoad', 'OpFunctionCall'):
        return {x}
    out = set()
    for a in args:
        if a.startswith('%'):
            out |= deps(a, seen)
    return out


loads = []
for i in range(lo, min(hi, len(lines))):
    m = re.match(r'\s*(%\S+) = OpLoad (\S+) (%\S+) Aligned', lines[i])
    if m:
        ptr = m.group(3)
        loads.append((i, m.group(1), m.group(2), ptr))
print(f"{len(loads)} global loads in lines {lo}..{hi}")
groups = defaultdict(list)
for i, lid, ty, ptr in loads:
    groups[(ty, canon(ptr))].append(i)
rep = sum(len(v) - 1 for v in groups.values())
print(f"distinct (type, address expression): {len(groups)}; loads that repeat an earlier address in the region: {rep}")
# invariance: leaves of the address that are defined outside the region
inv = 0
for i, lid, ty, ptr in loads:
    ds = deps(ptr, set())
    if all(not (lo <= defs[d][3] < hi) for d in ds if d in defs):
        inv += 1
print(f"loads whose address leaves are all defined outside the region (invariant there): {inv}")
c = Counter()
for (ty, ex), v in groups.items():
    if len(v) > 1:
        c[(ty, ex[:90])] = len(v)
for k, n in c.most_common(12):
    print(n, k)
