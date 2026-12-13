"""Helpers of scripts/kernel-static: `cut` unwraps a cached rkyv SPIR-V entry, `stats` profiles a .dis."""
import re
import struct
import sys


def cut(src, dst):
    # the cache entry is rkyv: the module's words first, the struct after; cut after the last OpFunctionEnd
    d = open(src, 'rb').read()
    n = len(d) // 4
    w = struct.unpack('<%dI' % n, d[:n * 4])
    i = last = 5
    while i < n:
        wc, op = w[i] >> 16, w[i] & 0xffff
        if wc == 0 or op > 6000 or i + wc > n:
            break
        i += wc
        if op == 56:
            last = i
    open(dst, 'wb').write(d[:last * 4])


def stats(dis, label, h):
    lines = open(dis).read().split('\n')
    lab = {m.group(1): i for i, l in enumerate(lines) if (m := re.match(r'\s*(%\w+) = OpLabel', l))}
    loads = lambda seg: sum(1 for x in seg if 'OpLoad' in x and 'Aligned' in x)
    calls = lambda seg: sum(1 for x in seg if 'OpFunctionCall' in x)
    loops = []
    for i, l in enumerate(lines):
        m = re.search(r'OpLoopMerge (%\w+) ', l)
        if not m:
            continue
        j = i
        while not re.match(r'\s*%\w+ = OpLabel', lines[j]):
            j -= 1
        seg = lines[j:lab.get(m.group(1), i)]
        loops.append(f"loop@{i}: {len(seg)} lines, {calls(seg)} calls, {loads(seg)} global loads")
    print(f"{label} {h}: {len(lines)} lines, {calls(lines)} calls, {loads(lines)} global loads, "
          f"{sum('OpControlBarrier' in x for x in lines)} barriers, "
          f"{sum('Workgroup' in x and 'OpVariable' in x for x in lines)} LDS vars; "
          + ("; ".join(loops) or "no loops"))


if __name__ == '__main__':
    {'cut': cut, 'stats': stats}[sys.argv[1]](*sys.argv[2:])
