"""Who else touches the buffers a kernel family writes? (CPU only: reads a finished run's frame-dump.txt.)

    scripts/shell python3 -I scripts/range_consumers.py <frame-dump.txt> <producer> [--rpf <shaders.rpf>] [--show N]

`<producer>` is a substring of the dispatch label (`bvh_skinning`, a hash, a kernel name). The dump needs
`VICTORY_DUMP_VIEWS=all-named` (or at least the producers and the suspected consumers) with `--frame-dump`.
For every producer program the console disassembly names its UAV views (`UsedResource kind: Uav`, as
`kernel_views.py` does); their host ranges are the *written ranges*. Every other draw/dispatch `[VIEWS]` block
is then checked for a view that overlaps one, and the verdict says `NO CONSUMER` only over the programs the dump
actually holds views for (printed: the number of distinct programs and blocks examined, and which came before
the producers in the frame). Not covered: vertex/index buffers bound through the input assembler and
`ExecuteIndirect` argument buffers (not in `[VIEWS]`), CPU readbacks.
"""
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kernel_views as kv  # noqa: E402

HEAD = re.compile(r'^  #(\d+) .*?(compute|vertex|pixel|mesh)[:+]?\S*?:?([0-9a-f]{16})\(([^)]*)\)')
VIEWS = re.compile(r'\[VIEWS\] (?:compute|vertex|mesh|pixel):?([0-9a-f]{16})\(([^)]*)\)')
ROW = re.compile(r'^\s*table(\d+)\+0x([0-9a-f]+) slot (\d+): len=(\d+) .*?host=0x([0-9a-f]+)')


def blocks(path):
    """Yield (dispatch line, hash, name, [(table, offset, len, host)]) per [VIEWS] block."""
    last = ''
    cur = None
    for line in open(path, errors='replace'):
        if line.startswith('  #') or line.startswith('  ['):
            last = line.strip()
        m = VIEWS.search(line)
        if m:
            if cur:
                yield cur
            cur = (last, m[1], m[2], [])
            continue
        if cur is not None:
            r = ROW.match(line)
            if r:
                cur[3].append((int(r[1]), int(r[2], 16), int(r[4]), int(r[5], 16)))
            elif line.strip() and not line.startswith('      '):
                yield cur
                cur = None
    if cur:
        yield cur


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    rpf = argv[argv.index('--rpf') + 1] if '--rpf' in argv else kv.DEFAULT_RPF
    show = int(argv[argv.index('--show') + 1]) if '--show' in argv else 25
    for opt in ('--rpf', '--show'):
        if opt in argv:
            args.remove(argv[argv.index(opt) + 1])
    dump, prod = args[0], args[1]
    binary = os.environ.get('VICTORY_BIN', 'target/release/victory')
    all_blocks = list(blocks(dump))
    used = {}
    written = []  # (lo, hi, producer hash)
    prod_hashes = set()
    first_prod = None
    for i, (disp, h, name, rows) in enumerate(all_blocks):
        if prod not in disp and prod not in name and prod != h:
            continue
        prod_hashes.add(h)
        first_prod = i if first_prod is None else first_prod
        if h not in used:
            used[h] = kv.used_resources(h + '' if len(h) == 16 else h, rpf, binary)[0]
        uav = {(off, slot) for kind, off, slot in used[h] if kind == 'Uav'}
        for table, off, n, host in rows:
            if (off, table) in uav and n > 0:
                written.append((host, host + n, h))
    if not written:
        print(f'no producer [VIEWS] block matching {prod!r} with a UAV view in {dump}')
        return 1
    merged = []
    for lo, hi, h in sorted(written):
        if merged and lo <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], hi)
            merged[-1][2].add(h)
        else:
            merged.append([lo, hi, {h}])
    print(f'{len(prod_hashes)} producer programs, {len(merged)} written range(s), {sum(hi - lo for lo, hi, _ in merged) / 1e6:.1f} MB:')
    for lo, hi, hs in merged[:10]:
        print(f'  host {lo:#x}..{hi:#x} ({(hi - lo) / 1e6:.2f} MB) written by {",".join(sorted(x[:8] for x in hs))}')
    hits = defaultdict(lambda: [0, 0, set()])  # (hash,name) -> [blocks, overlap bytes, "tN+off"]
    progs = set()
    for i, (disp, h, name, rows) in enumerate(all_blocks):
        if h in prod_hashes:
            continue
        progs.add(h)
        for table, off, n, host in rows:
            if n <= 0:
                continue
            for lo, hi, _ in merged:
                if host < hi and host + n > lo:
                    e = hits[(h, name)]
                    e[0] += 1
                    e[1] += min(hi, host + n) - max(lo, host)
                    e[2].add(f't{table}+{off:#x}')
                    break
    print(f'examined {len(all_blocks)} [VIEWS] blocks of {len(progs)} non-producer programs')
    if not hits:
        print('verdict: NO CONSUMER among the examined programs')
        return 0
    print(f'verdict: {len(hits)} program(s) have a view overlapping a written range:')
    for (h, name), (nb, nbytes, slots) in sorted(hits.items(), key=lambda kv_: -kv_[1][1])[:show]:
        print(f'  {h[:8]} {name}: {nb} block(s), up to {nbytes / 1e6:.2f} MB overlap, views {", ".join(sorted(slots)[:6])}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
