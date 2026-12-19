"""Where does a compute kernel's memory live? (CPU only: reads a finished run's frame-dump.txt.)

    python3 -I scripts/kernel_views.py <frame-dump.txt> <program-hash> [--all] [--rpf <shaders.rpf>]
    VICTORY_BIN=target/release/victory (default) disassembles the program for its `UsedResource` list.

The `[VIEWS]` block a `--frame-dump` run prints after a dispatch lists every view of the shader's root
tables (`table<N>+0x<byte offset> slot ...`). The console program names the ones it uses (`UsedResource`:
kind, root slot = table N, `table_offset_dwords`). This joins the two and says per used resource whether
the bytes are
  HOST   a host import (`pool=false tiled=false`): the GPU reads/writes them over PCIe,
  TILE   a VRAM tile view (`tiled=true`),   POOL  a VRAM pool chunk (`pool=true`),
  IMAGE  a Vulkan image (VRAM),             -     unbound (`len=0`).
and sums bytes per placement, so "is this 40-instruction kernel reading 6 MB over PCIe?" is one command.
"""
import os
import re
import subprocess
import sys

DEFAULT_RPF = os.path.expanduser('~/gta6/GTA6.Xbox.v1.0.2.1-CYBERLEEK/shaders.rpf')
USED = re.compile(r'UsedResource \{ kind: (\w+), root: (\w+), table_offset_dwords: (\d+), .*?user_data: (\d+), slot: (\d+) \}')
THREADS = re.compile(r'threads: \[(\d+), (\d+), (\d+)\]')
VIEW = re.compile(r'^\s*table(\d+)\+0x([0-9a-f]+) slot (\d+): (.*)$')


def used_resources(h, rpf, binary):
    env = dict(os.environ, VICTORY_SHADER_ONLY=h)
    out = subprocess.run([binary, 'shader-info', '--disasm', rpf], env=env, capture_output=True, text=True).stdout
    used = [(m[0], int(m[2]) * 4, int(m[4])) for m in USED.findall(out)]
    th = THREADS.search(out)
    return used, tuple(map(int, th.groups())) if th else None


def classify(rest):
    if rest.startswith('IMAGE'):
        return 'IMAGE', 0
    n = int(re.search(r'len=(\d+)', rest).group(1))
    if n == 0:
        return '-', 0
    if 'tiled=true' in rest:
        return 'TILE', n
    if 'pool=true' in rest:
        return 'POOL', n
    return 'HOST', n


def blocks(path, h):
    """Yield (dispatch line, {(table, byte offset): rest}) per [VIEWS] block of program `h`."""
    cur = None
    last_dispatch = ''
    for line in open(path, errors='replace'):
        if line.startswith('  #') or line.startswith('  ['):
            last_dispatch = line.strip()
        if '[VIEWS]' in line:
            if cur:
                yield cur
            cur = (last_dispatch, {}) if h in line else None
            continue
        if cur is not None:
            m = VIEW.match(line)
            if m:
                cur[1][(int(m[1]), int(m[2], 16))] = m[4]
            elif line.strip() and not line.startswith('      '):
                yield cur
                cur = None
    if cur:
        yield cur


def main(argv):
    args = [a for a in argv if not a.startswith('--')]
    rpf = argv[argv.index('--rpf') + 1] if '--rpf' in argv else DEFAULT_RPF
    if '--rpf' in argv:
        args.remove(rpf)
    dump, h = args[0], args[1]
    used, threads = used_resources(h, rpf, os.environ.get('VICTORY_BIN', 'target/release/victory'))
    print(f'{h}: threads/group {threads}, {len(used)} used resources')
    shown = 0
    for dispatch, views in blocks(dump, h):
        print(f'\n{dispatch[:200]}')
        totals = {}
        for kind, off, slot in used:
            rest = views.get((slot, off))
            if rest is None:
                print(f'  {kind:3} table{slot}+{off:#x}: not in the dump')
                continue
            place, n = classify(rest)
            totals[(kind, place)] = totals.get((kind, place), 0) + n
            brief = ' '.join(t for t in rest.split() if re.match(r'(len|stride|dev|element_bytes|code|host|pool|tiled)=', t))
            print(f'  {kind:3} table{slot}+{off:#x}: {place:5} {n:>10} B  {brief if place != "IMAGE" else rest[:90]}')
        print('  bytes by placement: ' + ', '.join(f'{k}/{p} {n / 1e6:.2f} MB' for (k, p), n in sorted(totals.items())))
        shown += 1
        if '--all' not in argv:
            break
    if not shown:
        print('no [VIEWS] block for this program (run with VICTORY_FRAME_DUMP and VICTORY_DUMP_VIEWS=<hash>)')


if __name__ == '__main__':
    main(sys.argv[1:])
