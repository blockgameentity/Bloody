"""Which pixels of a TL image dump are hair? (CPU only; plain python, no numpy.)

    python3 -I scripts/hair_pixels.py <dump dir: at-N or a dir holding images/index.txt> [--id 6] [--n 6] [--hash ce74af93]

Reads `images/index.txt` of a `VICTORY_DUMP_IMAGES=<hash>:...` dump, takes every full-frame 4-byte image the
program reads (the G-buffer RT0 has the material id in its alpha byte: 6 = hair, 29 = skin, see
docs/status/hair-lit-2026-12-19.md), and prints per image the material histogram. Then it lists 8x4 blocks
(`ARCHDIFF_TL_PIXEL` is the block's top-left; x % 8 == 0, y % 4 == 0) whose 32 pixels are all that id, spread
over the frame, with the `tl_oracle` command for each. Prints `NO HAIR` and the id counts when the frame has
none: then the dump says nothing about hair and the next load must dump at another time.
"""
import os
import re
import sys
import shlex
from pathlib import Path


def parse(index_path):
    ents, cur = [], None
    for line in Path(index_path).read_text().splitlines():
        if not line.startswith(' '):
            m = re.search(r'-> (\S+)$', line)
            cur = {'raw': (m.group(1) if m else None), 'head': line.strip()}
            ents.append(cur)
        elif cur is not None and 'IMAGE' in line:
            cur['desc'] = line.strip()
    return ents


def material_ids(rgba):
    """Match the harness material census. The top three bits carry other flags."""
    return rgba[3::4].translate(bytes(i & 31 for i in range(256)))


def main():
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return 2
    root = os.path.abspath(a[0])
    opt = lambda k, d: a[a.index(k) + 1] if k in a else d
    want, n, hsh = int(opt('--id', 6)), int(opt('--n', 6)), opt('--hash', 'ce74af93')
    idx = os.path.join(root, 'images', 'index.txt')
    if not os.path.exists(idx):
        print(f'no {idx}: the dump was cut (PSS ceiling, staging budget?) or never ran')
        return 1
    repo = os.getcwd()
    cands, rt0 = [], None
    for e in parse(idx):
        if hsh not in e['head']:
            continue
        raw = e['raw'] and (e['raw'] if os.path.isabs(e['raw']) else os.path.join(repo, e['raw'])) + '.raw'
        if not raw or not os.path.exists(raw):
            alt = os.path.join(root, 'images', os.path.basename(e['raw'] or '') + '.raw')
            raw = alt if os.path.exists(alt) else None
        if not raw:
            continue
        d = e.get('desc', '')
        if ' rt0 ' in e['head'] + ' ':
            rt0 = (raw, e['head'])
        if re.search(r"vkfmt=(37|43) \d+x\d+", d):
            w, h = (int(x) for x in re.search(r'vkfmt=\d+ (\d+)x(\d+)', d).groups())
            if w * h * 4 == os.path.getsize(raw) and w >= 1280:
                cands.append((raw, w, h, d))
    m = re.search(r'rt0 (\d+)x(\d+)', rt0[1]) if rt0 else None
    litarg = f'{rt0[0]}:{m.group(1)}x{m.group(2)}' if rt0 and m else '<rt0 raw>:WxH'
    best = None
    known_hair = "ce74af936e809178".startswith(hsh) and len(hsh) >= 8
    full = re.search(r"(\b[0-9a-f]{16})\(", rt0[1]).group(1) if rt0 else hsh
    for raw, w, h, d in cands:
        # This program reads the material G-buffer from table 0 offset 0x920.
        # Other RGBA textures can have more matching bytes in a sparse shot.
        if known_hair and not raw.endswith("-r0s73-srv.raw"):
            continue
        with open(raw, 'rb') as f:
            al = material_ids(f.read())
        tot = {v: al.count(bytes([v])) for v in sorted({0, 1, 5, 6, 7, 29, want})}
        print(f'{os.path.basename(raw)}: material counts {tot}  ({d[:60]})')
        if best is None or tot[want] > best[0]:
            best = (tot[want], raw, w, h, al)
    if known_hair and best is None:
        print("No material G-buffer at r0s73. Cannot select a hair block.")
        return 3
    if not best or not best[0]:
        print(f'NO HAIR (alpha {want}) in any full-frame 4-byte image: this frame has no hair on screen (or the G-buffer is empty).')
        return 3
    cnt, raw, w, h, al = best
    print(f'\n{cnt} px of id {want} in {os.path.basename(raw)} ({w}x{h}); 8x4 blocks that are all id {want}:')
    blocks = []
    for by in range(0, h - 3, 4):
        rows = [al[(by + r) * w:(by + r + 1) * w] for r in range(4)]
        for bx in range(0, w - 7, 8):
            if all(rows[r][bx:bx + 8] == bytes([want]) * 8 for r in range(4)):
                blocks.append((bx, by))
    print(f'{len(blocks)} blocks')
    step = max(1, len(blocks) // n)
    for bx, by in blocks[::step][:n]:
        print(f'ARCHDIFF_TL={shlex.quote(root)} ARCHDIFF_TL_HASH={shlex.quote(full)} ARCHDIFF_TL_PIXEL={bx},{by} ARCHDIFF_TL_LIT={shlex.quote(litarg)} '
              'HEAVY_EXCLUSIVE=1 CARGO_BUILD_JOBS=8 scripts/heavy nice -n 19 scripts/shell cargo test -p victory-spirv-emit --lib tl_oracle::tl_oracle -- --ignored --nocapture')
    return 0


if __name__ == "__main__":
    sys.exit(main())
