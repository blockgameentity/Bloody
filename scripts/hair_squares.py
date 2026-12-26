"""Which input makes an 8x8 hair square lack a light? (CPU only; plain python, no numpy.)

    scripts/shell python3 -I scripts/hair_squares.py <out>/at-<s> --views <views dir> [--tile tx,ty] [--n 12] [--ratio 3]
    scripts/shell python3 -I scripts/hair_squares.py --self-test

Reads the dump of docs/status/hair-squares-2026-12-26.md (the load command is there). It finds pairs of neighbouring
hair tiles in the lit target, one dark and one bright with a hard step on their common border, and follows every light
of the bright tile through the shadow-mask chain, in GPU order:
  0c9f3d9e HairOnly -> b2c93c42 NoHair -> f2c83cc9 trace -> 0b73116f denoise -> TL (what the lighting draw read)
Per dark tile it prints the light, its index word and the atlas block at each stage, and the FIRST stage at which the
tile's shadow value is under half its neighbour's. The same test on neighbouring hair tiles WITHOUT a brightness step
(control) says how often a natural shadow edge gives that verdict: believe a verdict only well above its control rate.

Layout, read from the console code: index texel = tile + offset[channel] / 8, channel = light record +0x54 bits 0..8
(0x1ff = no shadow). Word < 256: the whole tile's value. Else slot = word - 256 in the atlas: column slot % columns
(each 4 texels wide when two pixels share a byte, else 8), row slot / columns (8 texels high).
"""
import re
import struct
import sys
import tempfile
from collections import Counter
from pathlib import Path

HAIR_TL = ('ce74af93', 'e29521a5')
# Producer -> (index slot, atlas slots) of its second root table, in GPU order.
CHAIN = (('0c9f3d9e', 14, (12, 13)), ('b2c93c42', 14, (12, 13)), ('f2c83cc9', 12, (10, 11)), ('0b73116f', None, (2,)))
NO_CHANNEL = 0x1ff
HEAD = re.compile(r'^(.*) frame=(\d+) (\S+) (\d+)x(\d+)(?:x(\d+))? -> (\S.*)$')
NAME = re.compile(r'^r(\d+)s(\d+)-(uav|srv)(?:-after-([0-9a-f]+)-(\d+))?$')


class Image:
    def __init__(self, w, h, d, data, vk='', fmt=0):
        self.w, self.h, self.d, self.data, self.vk, self.fmt = w, h, d, data, vk, fmt
        self.bpp = len(data) // (w * h * d)

    def at(self, x, y, z=0):
        """The texel's first 1, 2 or 4 bytes as a number; None outside the image."""
        if not (0 <= x < self.w and 0 <= y < self.h and 0 <= z < self.d):
            return None
        i = ((z * self.h + y) * self.w + x) * self.bpp
        return int.from_bytes(self.data[i:i + min(self.bpp, 4)], 'little')

    def block(self, x, y, w, h):
        if x < 0 or y < 0 or x + w > self.w or y + h > self.h:
            return None
        return b''.join(self.data[((y + r) * self.w + x) * self.bpp:((y + r) * self.w + x + w) * self.bpp] for r in range(h))


class Entry:
    def __init__(self, order, label, frame, name, size, raw):
        self.order, self.label, self.frame, self.name, self.size, self.raw = order, label, frame, name, size, raw
        self.vk, self.fmt, self.image = '', 0, None
        m = NAME.match(name)
        self.root, self.slot = (int(m[1]), int(m[2])) if m else (None, None)
        self.after, self.run = (m[4][:8], int(m[5])) if m and m[4] else (None, 0)

    def load(self):
        if self.image is None:
            self.image = Image(*self.size, self.raw.read_bytes(), self.vk, self.fmt)
        return self.image


def read_index(images):
    out = []
    for line in (images / 'index.txt').read_text().splitlines():
        m = HEAD.match(line)
        if m:
            raw = images / (Path(m[7]).name + '.raw')
            out.append(Entry(len(out), m[1], int(m[2]), m[3], (int(m[4]), int(m[5]), int(m[6] or 1)), raw))
            if not raw.exists():
                out.pop()
        elif out and (v := re.search(r'vk_image=(0x[0-9a-f]+) vkfmt=(\d+)', line)):
            out[-1].vk, out[-1].fmt = v[1], int(v[2])
    return out


class Constants:
    def __init__(self, cb, offsets, lights):
        self.columns, self.slots = struct.unpack_from('<II', cb, 0x50)
        self.packed = struct.unpack_from('<I', cb, 0x88)[0] & 1
        self.tile_w = 4 if self.packed else 8
        self.offsets, self.lights = offsets, lights

    def channel(self, light):
        at = light * 512 + 0x54
        return struct.unpack_from('<I', self.lights, at)[0] & NO_CHANNEL if at + 4 <= len(self.lights) else NO_CHANNEL

    def offset(self, ch):
        return struct.unpack_from('<ii', self.offsets, ch * 8) if ch * 8 + 8 <= len(self.offsets) else (0, 0)


def read_constants(views, frame):
    """The buffers of the hair lighting draw, from the views dump nearest to `frame`."""
    dirs = sorted((d for d in views.glob('f*') if (d / 'frame-dump.txt').exists()), key=lambda d: abs(int(d.name[1:]) - frame))
    for d in dirs:
        found, inside, where = {}, False, None
        for line in (d / 'frame-dump.txt').read_text(errors='replace').splitlines():
            if '[VIEWS]' in line:
                inside, where = any(h in line for h in HAIR_TL), None
            elif inside and (m := re.match(r'\s+table(\d+)\+(0x[0-9a-f]+) slot', line)):
                where = (int(m[1]), int(m[2], 16))
            elif inside and where and (m := re.match(r'\s+bin: \d+ bytes of \S+ in (\S+)', line)):
                found.setdefault(where, d / m[1])
        need = [(0, 0x1640), (1, 0x60), (0, 0x360)]
        if all(k in found and found[k].exists() for k in need):
            return Constants(*(found[k].read_bytes() for k in need)), int(d.name[1:])
    return None, None


class Stage:
    def __init__(self, name, index, atlas):
        self.name, self.index, self.atlas = name, index, atlas

    def word(self, c, tx, ty, ch):
        ox, oy = c.offset(ch)
        return self.index.at(tx + ox // 8, ty + oy // 8) if self.index else None

    def texels(self, c, word):
        slot = word - 256
        return self.atlas.block(slot % c.columns * c.tile_w, slot // c.columns * 8, c.tile_w, 8) if self.atlas and c.columns else None

    def value(self, c, tx, ty, ch):
        """(shadow value 0..1 or None, what was read)."""
        w = self.word(c, tx, ty, ch)
        if w is None:
            return None, 'outside the index image'
        if w < 256:
            return min(1.0, w / (15 if c.packed else 255)), f'word {w}'
        b = self.texels(c, w)
        if b is None:
            return None, f'word {w:#x} (slot {w - 256} is outside the atlas)'
        v = sum((x & 15) + (x >> 4) for x in b) / (30 * len(b)) if c.packed else sum(b) / (255 * len(b))
        return v, f'word {w:#x} atlas mean {v:.2f} zero bytes {b.count(0)}/{len(b)}'


class Chain:
    """One frame: what the hair lighting read, and the producer snapshots that made it."""

    def __init__(self, entries):
        self.notes = []
        users = [e for e in entries if e.after is None and any(h in e.label for h in HAIR_TL)]
        index = [e for e in users if e.name == 'r0s121-srv']
        if not index:
            raise SystemExit('no hair lighting snapshot with its index image (r0s121): nothing to follow')
        makers = [e for e in entries if e.after and any(e.after == h and e.slot == s for h, s, _ in CHAIN)]

        def same(user, e):
            a, b = user.load(), e.load()
            if a.data == b.data:
                return 1.0
            n = min(len(a.data), len(b.data)) // a.bpp
            return sum(a.data[i * a.bpp:(i + 1) * a.bpp] == b.data[i * a.bpp:(i + 1) * a.bpp] for i in range(n)) / max(n, 1)
        # The recording frame of a list is not its game frame, so pair by content: nothing writes the index after the last maker.
        best = None
        for u in index:
            for e in (e for e in makers if e.order < u.order):
                key = (same(u, e), u.order, e.order)
                if best is None or key > best[0]:
                    best = (key, u, e)
        self.user = best[1] if best else index[-1]
        self.match = best[0][0] if best else 0.0
        anchor = best[2].order if best else self.user.order
        group = [e for e in users if e.frame == self.user.frame]
        self.group = group
        read = {e.name: e for e in group if e.label == self.user.label}
        self.lists, self.material = read.get('r1s10-srv'), read.get('r0s73-srv')
        lit = [e for e in group if e.name == 'rt0']
        self.lit = lit[-1] if lit else None
        atlas = read.get('r0s145-srv')
        self.stages, now_index, now_atlas, first = [], None, None, None
        for h, slot, atlas_slots in CHAIN:
            own = [e for e in entries if e.after == h]
            runs = {}
            for e in own:
                runs.setdefault(e.run, []).append(e)
            if h == '0b73116f':
                pick = [r for r in runs.values() if anchor < r[0].order < self.user.order]
                pick = pick[0] if pick else None
            else:
                pick = [r for r in runs.values() if r[0].order <= anchor]
                pick = pick[-1] if pick else None
            if pick is None:
                self.notes.append(f'no snapshot of {h} belongs to this frame')
                continue
            now_index = next((e.load() for e in pick if e.slot == slot), now_index)
            mine = [e for e in pick if e.slot in atlas_slots]
            now_atlas = next((e.load() for e in mine if atlas and e.vk == atlas.vk), now_atlas or (mine[0].load() if mine else None))
            first = first if first is not None else pick[0].order
            self.stages.append(Stage(h, now_index, now_atlas))
        self.stages.append(Stage('TL', self.user.load(), atlas.load() if atlas else None))
        old = [e for e in entries if first is not None and e.order < first and e.vk]
        self.before = Stage('previous frame', next((e.load() for e in reversed(old) if e.vk == self.user.vk), None),
                            next((e.load() for e in reversed(old) if atlas and e.vk == atlas.vk), None))
        srv = [e for e in entries if e.after is None and '0c9f3d9e' in e.label and (first is None or e.order <= first)]
        self.own_list = next((e for e in reversed(srv) if e.name == 'r1s6-srv'), None)
        self.own_class = next((e for e in reversed(srv) if e.name == 'r1s5-srv'), None)


def lights_of(image, tx, ty):
    """Slice 0 holds first | last << 16 of the mask words, slice 1 + k the lights 32k..32k+31; -1 = none."""
    head = image.at(tx, ty, 0)
    if head in (None, 0xffffffff):
        return set()
    out = set()
    for k in range(head & 0xffff, min(head >> 16, image.d - 2) + 1):
        mask = image.at(tx, ty, 1 + k) or 0
        out |= {32 * k + b for b in range(32) if mask >> b & 1}
    return out


def brightness(lit, x, y, w, h):
    b = lit.block(x, y, w, h)
    if lit.fmt == 97:
        v = struct.unpack(f'<{len(b) // 2}e', b)
        rgb = [t if t == t and abs(t) != float('inf') else 0.0 for i, t in enumerate(v) if i & 3 != 3]
    else:
        rgb = [t for i, t in enumerate(b) if i & 3 != 3]
    return sum(rgb) / (w * h)


def find_pairs(lit, material, ratio):
    """[(dark tile, bright tile)] with a hard step on the border, one per dark tile, and control pairs without a step."""
    hair, mean = set(), {}
    ids = material.data[3::4].translate(bytes(i & 31 for i in range(256)))
    for ty in range(min(lit.h, material.h) // 8):
        rows = [ids[(ty * 8 + r) * material.w:(ty * 8 + r + 1) * material.w] for r in range(8)]
        if not any(6 in r for r in rows):
            continue
        for tx in range(min(lit.w, material.w) // 8):
            if sum(r.count(6, tx * 8, tx * 8 + 8) for r in rows) >= 48:
                hair.add((tx, ty))
                mean[tx, ty] = brightness(lit, tx * 8, ty * 8, 8, 8)
    floor = 1e-6
    bad, control = {}, []
    for (tx, ty) in sorted(hair):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            o = (tx + dx, ty + dy)
            if o not in hair:
                continue
            m, n = mean[tx, ty], mean[o]
            if n > floor and n / max(m, floor) >= ratio:
                # The pixel lines on both sides of the common border.
                if dx:
                    x = tx * 8 + (7 if dx > 0 else 0)
                    here, there = brightness(lit, x, ty * 8, 1, 8), brightness(lit, x + dx, ty * 8, 1, 8)
                else:
                    y = ty * 8 + (7 if dy > 0 else 0)
                    here, there = brightness(lit, tx * 8, y, 8, 1), brightness(lit, tx * 8, y + dy, 8, 1)
                if there / max(here, floor) >= ratio * 0.8 and n > mean.get(bad.get((tx, ty)), 0):
                    bad[tx, ty] = o
            elif dx + dy > 0 and max(m, n) > floor and max(m, n) / max(min(m, n), floor) < 1.3:
                control.append(((tx, ty), o))
    return sorted(bad.items()), control[::max(1, len(control) // 400)], len(hair)


def judge(chain, c, dark, bright, owners=None):
    """(verdict, lines). `owners`: word -> count over the index image the lighting read."""
    lines, verdict = [], None
    mine, other = set(), set()
    if chain.lists:
        mine, other = (lights_of(chain.lists.load(), *t) for t in (dark, bright))
    for light in sorted(mine & other):
        ch = c.channel(light)
        if ch == NO_CHANNEL:
            continue
        trace = [(s, s.value(c, *dark, ch), s.value(c, *bright, ch)) for s in chain.stages]
        a, b = trace[-1][1][0], trace[-1][2][0]
        if b is None or b < 0.2 or (a is not None and a >= 0.5 * b):
            continue
        # The stage after which the tile stays wrong to the end.
        at = len(trace) - 1
        while at > 0:
            _, (pa, _), (pb, _) = trace[at - 1]
            if pb is None or pb < 0.2 or (pa is not None and pa >= 0.5 * pb):
                break
            at -= 1
        stage = trace[at][0]
        word = stage.word(c, *dark, ch)
        kind = 'index word' if word is None or word < 256 else 'atlas texels'
        last = chain.stages[at - 1].word(c, *dark, ch) if at else None
        if at and kind == 'atlas texels' and last != word:
            kind = 'index word (moved to another slot)'
        verdict = verdict or f'{stage.name}: {kind}'
        lines.append(f'  light {light} channel {ch}: first wrong after {stage.name}, {kind}')
        lines += [f'    {s.name:9} dark {x[1]} | bright {y[1]}' for s, x, y in trace]
        ox, oy = c.offset(ch)
        lines.append(f'    index texel dark ({dark[0] + ox // 8},{dark[1] + oy // 8}) bright ({bright[0] + ox // 8},{bright[1] + oy // 8})')
        final = chain.stages[-1].word(c, *dark, ch)
        if final is not None and final >= 256:
            if owners and owners[final] > 1:
                lines.append(f'    NOTE word {final:#x} is held by {owners[final]} index texels: a stale word or a slot given out twice')
            if final - 256 >= c.slots:
                lines.append(f'    NOTE slot {final - 256} is past the {c.slots} slots of the atlas')
            if chain.before.word(c, *dark, ch) == final:
                lines.append('    NOTE same word as in the previous frame: not written this frame?')
            old = chain.before.texels(c, final)
            if old is not None and len(set(old)) > 1 and old == chain.stages[-1].texels(c, final):
                lines.append('    NOTE the atlas block is byte-equal to the previous frame: not written this frame?')
        if chain.own_list and light not in lights_of(chain.own_list.load(), *dark):
            lines.append('    NOTE the light is missing from the tile list 0c9f3d9e read: it never evaluated it')
        if chain.own_class and not (chain.own_class.load().at(dark[0] // 2, dark[1] // 2) or 0) >> 6 & 1:
            lines.append('    NOTE bit 6 of the 16x16 class texel 0c9f3d9e read is 0: it skipped the tile')
    missing = sorted(other - mine)
    if missing:
        texels = [f'light {l} = slice {1 + l // 32} bit {l % 32}' for l in missing[:8]]
        lines.append(f'  tile light list texel ({dark[0]},{dark[1]}) lacks ' + ', '.join(texels))
        verdict = verdict or 'TL: tile light list'
    return verdict or 'no shadow word, atlas texel or light list differs', lines


def report(chain, c, tile, n, ratio, out=print):
    if not (chain.lit and chain.material):
        out('no rt0 or material image (r0s73) beside the hair lighting snapshot')
        return None
    bad, control, hair = find_pairs(chain.lit.load(), chain.material.load(), ratio)
    if tile:
        near = [(tile[0] + dx, tile[1] + dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        near = [t for t in near if 0 <= t[0] < chain.lit.load().w // 8 and 0 <= t[1] < chain.lit.load().h // 8]
        bad = [(tile, max(near, key=lambda t: brightness(chain.lit.load(), t[0] * 8, t[1] * 8, 8, 8)))]
    out(f'{hair} hair tiles, {len(bad)} dark squares, {len(control)} control pairs')
    img = chain.user.load()
    owners = Counter(w for y in range(img.h) for x in range(img.w) if (w := img.at(x, y)) >= 256)
    seen = Counter()
    for i, (dark, bright) in enumerate(bad):
        verdict, lines = judge(chain, c, dark, bright, owners)
        seen[verdict] += 1
        if i < n:
            out(f'\nsquare tile {dark} (pixel {dark[0] * 8},{dark[1] * 8}) against {bright}: {verdict}')
            for line in lines:
                out(line)
    base = Counter(v for a, b in control for v in {judge(chain, c, a, b)[0], judge(chain, c, b, a)[0]})
    out('\nverdict                                              squares   control')
    for v, k in seen.most_common():
        out(f'{v:50} {k:4} {100 * k / len(bad):4.0f} % {100 * base[v] / max(1, len(control)):6.0f} %')
    if not bad:
        out('NO DARK SQUARES in this dump: it says nothing about the defect. Look at rt0 and try another at-<s>, or --ratio 2.')
    return seen


def run(root, views, tile, n, ratio, out=print):
    images = root / 'images'
    if not (images / 'index.txt').exists():
        out(f'no {images}/index.txt: no dump round ran (search the log for "image dump")')
        return None
    chain = Chain(read_index(images))
    c, frame = read_constants(views, chain.user.frame)
    if c is None:
        out(f'no views dump in {views} holds table0+0x1640, table1+0x60 and table0+0x360 of the hair lighting draw')
        return None
    out(f'lighting snapshot of frame {chain.user.frame}, constants of frame {frame}; index image equals its last maker\'s in {100 * chain.match:.2f} % of texels')
    out(f'atlas: {c.columns} columns, {c.slots} slots, {"two pixels a byte" if c.packed else "one byte a pixel"}')
    for note in chain.notes:
        out('note: ' + note)
    if chain.match < 0.999:
        out('WARNING the producers and the lighting are not of one frame, or something wrote the index image in between')
    atlas = chain.stages[-1].atlas
    if atlas and c.columns * c.tile_w > atlas.w:
        out(f'WARNING {c.columns} columns do not fit the {atlas.w} texel wide atlas: the constants are of another moment, trust nothing below')
    return report(chain, c, tile, n, ratio, out)


def self_test():
    """Three made-up faults on a 64x64 screen, each found at its own stage."""
    with tempfile.TemporaryDirectory() as tmp:
        root, tiles = Path(tmp), 8
        images, views = root / 'at-75' / 'images', root / 'views' / 'f10'
        images.mkdir(parents=True)
        views.mkdir(parents=True)
        lines = []

        def put(label, name, w, h, d, data, vk, fmt, frame=10):
            base = f'{len(lines):03}-x-{name}'
            (images / f'{base}.raw').write_bytes(data)
            size = f'{w}x{h}' + (f'x{d}' if d > 1 else '')
            lines.append(f'{label} frame={frame} {name} {size} -> /gone/{base}\n  IMAGE vk_image={vk} vkfmt={fmt} {w}x{h} mips=1\n  content')
        # Channel 1 sits 8 tiles right in the index image; 8 columns, one byte a pixel.
        cb = bytearray(0x100)
        struct.pack_into('<II', cb, 0x50, 8, 64)
        lights = bytearray(1024)
        struct.pack_into('<I', lights, 0x54, 1)
        struct.pack_into('<I', lights, 512 + 0x54, NO_CHANNEL)
        for name, data in (('cb.bin', cb), ('off.bin', struct.pack('<iiii', 0, 0, 64, 0)), ('li.bin', lights)):
            (views / name).write_bytes(data)
        (views / 'frame-dump.txt').write_text(
            '    [VIEWS] vertex:1+pixel:ce74af936e809178(TL) (block #1)\n'
            '      table0+0x360 slot 27: len=1024\n        bin: 1024 bytes of 0x1 in li.bin\n'
            '      table0+0x1640 slot 178: len=256\n        bin: 256 bytes of 0x2 in cb.bin\n'
            '      table1+0x60 slot 3: len=16\n        bin: 16 bytes of 0x3 in off.bin\n')
        flat, slot, listed = (1, 1), (4, 1), (1, 4)
        words = [0] * (16 * tiles)
        for ty in range(tiles):
            for tx in range(tiles):
                words[ty * 16 + 8 + tx] = 255
        words[1 * 16 + 8 + 1] = 0
        words[1 * 16 + 8 + 4] = 256 + 9
        index = struct.pack(f'<{len(words)}H', *words)
        good = bytes([255]) * (64 * 64)
        holed = bytearray(good)
        for r in range(8):
            holed[(8 + r) * 64 + 8:(8 + r) * 64 + 16] = bytes(8)
        for h, i, atlas_slots in CHAIN:
            if i:
                put(h, f'r1s{i}-uav-after-{h}-1', 16, 8, 1, index, '0xa', 74)
            put(h, f'r1s{atlas_slots[0]}-uav-after-{h}-1', 64, 64, 1, good if h in ('0c9f3d9e', 'b2c93c42') else bytes(holed), '0xb', 13)
        mask = [3] * 64
        mask[listed[1] * 8 + listed[0]] = 1
        lit = bytearray()
        for y in range(64):
            for x in range(64):
                lit += struct.pack('<4e', *((0.01 if (x // 8, y // 8) in (flat, slot, listed) else 1.0,) * 3), 1.0)
        tl = '606e9beec814e224(VS)+ce74af936e809178(TL)'
        put(tl, 'rt0', 64, 64, 1, bytes(lit), '0xc', 97)
        put(tl, 'r0s121-srv', 16, 8, 1, index, '0xa', 74)
        put(tl, 'r0s145-srv', 64, 64, 1, bytes(holed), '0xb', 13)
        put(tl, 'r0s73-srv', 64, 64, 1, bytes([0, 0, 0, 6]) * 4096, '0xd', 37)
        put(tl, 'r1s10-srv', 8, 8, 2, struct.pack('<128I', *[0] * 64, *mask), '0xe', 98)
        (images / 'index.txt').write_text('\n'.join(lines) + '\n')
        said = []
        seen = run(root / 'at-75', root / 'views', None, 12, 3.0, said.append)
        want = {'0c9f3d9e: index word': 1, 'f2c83cc9: atlas texels': 1, 'TL: tile light list': 1}
        assert dict(seen) == want, '\n'.join(said)
        assert any('100.00 %' in s for s in said) and any('light 1 = slice 1 bit 1' in s for s in said), '\n'.join(said)
        # Two pixels a byte: 0xf0 is one lit and one dark pixel.
        c = Constants(bytes(cb[:0x88]) + b'\x01' + bytes(cb[0x89:]), struct.pack('<ii', 0, 0), lights)
        s = Stage('t', Image(1, 1, 1, struct.pack('<H', 256)), Image(32, 8, 1, b'\xf0' * 256))
        assert c.tile_w == 4 and abs(s.value(c, 0, 0, 0)[0] - 0.5) < 1e-6
    print('self-test ok')
    return 0


def main(a):
    if a[:1] == ['--self-test']:
        return self_test()
    if not a or '--views' not in a:
        print(__doc__)
        return 2

    def opt(key, default):
        return a[a.index(key) + 1] if key in a else default
    tile = opt('--tile', None)
    tile = tuple(int(v) for v in tile.split(',')) if tile else None
    seen = run(Path(a[0]), Path(opt('--views', '')), tile, int(opt('--n', 12)), float(opt('--ratio', 3)))
    return 0 if seen else 3


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
