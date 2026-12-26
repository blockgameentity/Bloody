#!/usr/bin/env python3
"""Check the facial-animation captures of VICTORY_FACE_GRAPH runs on the CPU.

    python3 -I scripts/face_graph.py target/loop/w321-mat [target/loop/w322-...] [--json] [--limit N]

Reads <run>/at-*/graph/f<frame>-<order>-<hash>.in only (a run, an at-* or a graph directory) and writes nothing.
Per frame, in submission order:
  a5008a46  C[M,3] = A[M,32] * B[32,3] with constant word 7 zero, recomputed in the console's binary16 grouping
  b43d76cd  its result scattered as rows of three halves; followed from the matrix that wrote the input
  44f78490  rows gathered from that table, checked when the followed scatters cover every source row
  93965358  the t75 graph values, unmapped vertices and quantisation endpoints of the packed positions

Every finding is a mismatch (both sides captured, they differ), absent (a sample is missing, short or damaged) or
unsupported (a shape these rules do not cover). Absent and unsupported samples are never counted as passes.
Only the captured programs are followed: an uncaptured job that rewrote a buffer shows as an input mismatch.
"gpu.*" parts have zero padding for a CPU half, so only the other parts (t0, cb) are compared CPU against GPU.
Exit code: 0 = matrices compared and nothing differs, 1 = a mismatch, 2 = no matrix compared or a bad directory.
"""
import argparse
import json
import math
import re
import struct
import sys
from collections import Counter
from pathlib import Path

MATRIX, SCATTER, GATHER, EXTRACT = "a5008a46", "b43d76cd", "44f78490", "93965358"
FORMAT_R16 = 0x43000002  # word 6 of the stamped record of the matrix program's typed views
MAX_FILE = 32 << 20
HALF_WAVE = 16  # consecutive matrix rows one 32-lane host subgroup writes
LARGE = 0.1  # graph values are metres of facial movement
NAME = re.compile(r"f(\d+)-(\d+)-([0-9a-f]{8})\.in")
HALF = struct.Struct("<e")


class Absent(Exception):
    """A sample that is missing, short or damaged."""


class Unsupported(Exception):
    """A complete sample of a shape that is not modelled."""


# --- capture files

def parse(blob):
    """{name: (title address, GPU bytes, CPU bytes)} of one .in file."""
    found, at = {}, 0
    while at < len(blob):
        if len(blob) - at < 32:
            raise Absent("damaged file: cut part header")
        name, address, size = struct.unpack_from("<16sQQ", blob, at)
        at += 32
        if size > (len(blob) - at) // 2:
            raise Absent("damaged file: cut part")
        try:
            name = name.rstrip(b"\0").decode("ascii")
        except UnicodeDecodeError:
            raise Absent("damaged file: part name") from None
        if not name or name in found:
            raise Absent("damaged file: part name")
        found[name] = address, blob[at:at + size], blob[at + size:at + 2 * size]
        at += 2 * size
    if not found:
        raise Absent("empty file")
    return found


def load(path):
    try:
        with path.open("rb") as f:
            blob = f.read(MAX_FILE + 1)
    except OSError as e:
        raise Absent(f"unreadable file: {e.strerror}") from None
    if len(blob) > MAX_FILE:
        raise Absent("file over the size limit")
    return parse(blob)


def need(parts, slot, size, skip=0):
    """`size` GPU bytes of a view, `skip` bytes into its capture."""
    name = f"gpu.{slot:x}"
    if name not in parts:
        raise Absent(f"{name} not captured")
    data = parts[name][1]
    if len(data) < skip + size:
        raise Absent(f"{name} is short")
    return data[skip:skip + size]


def base(parts, slot):
    return parts[f"gpu.{slot:x}"][0]


def words(data):
    return struct.unpack(f"<{len(data) // 4}I", data[:len(data) // 4 * 4])


def halves(data):
    return struct.unpack(f"<{len(data) // 2}e", data[:len(data) // 2 * 2])


def constants(parts, count):
    if "cb" not in parts:
        raise Absent("cb not captured")
    cb = words(parts["cb"][1])
    if len(cb) < count:
        raise Absent("cb is short")
    return cb


# --- binary16 arithmetic

def half(x):
    """Round a double to binary16, ties to even, overflow to infinity."""
    try:
        return HALF.unpack(HALF.pack(x))[0]
    except OverflowError:
        return math.copysign(math.inf, x)


def fma(a, b, c):
    """binary16 a * b + c. The product is exact in a double. The sum is inexact there only when it is a binary16
    value plus something far below its last place, never near a tie, so rounding twice gives the single rounding."""
    return half(a * b + c)


def dot(a, b):
    """v_pk_mul_f16 of elements 1 and 3, v_pk_fma_f16 of 0 and 2, v_add_f16 of the two, v_add_f16 to the sum."""
    total = 0.0
    for j in range(0, len(a), 4):
        x = fma(a[j], b[j], half(a[j + 1] * b[j + 1]))
        y = fma(a[j + 2], b[j + 2], half(a[j + 3] * b[j + 3]))
        total = half(total + half(x + y))
    return total


def same(x, y):
    return x == y or (x != x and y != y)


def unusable(values):
    return sum(not math.isfinite(v) for v in values)


# --- one frame

class Frame:
    def __init__(self, name):
        self.name = name
        self.counts = Counter()
        self.findings = []  # (kind, key, text)
        self.max_error = 0.0
        self.matrices = {}  # title address -> (rows, bytes)
        self.tables = {}  # title address -> {row: its six bytes}

    def note(self, kind, key, text):
        self.counts[kind] += 1
        self.findings.append((kind, key, text))

    def forget(self, start, size):
        """A job wrote these bytes: what was known of them is over."""
        end = start + size
        self.matrices = {a: m for a, m in self.matrices.items() if a >= end or a + len(m[1]) <= start}
        self.tables = {a: t for a, t in self.tables.items()
                       if not t or a + 6 * min(t) >= end or a + 6 * max(t) + 6 <= start}

    def add(self, path, key, program):
        self.counts[f"captures.{program}"] += 1
        try:
            parts = load(path)
            self.readback(key, parts)
            step = {MATRIX: self.matrix, SCATTER: self.scatter, GATHER: self.gather, EXTRACT: self.extract}.get(program)
            if step:
                step(key, parts)
            return
        except Absent as e:
            self.note("absent", key, str(e))
        except Unsupported as e:
            self.note("unsupported", key, str(e))
        # What this job wrote is not known, so nothing before it can be followed past it.
        if program in (MATRIX, SCATTER, GATHER):
            self.matrices.clear()
            self.tables.clear()

    def readback(self, key, parts):
        for name, (_, gpu, cpu) in parts.items():
            if name.startswith("gpu."):
                continue
            self.counts["readback_parts"] += 1
            if gpu != cpu:
                off = [i for i in range(0, len(gpu), 4) if gpu[i:i + 4] != cpu[i:i + 4]]
                self.counts["readback_mismatches"] += 1
                self.note("mismatch", key, f"{name}: CPU and GPU differ in {len(off)} words, first at +{off[0]:#x}")

    def matrix(self, key, parts):
        m, k, n, post = constants(parts, 8)[4:8]
        if (k, n, post) != (32, 3, 0) or not m:
            raise Unsupported(f"matrix {m}x{k}x{n} post {post}")
        if "t0" not in parts or len(parts["t0"][1]) < 0x60:
            raise Absent("t0 not captured whole")
        table = words(parts["t0"][1])
        if any(table[i] != FORMAT_R16 for i in (6, 14, 22)):
            raise Unsupported("matrix views " + " ".join(f"{table[i]:#x}" for i in (6, 14, 22)))
        out = need(parts, 0x40, 6 * m)
        a, b, got = halves(need(parts, 0, 64 * m)), halves(need(parts, 0x20, 192)), halves(out)
        columns = [b[i::3] for i in range(3)]
        want = [dot(a[32 * row:32 * row + 32], column) for row in range(m) for column in columns]
        wrong = [i for i in range(3 * m) if not same(want[i], got[i])]
        groups = sorted({i // 3 // HALF_WAVE for i in wrong})
        self.counts.update({
            "matrix_jobs": 1, "components": 3 * m, "component_errors": len(wrong),
            "row_groups": -(-m // HALF_WAVE), "bad_row_groups": len(groups),
            "bad_row_groups_upper": sum(g & 1 for g in groups), "matrix_input_nonfinite": unusable(a) + unusable(b),
            "matrix_want_nonfinite": unusable(want), "matrix_gpu_nonfinite": unusable(got)})
        if wrong:
            errors = [abs(want[i] - got[i]) for i in wrong]
            worst = max((math.inf if e != e else e) for e in errors)
            self.max_error = max(self.max_error, worst)
            first = wrong[0]
            rows = ",".join(f"{g * HALF_WAVE}-{min(m, (g + 1) * HALF_WAVE) - 1}" for g in groups)
            self.counts["bad_matrix_jobs"] += 1
            self.note("mismatch", key, f"matrix M={m}: {len(wrong)} of {3 * m} components, row groups {rows}, max error "
                      f"{worst:g}, first [{first // 3},{first % 3}] want {want[first]:g} got {got[first]:g}")
        self.forget(base(parts, 0x40), len(out))
        self.matrices[base(parts, 0x40)] = m, out

    def scatter(self, key, parts):
        cb = constants(parts, 6)
        if cb[3:6] != (3, 3, 0):
            raise Unsupported(f"scatter {cb[3:6]}")
        need(parts, 0, 0)
        if base(parts, 0) not in self.matrices:
            # The row count is only known from the matrix, so the rows written are not known either.
            raise Absent("the matrix that wrote the scatter's input was not captured")
        m, matrix = self.matrices[base(parts, 0)]
        source, index = need(parts, 0, 6 * m), words(need(parts, 0x20, 12 * m))
        rows = index[::3]
        if not rows == index[1::3] == index[2::3]:
            raise Unsupported("scatter with an index per component")
        if len(set(rows)) != m:
            raise Unsupported("scatter writes a row twice")
        need(parts, 0x40, 0)
        target, out = base(parts, 0x40), parts["gpu.40"][1]
        self.counts["scatter_jobs"] += 1
        if source != matrix:
            self.counts["scatter_input_mismatches"] += 1
            self.note("mismatch", key, "scatter input is not the matrix that was written")
        table = self.tables.pop(target, {})
        for row in rows:
            self.forget(target + 6 * row, 6)
        bad = short = 0
        for j, row in enumerate(rows):
            value, got = source[6 * j:6 * j + 6], out[6 * row:6 * row + 6]
            if len(got) < 6:
                short += 1
                table.pop(row, None)
                continue
            table[row] = got
            self.counts["scatter_rows"] += 1
            bad += got != value
        self.tables[target] = table
        if bad:
            self.counts["scatter_row_mismatches"] += bad
            self.note("mismatch", key, f"scatter: {bad} of {m} rows differ")
        if short:
            self.note("absent", key, f"scatter: {short} of {m} rows lie past the captured output")

    def gather(self, key, parts):
        rows, columns, count = constants(parts, 6)[3:6]
        need(parts, 0x40, 0)
        table = self.tables.get(base(parts, 0)) if "gpu.0" in parts else None
        try:
            if not table:
                self.counts["gathers_not_followed"] += 1
            elif columns != 3:
                self.note("unsupported", key, f"gather {rows}x{columns} of a followed table")
            elif any(row not in table for row in range(min(rows, len(table) + 1))):
                self.counts["gathers_incomplete"] += 1
                self.note("absent", key, f"gather: followed scatters cover {sum(r < rows for r in table)} of {rows} rows")
            else:
                self.full_gather(key, parts, table, rows, count)
        except Absent as e:
            self.note("absent", key, str(e))
        self.forget(base(parts, 0x40), min(2 * columns * count, 1 << 40))

    def full_gather(self, key, parts, table, rows, count):
        source, index = need(parts, 0, 6 * rows), words(need(parts, 0x20, 4 * count))
        out = need(parts, 0x40, 6 * count)
        if any(i >= rows for i in index):
            self.note("unsupported", key, "gather index past its source")
            return
        self.counts.update({"full_gathers": 1, "gather_rows": count})
        changed = sum(source[6 * i:6 * i + 6] != table[i] for i in range(rows))
        if changed:
            self.counts["gather_input_row_mismatches"] += changed
            self.note("mismatch", key, f"gather input: {changed} of {rows} rows are not what was scattered")
        bad = sum(out[6 * j:6 * j + 6] != source[6 * i:6 * i + 6] for j, i in enumerate(index))
        if bad:
            self.counts["gather_row_mismatches"] += bad
            self.note("mismatch", key, f"gather output: {bad} of {count} rows differ")

    def extract(self, key, parts):
        cb = constants(parts, 16)
        n, skew = cb[1], 2 * (cb[15] & 1)
        if not n:
            raise Unsupported("extract of no vertices")
        self.counts.update({"extract_jobs": 1, "vertices": n})
        clamped = self.packed(key, parts, n)
        try:
            graph_of = [g >> 16 for g in words(need(parts, 0x60, 4 * n))]
        except Absent as e:
            self.note("absent", key, f"extract map: {e}")
            return
        unmapped = {i for i, g in enumerate(graph_of) if g == 0xffff}
        sets = {"unmapped": unmapped}
        if "gpu.40" in parts:
            values = halves(parts["gpu.40"][1][skew:])
            sets.update({"t75_nonfinite": set(), "t75_large": set(), "t75_absent": set()})
            for i, g in enumerate(graph_of):
                triple = values[3 * g:3 * g + 3]
                if i in unmapped:
                    continue
                if len(triple) < 3:
                    sets["t75_absent"].add(i)
                elif unusable(triple):
                    sets["t75_nonfinite"].add(i)
                elif max(map(abs, triple)) > LARGE:
                    sets["t75_large"].add(i)
            self.counts["t75_vertices"] += n - len(unmapped) - len(sets["t75_absent"])
            if sets["t75_absent"]:
                self.note("absent", key, f"extract: t75 of {len(sets['t75_absent'])} vertices was not captured")
        else:
            self.note("absent", key, "extract: gpu.40 (t75) not captured")
        for name, members in sets.items():
            self.counts[name] += len(members)
            if clamped is not None:
                self.counts[f"clamped_{name}"] += len(clamped & members)

    def packed(self, key, parts, n):
        """Vertices with a coordinate at an end of its 24/24/16-bit range; None without a usable record."""
        try:
            record = need(parts, 0xc0, 28 + 8 * n)
        except Absent as e:
            self.note("absent", key, f"extract output: {e}")
            return None
        header = struct.unpack_from("<3fI3f", record)
        if not all(map(math.isfinite, header[:3])) or header[3] > 2 or not all(0 < s < .01 for s in header[4:]):
            self.note("unsupported", key, "extract output: not a packed position header")
            return None
        ends = (0, 0xffffff)
        clamped = {i for i, (x, y) in enumerate(struct.iter_unpack("<II", record[28:]))
                   if x >> 8 in ends or (y & 0xffff) << 8 | x & 0xff in ends or y >> 16 in (0, 0xffff)}
        self.counts.update({"packed_vertices": n, "clamped": len(clamped)})
        return clamped


# --- runs

def graph_dirs(root):
    if root.name == "graph":
        return [root] if root.is_dir() else []
    if root.name.startswith("at-"):
        return [root / "graph"] if (root / "graph").is_dir() else []
    found = [p for p in root.glob("at-*/graph") if p.is_dir()]
    return sorted(found, key=lambda p: (int(p.parent.name[3:]) if p.parent.name[3:].isdigit() else sys.maxsize, str(p)))


def frames(root):
    """The checked frames of a run, and how many .in files had a name this tool does not know."""
    result, ignored = [], 0
    for folder in graph_dirs(root):
        jobs = []
        for path in folder.glob("*.in"):
            m = NAME.fullmatch(path.name)
            if m:
                jobs.append((int(m[1]), int(m[2]), m[3], path))
            else:
                ignored += 1
        current = None
        for number, _, program, path in sorted(jobs):
            if current != number:
                current = number
                result.append(Frame(f"{folder.parent.name}/f{number}"))
            result[-1].add(path, path.stem, program)
    return result, ignored


def summary(root):
    checked, ignored = frames(root)
    total = Counter()
    for f in checked:
        total.update(f.counts)
    return {"run": str(root), "ignored_files": ignored, "totals": dict(sorted(total.items())),
            "max_error": max((f.max_error for f in checked), default=0.0),
            "frames": [{"frame": f.name, "counts": dict(sorted(f.counts.items())), "max_error": f.max_error,
                        "findings": [dict(zip(("kind", "key", "text"), x)) for x in f.findings]} for f in checked]}


def line(name, c, max_error):
    g = lambda key: c.get(key, 0)
    return (f"{name}: matrix {g('matrix_jobs')} jobs, {g('component_errors')}/{g('components')} components wrong, "
            f"{g('bad_row_groups')}/{g('row_groups')} row groups ({g('bad_row_groups_upper')} upper half-wave), max error "
            f"{max_error:g} | scatter {g('scatter_jobs')} jobs, {g('scatter_input_mismatches')} inputs and "
            f"{g('scatter_row_mismatches')}/{g('scatter_rows')} rows wrong | gather {g('full_gathers')} full, "
            f"{g('gather_input_row_mismatches')} input and {g('gather_row_mismatches')}/{g('gather_rows')} output rows "
            f"wrong, {g('gathers_incomplete')} incomplete, {g('gathers_not_followed')} not followed\n"
            f"    extract {g('extract_jobs')} jobs, {g('vertices')} vertices: clamped {g('clamped')}/{g('packed_vertices')}, "
            f"unmapped {g('unmapped')} ({g('clamped_unmapped')} clamped), t75 of {g('t75_vertices')}: nonfinite "
            f"{g('t75_nonfinite')} ({g('clamped_t75_nonfinite')} clamped), large {g('t75_large')} "
            f"({g('clamped_t75_large')} clamped), absent {g('t75_absent')}\n"
            f"    findings: mismatch {g('mismatch')} (table/constant readback {g('readback_mismatches')} of "
            f"{g('readback_parts')} parts), absent {g('absent')}, unsupported {g('unsupported')}")


def show(run, limit):
    print(f"== {run['run']}" + (f" ({run['ignored_files']} files with unknown names)" if run["ignored_files"] else ""))
    if not run["frames"]:
        print("no captures: no at-*/graph/f<frame>-<order>-<hash>.in")
    for f in run["frames"]:
        print(line(f["frame"], f["counts"], f["max_error"]))
        for kind in ("mismatch", "absent", "unsupported"):
            found = [x for x in f["findings"] if x["kind"] == kind]
            for x in found[:limit]:
                print(f"    {x['key']} {kind}: {x['text']}")
            if len(found) > limit:
                print(f"    ... {len(found) - limit} more {kind}")
    print(line("TOTAL", run["totals"], run["max_error"]))


def compare(first, second):
    a, b = first["totals"], second["totals"]
    print(f"== {first['run']} -> {second['run']} (the two runs capture different moments: compare rates)")
    for key in sorted(a.keys() | b.keys()):
        print(f"{key:32} {a.get(key, 0):10} {b.get(key, 0):10}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", action="store_true", help="print everything as JSON")
    ap.add_argument("--limit", type=int, default=10, help="findings shown per frame and kind (default 10)")
    args = ap.parse_args(argv)
    missing = [r for r in args.runs if not r.is_dir()]
    for r in missing:
        print(f"{r}: not a directory", file=sys.stderr)
    runs = [summary(r) for r in args.runs if r not in missing]
    if args.json:
        print(json.dumps(runs, indent=1).replace('"max_error": Infinity', '"max_error": "inf"'))
    else:
        for r in runs:
            show(r, max(args.limit, 0))
        if len(runs) == 2:
            compare(*runs)
    if any(r["totals"].get("mismatch") for r in runs):
        return 1
    return 2 if missing or not all(r["totals"].get("matrix_jobs") for r in runs) else 0


if __name__ == "__main__":
    sys.exit(main())
