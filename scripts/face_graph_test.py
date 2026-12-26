"""Run with python3 -I scripts/face_graph_test.py. Synthetic captures only."""
import contextlib
import io
import json
import math
import random
import runpy
import struct
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

face = runpy.run_path(str(Path(__file__).with_name("face_graph.py")))
A, B, C, TABLE = 0x10000, 0x20000, 0x30000, 0x40000
INF = float("inf")


def u32(*v):
    return struct.pack(f"<{len(v)}I", *v)


def f16(*v):
    return struct.pack(f"<{len(v)}e", *v)


def part(name, address, gpu, cpu=None):
    cpu = bytes(len(gpu)) if cpu is None else cpu
    return struct.pack("<16sQQ", name.encode(), address, len(gpu)) + gpu + cpu


def capture(cb, views, table_format=0x43000002, cb_cpu=None, t0_cpu=None):
    t0 = u32(*[table_format if i % 8 == 6 else 1 for i in range(32)])
    out = b"".join(part(f"gpu.{slot:x}", at, data) for slot, (at, data) in views.items())
    return out + part("t0", 0x500, t0, t0_cpu or t0) + part("cb", 0x600, u32(*cb), cb_cpu or u32(*cb))


def product(a, b, m):
    columns = [b[i::3] for i in range(3)]
    return [face["dot"](a[32 * r:32 * r + 32], c) for r in range(m) for c in columns]


class Arithmetic(unittest.TestCase):
    def test_half_rounds_to_even_and_overflows(self):
        self.assertEqual(face["half"](1 + 2 ** -11), 1.0)
        self.assertEqual(face["half"](1 + 3 * 2 ** -11), 1 + 2 ** -9)
        self.assertEqual(face["half"](65519.0), 65504.0)
        self.assertEqual(face["half"](-65520.0), -INF)
        self.assertEqual(face["half"](2 ** -24), 2 ** -24)
        self.assertTrue(math.isnan(face["half"](math.nan)))

    def test_fma_is_one_exact_rounding(self):
        def nearest(x):
            """Round a Fraction to binary16 without going through a double sum."""
            if not x:
                return 0.0
            size = abs(x)
            e = max(size.numerator.bit_length() - size.denominator.bit_length(), -14)
            while Fraction(2) ** e > size and e > -14:
                e -= 1
            while Fraction(2) ** (e + 1) <= size:
                e += 1
            step = Fraction(2) ** (e - 10)
            r = round(size / step) * step
            return math.copysign(INF if r >= 65536 else float(r), x)

        rng = random.Random(5)
        finite = lambda: struct.unpack("<e", struct.pack("<H", rng.randrange(0x7c00) | rng.randrange(2) << 15))[0]
        for _ in range(20000):
            a, b, c = finite(), finite(), finite()
            self.assertEqual(face["fma"](a, b, c), nearest(Fraction(a) * Fraction(b) + Fraction(c)), (a, b, c))

    def test_grouping_is_the_consoles(self):
        # Elements 1 and 3 are rounded as products, 0 and 2 are fused with them.
        x = 1 + 2 ** -10
        self.assertEqual(face["dot"]([x, x, 0, 0], [x, -x, 0, 0]), 2 ** -20)
        self.assertEqual(face["dot"]([x, x, 0, 0], [-x, x, 0, 0]), -2 ** -20)
        # The pair is added before it joins the sum: 2048 + (1 + 1), not (2048 + 1) + 1.
        self.assertEqual(face["dot"]([2048, 0, 0, 0, 1, 0, 1, 0], [1] * 8), 2050)


class Captures(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def put(self, order, program, blob, frame=7, second=90):
        path = self.root / f"at-{second}/graph/f{frame}-{order}-{program}.in"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        return path

    def matrix(self, order=1, m=40, spoil=(), short=0, shape=(32, 3, 0), **more):
        rng = random.Random(m)
        a = [face["half"](rng.uniform(-1, 1)) for _ in range(32 * m)]
        b = [face["half"](rng.uniform(-1, 1)) for _ in range(96)]
        c = product(a, b, m)
        for i in spoil:
            c[i] += 1
        c = f16(*c)
        views = {0x40: (C, c[:len(c) - short]), 0: (A, f16(*a)), 0x20: (B, f16(*b))}
        blob = capture((0, 0, 0, 0, m, *shape), views, **more)
        self.put(order, "a5008a46", blob)
        return c

    def scatter(self, order, source, rows, spoil=False, room=None, index=None, at=C, **where):
        out = bytearray(6 * (max(rows) + 1 if room is None else room))
        for j, row in enumerate(rows):
            if 6 * row + 6 <= len(out):
                out[6 * row:6 * row + 6] = source[6 * j:6 * j + 6]
        if spoil:
            out[6 * rows[0]] ^= 1
        index = index or [r for r in rows for _ in range(3)]
        views = {0x40: (TABLE, bytes(out)), 0: (at, source), 0x20: (B, u32(*index))}
        self.put(order, "b43d76cd", capture((0, 0, 0, 3, 3, 0), views), **where)
        return bytes(out)

    def gather(self, order, table, index, spoil=False, rows=None):
        out = bytearray(b"".join(table[6 * i:6 * i + 6] for i in index))
        if spoil:
            out[-1] ^= 1
        views = {0x40: (0x90000, bytes(out)), 0: (TABLE, table), 0x20: (B, u32(*index))}
        self.put(order, "44f78490", capture((0, 0, 0, rows or len(table) // 6, 3, len(index), 0, 0), views))

    def check(self):
        run = face["summary"](self.root)
        return run["totals"], [x for f in run["frames"] for x in f["findings"]]

    def run_main(self, *args):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = face["main"]([*map(str, args)])
        return code, out.getvalue(), err.getvalue()

    def test_a_clean_chain_is_followed_to_the_gather(self):
        c = self.matrix(9)
        # Order 10 comes after 9: numbers, not text.
        table = self.scatter(10, c, list(range(39, -1, -1)))
        self.gather(11, table, [3, 3, 0, 39])
        total, found = self.check()
        self.assertEqual(found, [])
        want = {"matrix_jobs": 1, "components": 120, "component_errors": 0, "row_groups": 3, "scatter_rows": 40,
                "full_gathers": 1, "gather_rows": 4, "readback_parts": 6}
        self.assertEqual({k: total[k] for k in want}, want)
        self.assertEqual(self.run_main(self.root)[0], 0)

    def test_errors_are_grouped_by_sixteen_rows(self):
        self.matrix(spoil=[3 * 16, 3 * 16 + 1, 3 * 31 + 2, 3 * 39])
        total, found = self.check()
        self.assertEqual((total["component_errors"], total["bad_row_groups"], total["bad_row_groups_upper"]), (4, 2, 1))
        self.assertEqual([(x["kind"], x["key"]) for x in found], [("mismatch", "f7-1-a5008a46")])
        self.assertIn("16-31,32-39", found[0]["text"])
        self.assertEqual(self.run_main(self.root)[0], 1)

    def test_a_nonfinite_error_keeps_the_json_valid(self):
        self.matrix(m=1)
        path = next(self.root.glob("at-*/graph/*"))
        blob = bytearray(path.read_bytes())
        blob[32:34] = f16(INF)
        path.write_bytes(blob)
        code, out, _ = self.run_main(self.root, "--json")
        run, = json.loads(out, parse_constant=self.fail)
        self.assertEqual((code, run["max_error"], run["totals"]["matrix_gpu_nonfinite"]), (1, "inf", 1))

    def test_unsupported_matrices_are_not_passes(self):
        for order, shape in enumerate([(64, 3, 0), (32, 4, 0), (32, 3, 1)]):
            self.matrix(order, shape=shape)
        self.matrix(8, table_format=0x42000002)
        total, found = self.check()
        self.assertEqual([x["kind"] for x in found], ["unsupported"] * 4)
        self.assertNotIn("components", total)
        self.assertEqual(self.run_main(self.root)[0], 2)

    def test_short_and_absent_views_are_absent(self):
        self.matrix(1, short=2)
        self.put(2, "a5008a46", capture((0, 0, 0, 0, 1, 32, 3, 0), {0x40: (C, bytes(6)), 0x20: (B, bytes(192))}))
        self.put(3, "a5008a46", part("t0", 1, bytes(128), bytes(128)))
        self.put(4, "a5008a46", capture((0, 0), {}))
        self.assertEqual([x["kind"] for x in self.check()[1]], ["absent"] * 4)

    def test_damaged_files_are_reported_and_the_rest_is_read(self):
        good = capture((0,) * 8, {})
        self.put(1, "37c17107", good[:-1])
        self.put(2, "37c17107", good + b"x")
        self.put(3, "37c17107", b"")
        self.put(4, "37c17107", good + part("cb", 1, bytes(4)))
        self.put(5, "37c17107", struct.pack("<16sQQ", b"cb", 1, 2 ** 64 - 1))
        self.put(6, "37c17107", part("cb", 1, bytes(4)).replace(b"cb", b"\xff\xfe", 1))
        (self.root / "at-90/graph/notes.in").write_bytes(b"x")
        self.matrix(7)
        total, found = self.check()
        self.assertEqual([x["kind"] for x in found], ["absent"] * 6)
        self.assertEqual((total["matrix_jobs"], face["summary"](self.root)["ignored_files"]), (1, 1))

    def test_readback_compares_tables_and_constants_but_not_padding(self):
        cb = (0, 0, 0, 0, 40, 32, 3, 0)
        self.matrix(1, cb_cpu=u32(1, *cb[1:]))
        self.put(2, "0b9a2877", capture(cb, {0: (A, b"\1" * 8)}, t0_cpu=bytes(128)))
        total, found = self.check()
        self.assertEqual((total["readback_parts"], total["readback_mismatches"], total["component_errors"]), (4, 2, 0))
        self.assertIn("cb: CPU and GPU differ in 1 words, first at +0x0", found[0]["text"])
        self.assertIn("t0:", found[1]["text"])

    def test_scatter_and_gather_faults_are_told_apart(self):
        c = self.matrix(1)
        self.scatter(2, bytes([c[0] ^ 1]) + c[1:], list(range(40)))
        table = self.scatter(3, c, list(range(40)), spoil=True)
        self.gather(4, bytes(6) + table[6:], [0, 1], spoil=True)
        total, found = self.check()
        self.assertEqual({x["kind"] for x in found}, {"mismatch"})
        self.assertEqual([total[k] for k in ("scatter_input_mismatches", "scatter_row_mismatches",
                                             "gather_input_row_mismatches", "gather_row_mismatches")], [1, 1, 1, 1])

    def test_partial_chains_are_absent(self):
        c = self.matrix(1)
        table = self.scatter(2, c, list(range(1, 41)))
        self.gather(3, table, [5])
        self.scatter(4, c, list(range(40)), room=10)
        total, found = self.check()
        self.assertEqual([x["kind"] for x in found], ["absent", "absent"])
        self.assertIn("cover 40 of 41 rows", found[0]["text"])
        self.assertIn("30 of 40 rows lie past", found[1]["text"])
        self.assertEqual((total["gathers_incomplete"], total["scatter_rows"]), (1, 50))

    def test_nothing_is_followed_across_frames_or_a_damaged_matrix(self):
        c = self.matrix(1)
        self.scatter(2, c, list(range(40)), frame=8)
        self.matrix(3, short=2)
        self.scatter(4, c, list(range(40)))
        total, found = self.check()
        self.assertEqual([(x["kind"], x["key"]) for x in found], [
            ("absent", "f7-3-a5008a46"), ("absent", "f7-4-b43d76cd"), ("absent", "f8-2-b43d76cd")])
        self.assertNotIn("scatter_jobs", total)

    def test_scatter_shapes_outside_the_model(self):
        c = self.matrix(1, m=2)
        self.scatter(2, c, [0, 1], index=[0, 1, 2, 3, 4, 5])
        self.matrix(3, m=2)
        self.scatter(4, c, [1, 1])
        self.assertEqual([x["kind"] for x in self.check()[1]], ["unsupported"] * 2)

    def extract(self, order=1, t75=True, skew=0, values=None, header=(0, 0, 0, 1, .001, .001, .001), record=True):
        values = values or [0, 0, 0, INF, 0, 0, .5, 0, 0]
        mid = 0x800000
        points = [(mid, mid, 0x8000), (0, mid, 5), (mid, 0xffffff, 5), (mid, mid, 0xffff), (mid, mid, 9)]
        packed = b"".join(u32(x << 8 | y & 255, z << 16 | y >> 8) for x, y, z in points)
        views = {0x60: (A, u32(*[g << 16 for g in (0, 1, 2, 0xffff, 3)]))}
        if record:
            views[0xc0] = B, struct.pack("<3fI3f", *header) + packed
        if t75:
            views[0x40] = C, bytes(2 * skew) + f16(*values)
        cb = [0] * 16
        cb[1], cb[15] = 5, 2 + skew
        self.put(order, "93965358", capture(cb, views))

    def test_extract_classes_and_the_odd_half_offset(self):
        for order, skew in enumerate((0, 1)):
            self.extract(order, skew=skew)
        total, found = self.check()
        want = {"vertices": 5, "packed_vertices": 5, "clamped": 3, "unmapped": 1, "clamped_unmapped": 1,
                "t75_vertices": 3, "t75_nonfinite": 1, "clamped_t75_nonfinite": 1, "t75_large": 1,
                "clamped_t75_large": 1, "t75_absent": 1, "clamped_t75_absent": 0}
        self.assertEqual({k: total[k] for k in want}, {k: 2 * v for k, v in want.items()})
        self.assertEqual([x["kind"] for x in found], ["absent"] * 2)

    def test_extract_without_a_view_keeps_the_other_counts(self):
        self.extract(1, t75=False)
        self.extract(2, record=False)
        self.extract(3, header=(0, 0, 0, 1, 1, 1, 1))
        total, found = self.check()
        self.assertEqual([x["kind"] for x in found if x["key"] == "f7-1-93965358"], ["absent"])
        self.assertEqual([x["kind"] for x in found if x["key"] == "f7-3-93965358"], ["absent", "unsupported"][::-1])
        self.assertEqual((total["unmapped"], total["clamped"], total["packed_vertices"]), (3, 3, 5))

    def test_empty_missing_and_paired_runs(self):
        self.assertEqual(self.run_main(self.root / "none")[0], 2)
        code, out, _ = self.run_main(self.root)
        self.assertEqual(code, 2)
        self.assertIn("no captures", out)
        self.matrix()
        for root in (self.root / "at-90", self.root / "at-90/graph"):
            self.assertEqual(self.run_main(root)[0], 0)
        code, out, _ = self.run_main(self.root, self.root / "at-90")
        self.assertEqual(code, 0)
        self.assertRegex(out, r"components +120 +120\n")


if __name__ == "__main__":
    unittest.main()
