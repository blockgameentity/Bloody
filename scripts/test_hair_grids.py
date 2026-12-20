"""Run with python3 -I scripts/test_hair_grids.py."""
import io
import runpy
import tempfile
import unittest
from pathlib import Path

hair = runpy.run_path(str(Path(__file__).with_name("hair_grids.py")))


class Coverage(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def put(self, second, frame, draw=False, image="0x1", count=0):
        name = "VS_HairStrandGeometry-rt0" if draw else "CS_HairTileClassify-r1s0-srv"
        path = self.root / f"at-{second}/images/000-{name}.cells.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"4b064902 frame {frame} {name}\nvk_image={image} vkfmt=101\n"
                        f"format 2560x1440, cell\nnon-zero texels {count} of 3686400 (0%)\n")

    def get(self, frame):
        return hair["coverage"](hair["samples"](self.root)[frame])

    def test_tile_halves_and_rows(self):
        image = bytearray(8 * 16 * 8)
        for x, y in [(0, 0), (3, 7), (4, 7), (3, 8)]:
            image[(y * 8 + x) * 8 + 7] = 1
        self.assertEqual(hair["occupied_tiles"](io.BytesIO(image), 8, 16), 3)
        for bad in [image[:-1], image + b"x"]:
            with self.assertRaises(ValueError):
                hair["occupied_tiles"](io.BytesIO(bad), 8, 16)

    def test_submit_frame_matches_argument_snapshots(self):
        self.put(61, 100, draw=True, count=23)
        self.put(61, 101, count=41)
        for path in self.root.glob("at-*/images/*.cells.txt"):
            path.write_text(path.read_text().replace("vkfmt=101", "vkfmt=101 submit_frame=102"))
        self.assertEqual(self.get(100), (None, None))
        self.assertEqual(self.get(101), (None, None))
        self.assertEqual(self.get(102), (23, 41))

    def test_rounds_do_not_define_frame_identity(self):
        self.put(61, 100, draw=True, count=23)
        self.put(66, 100)
        self.assertEqual(self.get(100), (23, 0))
        self.assertEqual(self.get(101), (None, None))

    def test_distinct_images_or_repeated_frames_are_not_paired(self):
        self.put(61, 100, draw=True, image="0x2")
        self.put(61, 100, count=14)
        self.assertEqual(self.get(100), (None, 14))
        self.put(66, 100, count=14)
        self.assertEqual(self.get(100), (None, None))


if __name__ == "__main__":
    unittest.main()
