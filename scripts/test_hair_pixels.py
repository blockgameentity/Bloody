"""Run with python3 -I scripts/test_hair_pixels.py."""
import contextlib
import io
import runpy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

hair = runpy.run_path(str(Path(__file__).with_name("hair_pixels.py")))


class HairPixels(unittest.TestCase):
    def test_flags_are_not_part_of_the_material(self):
        rgba = bytes([0, 0, 0, 6, 0, 0, 0, 230, 0, 0, 0, 61])
        self.assertEqual(hair["material_ids"](rgba), bytes([6, 6, 29]))

    def test_other_texture_cannot_outvote_the_material_buffer(self):
        with tempfile.TemporaryDirectory() as root:
            images = Path(root) / "images"
            images.mkdir()
            entries = []
            for slot in (73, 94):
                base = images / f"000-VS_TiledLighting-r0s{slot}-srv"
                entries.append(f"ce74af936e809178(PS) frame=7 r0s{slot}-srv 1280x4 -> {base}\n"
                               "  IMAGE vkfmt=37 1280x4\n")
                row = bytes([0, 0, 0, 6]) * 1280
                if slot == 73:
                    row = bytes(32) + bytes([0, 0, 0, 38]) * 8 + bytes((1280 - 16) * 4)
                base.with_suffix(".raw").write_bytes(row * 4)
            (images / "index.txt").write_text("".join(entries))
            output = io.StringIO()
            with patch("sys.argv", ["hair_pixels.py", root]), contextlib.redirect_stdout(output):
                self.assertEqual(hair["main"](), 0)
            self.assertIn("32 px of id 6", output.getvalue())
            self.assertIn("ARCHDIFF_TL_PIXEL=8,0 ", output.getvalue())


if __name__ == "__main__":
    unittest.main()
