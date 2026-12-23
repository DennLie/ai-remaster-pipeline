"""Two films that end with a dust repair, both called repaired.mkv, must not share their work."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import naming, server
from ai_remaster_gui.manifests import manifest_source_video, read_manifest_details

ONE, OTHER = (f"intermediate/dust_scratches/{letter * 24}/repaired.mkv" for letter in "ab")
ROWS = """# source_video={film}
enabled,start_frame,end_frame,selected_frame,source_reference,color_reference,prompt
true,0,24,12,intermediate/outpainted_references/repaired/cut_0000.png,intermediate/outpainted_references_color/repaired/cut_0000.png,a red coat
"""


class FilmNameTests(unittest.TestCase):
    def test_every_result_has_a_name_of_its_own(self) -> None:
        for name, output in {
            "shots": server.manifest_for_outpainted, "outpaint": lambda film: server.outpaint_output_for(film, "16:9", "720"),
            "recomposition": lambda film: server.recomposition_output_for(film, "h264"), "upscale": lambda film: server.upscale_output_for(film, {}),
        }.items():
            with self.subTest(name):
                self.assertNotEqual(output(ONE), output(OTHER))

    def test_the_film_of_a_shared_shot_list_keeps_it(self) -> None:
        with tempfile.TemporaryDirectory() as folder_text:
            folder = Path(folder_text)
            resolve = lambda path: folder / path
            with (
                mock.patch.object(server, "ROOT", folder), mock.patch.object(naming, "ROOT", folder), mock.patch.object(server, "resolve", resolve),
                mock.patch.object(server, "rel", lambda path: Path(path).relative_to(folder).as_posix()), mock.patch.object(naming, "resolve", resolve),
                mock.patch.object(naming, "rel", lambda path: Path(path).relative_to(folder).as_posix()),
            ):
                for suffix in ("", "_pipeline_0123456789abcdef"):
                    with self.subTest(suffix):
                        shared = folder / f"manifests/references/repaired_shots_66a5cbf2{suffix}.csv"
                        shared.parent.mkdir(parents=True, exist_ok=True)
                        shared.write_text(ROWS.format(film=ONE), encoding="utf-8")
                        still = folder / "intermediate/outpainted_references_color/repaired/cut_0000.png"
                        still.parent.mkdir(parents=True, exist_ok=True)
                        still.write_bytes(b"coloured")
                        own, other = (str(Path(naming.manifest_for_outpainted(film)).with_suffix("")) + f"{suffix}.csv" for film in (ONE, OTHER))
                        server.APP.adopt_shared_name_shot_list(OTHER, other)
                        self.assertFalse((folder / other).exists(), "it was made for another film")
                        server.APP.adopt_shared_name_shot_list(ONE, own)
                        _film, _fields, [row] = read_manifest_details(folder / own)
                        self.assertEqual((manifest_source_video(folder / own), row["prompt"]), (ONE, "a red coat"))
                        self.assertEqual((folder / row["color_reference"]).read_bytes(), b"coloured")
                        self.assertTrue(shared.is_file(), "the old list stays")


if __name__ == "__main__":
    unittest.main()
