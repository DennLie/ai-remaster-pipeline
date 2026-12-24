"""What is missing for a run is said in one list before it begins."""
from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ai_remaster_gui import disk_space, film_output, lifecycle, server, start_check
from ai_remaster_gui.models import STAGES
from ai_remaster_gui.runtime_settings import base_settings

dm = start_check.dm


class StartCheckCase(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.comfy = Path(folder.name) / "comfyui"
        self.settings = base_settings()
        self.settings["global"].update(source="film.mkv", colorize="true")
        self.done: dict[str, int] = {}
        self.searched = {"searched": True, "open": 0, "masks": 0}
        self.app = mock.Mock(settings=self.settings)
        self.app.waits_for_consent.return_value = False
        self.app.colorize_enabled.return_value = True
        self.app.phase_progress.side_effect = lambda: {"stages": [
            {"key": key, "percent": self.done.get(key, 0)} for key in ("denoise", "outpaint", "shots", "references", "colour", "recomp", "upscale")
        ]}
        self.put(
            comfy_missing=(lifecycle, "comfy_missing", mock.Mock(return_value=())),
            comfy_dir=(start_check, "comfy_dir_for", lambda: str(self.comfy)),
            cached=(start_check, "_in_cache", mock.Mock(return_value=True)),
            free=(disk_space, "free", mock.Mock(return_value=500.0)),
            graphics=(start_check, "system_status", mock.Mock(return_value={"cuda": {"available": True}})),
            old=(start_check, "flashvsr_hardware_warning", mock.Mock(return_value="")),
            film=(film_output, "problem", mock.Mock(return_value="")),
            waiting=(start_check.autofill_api, "waiting", lambda _settings: self.searched),
            recogniser=(start_check.DEFAULT_IMAGE_SEGMENTER_REGISTRY, "availability_info", mock.Mock(return_value={"available": True})),
        )

    def put(self, **places: tuple) -> None:
        for name, (target, attribute, value) in places.items():
            patcher = mock.patch.object(target, attribute, value)
            patcher.start()
            self.addCleanup(patcher.stop)
            setattr(self, name, value)

    def have(self, *names: str) -> None:
        """Models that are there already."""
        for name in names:
            path = self.comfy / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"x")

    def look(self, **run: str) -> dict:
        return start_check.missing(self.app, run)

    def said(self, **run: str) -> dict[str, list[str]]:
        return {item["what"]: item["keys"] for item in self.look(**run)["missing"]}


class StartCheckTests(StartCheckCase):
    def test_nothing_is_said_when_nothing_is_missing(self) -> None:
        self.assertEqual(self.look(stage="denoise"), {"missing": [], "begins": True})
        self.assertEqual(self.look(stage="no such step"), {"missing": [], "begins": True})
        self.comfy_missing.assert_not_called()

    def test_only_steps_that_would_run_are_looked_at(self) -> None:
        self.comfy_missing.return_value = ("ComfyUI is not installed", "Install it.")
        self.assertEqual(self.said(goal="finish")["ComfyUI is not installed"], ["outpaint", "upscale"])
        self.done.update(outpaint=100)
        found = self.look(goal="finish")
        self.assertEqual(found["missing"][0]["steps"], [{"step": "Upscaling", "size": 0}])
        self.assertTrue(found["begins"], "the steps before it can run")
        self.assertNotIn("ComfyUI is not installed", self.said(goal="prepare"), "the preparation ends with the coloured stills")
        self.assertFalse(self.look(stage="upscale")["begins"])

    def test_comfyui_is_needed_as_the_step_is_set_up(self) -> None:
        cases = [
            ("references", {"method": "ddcolor"}, False), ("references", {"method": "qwen"}, True), ("references", {"method": "openai"}, False),
            ("references", {"method": "qwen", "reference_runner": "ddcolor_only"}, False), ("references", {"method": "qwen", "compute": "runpod"}, False),
            ("colour", {}, False), ("colour", {"method": "osi_masked_lab"}, False), ("colour", {"method": "ltx"}, True), ("cleanup", {"dearchive": "false"}, False),
            ("cleanup", {"dearchive": "true"}, True), ("denoise", {"method": "motion"}, False), ("upscale", {}, True), ("audio", {}, True), ("outpaint", {}, True),
        ]
        for key, values, needed in cases:
            self.assertEqual(start_check.needs_comfy(key, values), needed, (key, values))

    def test_the_size_of_a_download_is_named_if_it_is_known(self) -> None:
        self.cached.return_value = False
        self.settings["outpaint"].update(outpaint_model="wanvace")
        self.settings["upscale"].update(method="ltx25")
        item = self.look(goal="finish")["missing"][0]
        self.assertEqual((item["what"], item["stops"]), ("AI models have to be downloaded", False))
        self.assertEqual(item["steps"], [{"step": "Outpainting", "size": 19}, {"step": "Reference Generation", "size": 0.9}, {"step": "Upscaling", "size": 0}])
        self.assertIn(dm.WAN_VACE_GGUF_MODEL, item["names"])
        self.have(*(model.destination for model in dm.WAN_VACE_OUTPAINT_MODELS))
        self.assertNotIn("outpaint", self.look(goal="finish")["missing"][0]["keys"])

    def test_the_models_are_those_that_the_step_fetches(self) -> None:
        """Both lists are written down, so that this one cannot fall behind."""
        fetch = {
            ("outpaint", "wanvace"): lambda: dm.ensure_wan_vace_outpaint_models(self.comfy), ("outpaint", "h3"): lambda: dm.ensure_h3_outpaint_models(self.comfy, True, True),
            ("outpaint", "ltx25"): lambda: dm.ensure_ltx25_outpaint_models(self.comfy), ("outpaint", "oumoumad"): lambda: dm.ensure_outpaint_models(self.comfy, outpaint_lora=dm.OUMOUMAD_OUTPAINT_LORA),
            ("outpaint", "official"): lambda: dm.ensure_outpaint_models(self.comfy), ("references", "qwen"): lambda: dm.ensure_qwen_image_edit_models(self.comfy),
            ("references", "qwen21"): lambda: dm.ensure_qwen_image_21_models(self.comfy), ("colour", "ltx"): lambda: dm.ensure_ltx_colorize_models(self.comfy),
            ("upscale", "ltx25"): lambda: dm.ensure_ltx25_upscale_models(self.comfy), ("upscale", "ltx25cq"): lambda: dm.ensure_ltx25_cq_enhancer_models(self.comfy, True),
            ("cleanup", ""): lambda: dm.ensure_cleanup_models(self.comfy), ("audio", ""): lambda: dm.ensure_audio_models(self.comfy),
        }
        for (key, method), ensure in fetch.items():
            values = {"method": method, "outpaint_model": method, "h3_pdd": "true", "cq_base": "dev", "cq_finish": "none"}
            with mock.patch.object(dm, "ensure_hf_models") as asked:
                ensure()
            found = [model for group, _size in start_check.hub_models(key, values) for model in group]
            self.assertCountEqual(found, asked.call_args.args[1], (key, method))

    def test_a_full_disk_and_one_too_small_for_the_models(self) -> None:
        self.settings["outpaint"].update(outpaint_model="wanvace")
        self.free.return_value = 12.0
        self.assertEqual(list(self.said(stage="outpaint")), ["There is not enough room for the AI models"])
        self.assertIn("need 19 GB, and 12 GB are free", self.look(stage="outpaint")["missing"][0]["do"])
        self.free.return_value = 2.0
        self.assertIn("There is not enough room on the disk", self.said(stage="denoise"))

    def test_cloud_work_needs_its_key_and_nothing_on_this_computer(self) -> None:
        self.comfy_missing.return_value = ("ComfyUI is not installed", "Install it.")
        self.settings["outpaint"].update(compute="runpod")
        self.settings["cloud"].update(runpod_api_key="")
        self.assertEqual(self.said(stage="outpaint"), {"The key for RunPod is missing": ["outpaint"]})
        self.settings["cloud"].update(runpod_api_key="key")
        self.assertEqual(self.said(stage="outpaint"), {})
        self.settings["references"].update(method="openai", openai_api_key="")
        self.assertEqual(self.said(stage="references"), {"The key for OpenAI is missing": ["references"]})
        self.assertEqual(self.look(stage="references")["missing"][0]["key"], "references.openai_api_key", "the settings offer the field for it")

    def test_what_makes_a_run_worse_does_not_stop_it(self) -> None:
        self.graphics.return_value = {"cuda": {"available": False}}
        self.have("models/FlashVSR-v1.1/model")
        found = self.look(stage="upscale")
        self.assertEqual([(item["what"], item["stops"]) for item in found["missing"]], [("No NVIDIA graphics card was found", False)])
        self.assertTrue(found["begins"])
        self.assertEqual(self.look(stage="colour")["missing"], [], "this one works without a card")
        self.graphics.return_value = {}
        self.assertEqual(self.look(stage="upscale")["missing"], [], "nothing is known about the card")

    def test_the_preparation_looks_for_objects_too(self) -> None:
        self.done.update(outpaint=100)
        self.searched = {"searched": False, "open": 0, "masks": 0}
        self.recogniser.return_value = {"available": False}
        self.cached.side_effect = lambda repo, _name: "Florence" not in repo
        self.assertEqual(self.said(goal="prepare"), {"ARP cannot look for objects by itself yet": [start_check.OBJECTS]})
        self.recogniser.return_value = {"available": True}
        item = self.look(goal="prepare")["missing"][0]
        self.assertEqual(item["steps"], [{"step": "Find objects for the Color Bible", "size": 1.6}])
        self.settings["colour"]["method"] = "ltx"
        self.assertEqual(self.said(goal="prepare"), {})

    def test_the_settings_ask_for_everything_that_is_still_open(self) -> None:
        self.comfy_missing.return_value = ("ComfyUI is not installed", "Install it.")
        self.searched = {"searched": False, "open": 0, "masks": 0}
        self.recogniser.return_value = {"available": False}
        objects = "ARP cannot look for objects by itself yet"
        self.assertEqual({what: keys for what, keys in self.said(goal="all").items() if "download" not in what},
                         {"ComfyUI is not installed": ["outpaint", "upscale"], objects: [start_check.OBJECTS]})
        self.assertEqual([item["install"] for item in self.look(goal="all")["missing"] if item["what"] == objects], ["transformers_seg"])
        self.assertNotIn(objects, self.said(goal="finish"), "a run that finishes the film does not look for objects")

    def test_licences_formats_and_masks(self) -> None:
        self.settings["outpaint"].update(outpaint_model="h3", h3_license_confirmed="false")
        self.assertIn("The chosen model needs a licence", self.said(stage="outpaint"))
        self.app.waits_for_consent.side_effect = lambda key: key == "outpaint"
        self.assertIn("The licence of a model has to be accepted first", self.said(stage="outpaint"))
        self.film.return_value = "The FFmpeg on this computer cannot write it."
        self.assertEqual(self.said(stage="recomp"), {"The finished film cannot be saved in the chosen format": ["recomp"]})
        self.searched = {"searched": True, "open": 0, "masks": 2}
        with mock.patch.object(start_check.autofill, "installed_tracker", return_value=None):
            self.assertIn("The colours of the Color Bible cannot be carried through the film yet", self.said(stage="colour"))

    def test_every_step_with_its_usual_settings_can_be_looked_at(self) -> None:
        for stage in STAGES:
            self.assertIsInstance(self.look(stage=stage.key)["missing"], list, stage.key)


class ComfyTests(unittest.TestCase):
    def look(self, *, running: list[str], queue: dict | None = None, installed: bool = True, url: str = "http://127.0.0.1:8188", **environment: str) -> str:
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(lifecycle, "discover_comfy_instances", return_value=running), \
                mock.patch.object(lifecycle, "comfy_queue", return_value=queue or {}), mock.patch.object(lifecycle, "STARTED_COMFY_PROCESS", None), \
                mock.patch.object(lifecycle, "current_config", return_value={"comfy_url": url, "comfy_dir": folder}), \
                mock.patch.object(lifecycle, "start_comfy_if_needed") as start, mock.patch.dict(os.environ, environment):
            if not environment:
                os.environ.pop("AI_REMASTER_NO_COMFY_AUTOSTART", None)
            if installed:
                (Path(folder) / "main.py").write_text("", encoding="utf-8")
            found = lifecycle.comfy_missing()
            start.assert_not_called()
        return found[0] if found else ""

    def test_it_says_why_comfyui_cannot_be_used(self) -> None:
        here = "http://127.0.0.1:8188"
        self.assertEqual(self.look(running=[here]), "")
        self.assertEqual(self.look(running=[]), "", "ARP starts it by itself")
        self.assertEqual(self.look(running=[], installed=False), "ComfyUI is not installed")
        self.assertEqual(self.look(running=[], AI_REMASTER_NO_COMFY_AUTOSTART="1"), "ComfyUI is not running")
        self.assertEqual(self.look(running=[here], queue={"queue_running": [1]}), "ComfyUI is busy with something else")
        self.assertEqual(self.look(running=[here, "http://127.0.0.1:8189"]), "ComfyUI is running more than once")
        self.assertEqual(self.look(running=[], installed=False, url="http://10.0.0.7:8188"), "ComfyUI does not answer")


class ConsentTests(unittest.TestCase):
    def test_a_licence_page_is_not_opened_by_looking(self) -> None:
        settings = base_settings()
        settings["outpaint"]["outpaint_model"] = "official"
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(server.APP, "settings", settings), \
                mock.patch.object(server, "comfy_dir_for", return_value=folder), mock.patch.object(server, "ROOT", Path(folder)), \
                mock.patch.object(server.webbrowser, "open") as opened:
            self.assertTrue(server.APP.waits_for_consent("outpaint"))
            self.assertTrue(server.APP.waits_for_consent("audio"))
            opened.assert_not_called()
            with mock.patch.dict(os.environ, {"AI_REMASTER_NO_BROWSER": "1"}):
                server.outpaint_browser_handoff()          # the step has begun once and named the page
            self.assertFalse(server.APP.waits_for_consent("outpaint"))
        settings["outpaint"]["outpaint_model"] = "oumoumad"
        with mock.patch.object(server.APP, "settings", settings):
            self.assertFalse(server.APP.waits_for_consent("outpaint"))
            self.assertFalse(server.APP.waits_for_consent("denoise"))


if __name__ == "__main__":
    unittest.main()
