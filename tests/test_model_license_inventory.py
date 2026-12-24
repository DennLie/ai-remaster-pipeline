"""CPU-only checks that runtime model choices stay represented in the audit.

This prevents a new GUI backend from silently bypassing review when its
selector is added. It does NOT automatically grant permission to use models.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from ai_remaster_gui.commercial_policy import load_policy_registry, stage_issue
from ai_remaster_gui.models import STAGES
from ai_remaster_gui.runtime_settings import base_settings


INVENTORY_PATH = Path(__file__).resolve().parents[1] / "docs" / "model-license-inventory.json"
MODEL_SELECTORS = {
    "outpaint": "outpaint_model",
    "references": "method",
    "colour": "method",
    "upscale": "method",
}
EXTRA_MODEL_SELECTORS = (
    ("colour", "segmenter"),
    ("colour", "image_segmenter"),
)
MODEL_FLAGS = {
    ("cleanup", "ai_descratch", "true"),
    ("cleanup", "dearchive", "true"),
    ("audio", "create_music", "true"),
    ("audio", "create_sfx", "true"),
}


class ModelLicenseInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inventory = json.loads(INVENTORY_PATH.read_text(encoding="utf-8"))

    def test_each_gui_model_choice_is_inventory_covered(self):
        expected = set(MODEL_FLAGS)
        stage_map = {stage.key: stage for stage in STAGES}
        selector_pairs = list(MODEL_SELECTORS.items()) + list(EXTRA_MODEL_SELECTORS)
        for stage_key, selector in selector_pairs:
            stage = stage_map[stage_key]
            field = next(item for item in stage.fields if item[0] == selector)
            self.assertTrue(field[2].startswith("select:"), (stage.key, selector))
            expected.update((stage.key, selector, option) for option in field[2].split(":", 1)[1].split("|"))
        actual = {(row["stage"], row["field"], row["value"]) for row in self.inventory["entries"]}
        self.assertEqual(actual, expected, "A selectable AI model was added/removed without updating the licence audit.")

    def test_entries_have_unique_ids_and_primary_evidence(self):
        entries = self.inventory["entries"]
        ids = [row["id"] for row in entries]
        self.assertEqual(len(ids), len(set(ids)))
        for row in entries:
            self.assertEqual(row["id"], ".".join((row["stage"], row["field"], row["value"])))
            self.assertIn(row["status"], {"restricted", "incomplete", "external_terms", "cleared"})
            self.assertTrue(row["reason"])
            self.assertTrue(row["evidence"])
            self.assertTrue(all(str(link).startswith("https://") for link in row["evidence"]))

    def test_all_unaudited_selected_backends_fail_closed(self):
        for row in self.inventory["entries"]:
            with self.subTest(model=row["id"]):
                settings = base_settings()
                settings["global"]["commercial_model_guard"] = "true"
                settings[row["stage"]][row["field"]] = row["value"]
                if row.get("status") == "cleared":
                    self.assertEqual(stage_issue(settings, row["stage"]), "", row["id"])
                else:
                    self.assertTrue(stage_issue(settings, row["stage"]), row["id"])

    def test_ltx_entries_cite_the_licence_of_their_generation(self):
        """LTX 2.3 and LTX 2.5 are under different licences, and their old link was dead."""
        for row in self.inventory["entries"]:
            component = "dearchive" if row["field"] == "dearchive" else row["value"]
            policies = load_policy_registry()["policies"]["CONDITIONAL_COMMERCIAL"]["models"]
            for entry in (policies["ltx"], policies["ltx25"]):
                if component in entry["aliases"]:
                    with self.subTest(model=row["id"]):
                        self.assertIn(entry["license_url"], row["evidence"])
                        self.assertIn(entry["text_encoder"]["model"][:7], row["reason"])

    def test_candidates_cannot_be_marked_cleared(self):
        candidates = self.inventory["candidates"]
        self.assertGreaterEqual(len(candidates), 3)
        for entry in candidates:
            self.assertNotEqual(entry["status"], "cleared")
            self.assertTrue(entry["evidence"])

    def test_ddcolor_reference_entry_in_inventory(self):
        ddcolor_entry = next(
            (row for row in self.inventory["entries"] if row["id"] == "references.method.ddcolor"),
            None,
        )
        self.assertIsNotNone(ddcolor_entry, "references.method.ddcolor must be in model-license-inventory.json")
        self.assertEqual(ddcolor_entry["status"], "cleared")
        self.assertEqual(ddcolor_entry["stage"], "references")
        self.assertEqual(ddcolor_entry["field"], "method")
        self.assertEqual(ddcolor_entry["value"], "ddcolor")
        self.assertIn("Apache-2.0", ddcolor_entry["reason"])
        self.assertTrue(all(link.startswith("https://") for link in ddcolor_entry["evidence"]))

        # Verify commercial policy passes ddcolor without issues
        settings = base_settings()
        settings["global"]["commercial_model_guard"] = "true"
        settings["references"]["method"] = "ddcolor"
        self.assertEqual(stage_issue(settings, "references"), "")

    def test_osi_masked_lab_colour_entry_in_inventory(self):
        entry = next(
            (row for row in self.inventory["entries"] if row["id"] == "colour.method.osi_masked_lab"),
            None,
        )
        self.assertIsNotNone(entry, "colour.method.osi_masked_lab must be in model-license-inventory.json")
        self.assertEqual(entry["status"], "cleared")
        self.assertEqual(entry["stage"], "colour")
        self.assertEqual(entry["field"], "method")
        self.assertEqual(entry["value"], "osi_masked_lab")
        self.assertIn("Apache-2.0", entry["reason"])
        self.assertTrue(all(link.startswith("https://") for link in entry["evidence"]))

        # Verify commercial policy passes osi_masked_lab without issues
        settings = base_settings()
        settings["global"]["commercial_model_guard"] = "true"
        settings["colour"]["method"] = "osi_masked_lab"
        self.assertEqual(stage_issue(settings, "colour"), "")


if __name__ == "__main__":
    unittest.main()
