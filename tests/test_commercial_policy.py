"""GPU-free tests for the commercial model policy and registry engine."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ai_remaster_gui.commercial_policy import (
    CommercialPolicyError,
    PolicyDecision,
    blocked_choices,
    compute_sha256,
    enabled,
    enforce_component,
    evaluate_component,
    load_policy_registry,
    permitted_settings,
    pipeline_issues,
    stage_issue,
)
from ai_remaster_gui.config import ROOT
from ai_remaster_gui.models import STAGES
from ai_remaster_gui.runtime_settings import base_settings, normalize_settings


class CommercialModelPolicyTests(unittest.TestCase):
    def setUp(self):
        self.settings = base_settings()

    def guard(self):
        self.settings["global"]["commercial_model_guard"] = "true"

    def test_default_on_and_override_behavior(self):
        # Commercial Guard defaults to ON (True)
        self.assertTrue(enabled(self.settings))
        # Popping commercial_model_guard still defaults to ON
        self.settings["global"].pop("commercial_model_guard")
        self.assertTrue(enabled(self.settings))

        # Explicit commercial_model_guard="false" turns it off
        self.settings["global"]["commercial_model_guard"] = "false"
        self.assertFalse(enabled(self.settings))

        # non_commercial_benchmark_override="true" overrides guard and disables enforcement
        self.settings["global"]["commercial_model_guard"] = "true"
        self.settings["global"]["non_commercial_benchmark_override"] = "true"
        self.assertFalse(enabled(self.settings))
        self.assertEqual(stage_issue(self.settings, "cleanup"), "")

    def test_normalize_settings_preserves_saved_values_while_applying_defaults(self):
        cfg = base_settings()
        cfg["global"].pop("commercial_model_guard")
        cfg["global"].pop("non_commercial_benchmark_override")
        normalized = normalize_settings(cfg)
        self.assertEqual(normalized["global"]["commercial_model_guard"], "true")
        self.assertEqual(normalized["global"]["non_commercial_benchmark_override"], "false")

        saved_cfg = base_settings()
        saved_cfg["global"]["commercial_model_guard"] = "false"
        saved_cfg["global"]["non_commercial_benchmark_override"] = "true"
        normalized_saved = normalize_settings(saved_cfg)
        self.assertEqual(normalized_saved["global"]["commercial_model_guard"], "false")
        self.assertEqual(normalized_saved["global"]["non_commercial_benchmark_override"], "true")

    def test_cleanup_blocks_both_restricted_models(self):
        self.guard()
        self.settings["cleanup"].update(ai_descratch="true", dearchive="true")
        reason = stage_issue(self.settings, "cleanup")
        self.assertIn("ProPainter", reason)
        self.assertIn("Dearchive", reason)

    def test_devignette_alone_is_not_blocked(self):
        self.guard()
        self.settings["cleanup"].update({"ai_descratch": "false", "dearchive": "false", "devignette": "true"})
        self.assertEqual(stage_issue(self.settings, "cleanup"), "")

    def test_outpainting_fails_closed(self):
        self.guard()
        for model in ("h3", "oumoumad", "official", "ltx25", "wanvace", "future-model"):
            with self.subTest(model=model):
                self.settings["outpaint"]["outpaint_model"] = model
                self.assertTrue(stage_issue(self.settings, "outpaint"))

    def test_reference_override_fails_closed(self):
        self.guard()
        for model in ("qwen", "qwen21", "openai", "future-model"):
            with self.subTest(model=model):
                self.assertTrue(stage_issue(self.settings, "references", model_override=model))
        self.assertIn("research-only", stage_issue(self.settings, "references", model_override="qwen21"))

    def test_color_backends_fail_closed(self):
        self.guard()
        for model in ("deepexemplar", "colormnet", "cmnet2", "both", "ltx", "openai", "future-model"):
            with self.subTest(model=model):
                self.settings["colour"]["method"] = model
                self.assertTrue(stage_issue(self.settings, "colour"))

        # osi_masked_lab passes under commercial guard
        self.settings["colour"]["method"] = "osi_masked_lab"
        self.assertEqual(stage_issue(self.settings, "colour"), "")
        self.settings["colour"]["method"] = "osi-masked-lab"
        self.assertEqual(stage_issue(self.settings, "colour"), "")

    def test_osi_masked_lab_commercial_clearance(self):
        # 1. osi_masked_lab evaluates as allowed_osi with Apache-2.0 license
        decision = evaluate_component("osi_masked_lab")
        self.assertTrue(decision.allowed)
        self.assertEqual(decision.status, "allowed_osi")
        self.assertEqual(decision.license, "Apache-2.0")
        self.assertIn("Apache-2.0", decision.reason)

        decision_alias = evaluate_component("osi-masked-lab")
        self.assertTrue(decision_alias.allowed)
        self.assertEqual(decision_alias.status, "allowed_osi")
        self.assertEqual(decision_alias.license, "Apache-2.0")

        # 2. In Commercial Mode (guard()), stage_issue returns "" (not blocked)
        self.guard()
        self.assertEqual(stage_issue(self.settings, "colour", model_override="osi_masked_lab"), "")
        self.assertEqual(stage_issue(self.settings, "colour", model_override="osi-masked-lab"), "")

        # 3. cmnet2, colormnet, and both remain strictly blocked
        for blocked in ("cmnet2", "colormnet", "both"):
            issue = stage_issue(self.settings, "colour", model_override=blocked)
            self.assertTrue(issue)
            self.assertIn("ColorMNet", issue)

        # enforce_component allows osi_masked_lab and blocks cmnet2/colormnet
        self.assertTrue(enforce_component("osi_masked_lab").allowed)
        with self.assertRaises(CommercialPolicyError):
            enforce_component("cmnet2")
        with self.assertRaises(CommercialPolicyError):
            enforce_component("colormnet")

    def test_utility_stages_are_not_blocked(self):
        self.guard()
        for stage in ("stabilize", "shots", "recomp", "output"):
            self.assertEqual(stage_issue(self.settings, stage), "")

    def test_audio_and_unaudited_upscalers_blocked(self):
        self.guard()
        self.assertTrue(stage_issue(self.settings, "audio"))
        for model in ("ltx25", "ltx25cq", "future-model"):
            self.settings["upscale"]["method"] = model
            self.assertTrue(stage_issue(self.settings, "upscale"))

    def test_audited_upscaler_files_are_cleared(self):
        self.guard()
        fields = {f[0]: f[2] for s in STAGES if s.key == "upscale" for f in s.fields}
        upscale = self.settings["upscale"]
        for method in ("flashvsr", "seedvr2"):
            upscale["method"] = method
            for name in fields[f"{method}_model"].split(":", 1)[1].split("|"):
                with self.subTest(model=name):
                    upscale[f"{method}_model"] = name
                    self.assertEqual(stage_issue(self.settings, "upscale"), "")
            upscale[f"{method}_model"] = "someone-elses-finetune.safetensors"
            self.assertIn("not among the audited files", stage_issue(self.settings, "upscale"))

    def test_upscalers_stay_blocked_without_registry(self):
        self.guard()
        with patch("ai_remaster_gui.commercial_policy.load_policy_registry", return_value={"policies": {}}):
            for method in ("flashvsr", "seedvr2"):
                self.settings["upscale"]["method"] = method
                self.assertTrue(stage_issue(self.settings, "upscale"))

    def test_cq_finisher_needs_its_own_clearance(self):
        self.guard()
        self.settings["global"].update(company_revenue_under_10m_usd="true", ltx_components_audited="true")
        self.settings["upscale"].update(method="ltx25cq", cq_finish="seedvr2")
        self.assertNotIn("not among the audited files", stage_issue(self.settings, "upscale"))
        self.settings["upscale"]["seedvr2_model"] = "someone-elses-finetune.safetensors"
        self.assertIn("not among the audited files", stage_issue(self.settings, "upscale"))

    def test_cq_enhancer_without_a_licence_stays_blocked(self):
        """The author of its LoRA declares no licence, so no confirmation in Settings may open it."""
        self.guard()
        every_box = {key: "true" for key in (
            "company_revenue_under_10m_usd", "ltx_components_audited", "ic_lora_audited", "gemma_encoder_audited")}
        self.settings["global"].update(every_box)
        for finish in ("flashvsr", "seedvr2", "ltx25", "lanczos", "none"):
            self.settings["upscale"].update(method="ltx25cq", cq_finish=finish)
            self.assertIn("no declared licence", stage_issue(self.settings, "upscale"))
        self.assertIn("no declared licence", blocked_choices(self.settings)["upscale"]["method"]["ltx25cq"])
        self.assertEqual(permitted_settings(self.settings)["upscale"]["method"], "flashvsr")
        decision = evaluate_component("ltx25cq", conditional_attestations=every_box)
        self.assertEqual((decision.allowed, decision.status), (False, "hard_blocked"))

    def test_ltx_messages_name_the_text_encoder_that_is_loaded(self):
        """LTX 2.3 loads Gemma 3 under Google's terms, LTX 2.5 loads Gemma 4 under Apache 2.0."""
        self.guard()
        self.settings["cleanup"].update(ai_descratch="false", dearchive="true", detect_defects="false")
        routes = {
            "Gemma 3": [("cleanup", None, "dearchive"), ("colour", "ltx", "ltx"),
                        ("outpaint", "oumoumad", "oumoumad"), ("outpaint", "official", "official")],
            "Gemma 4": [("outpaint", "ltx25", "ltx25"), ("upscale", "ltx25", "ltx-2.5")],
        }
        for encoder, chosen in routes.items():
            other = ({"Gemma 3", "Gemma 4"} - {encoder}).pop()
            for stage, model, component in chosen:
                with self.subTest(stage=stage, model=model):
                    for text in (stage_issue(self.settings, stage, model_override=model), evaluate_component(component).reason):
                        self.assertIn(encoder, text)
                        self.assertNotIn(other, text)
        self.assertIn("link to its licence is dead", stage_issue(self.settings, "cleanup"))

    def test_whole_pipeline_preflight(self):
        self.guard()
        self.assertEqual(pipeline_issues(self.settings, ["cleanup", "stabilize", "references", "colour", "upscale"]), [])

        self.settings["cleanup"]["dearchive"] = "true"
        self.settings["references"]["method"] = "qwen"
        problems = pipeline_issues(self.settings, ["cleanup", "stabilize", "references", "colour"])
        self.assertEqual(len(problems), 2)
        self.assertIn("cleanup", problems[0])
        self.assertIn("references", problems[1])

        # Selecting an un-audited colour method triggers the colour block as well
        self.settings["colour"]["method"] = "deepexemplar"
        problems_with_deep = pipeline_issues(self.settings, ["cleanup", "stabilize", "references", "colour"])
        self.assertEqual(len(problems_with_deep), 3)
        self.assertIn("colour", problems_with_deep[2])

    def test_allowed_osi_models(self):
        for cid, expected_lic in (
            ("ddcolor", "Apache-2.0"),
            ("deoldify", "MIT"),
            ("osi_masked_lab", "Apache-2.0"),
            ("osi-masked-lab", "Apache-2.0"),
            ("qwen3-vl", "Apache-2.0"),
            ("sam2", "Apache-2.0"),
            ("sam2.1", "Apache-2.0"),
            ("bytetrack", "MIT"),
            ("pyscenedetect", "BSD-3-Clause"),
        ):
            with self.subTest(component_id=cid):
                decision = evaluate_component(cid)
                self.assertTrue(decision.allowed, f"{cid} should be allowed")
                self.assertEqual(decision.status, "allowed_osi")
                self.assertEqual(decision.license, expected_lic)

        # DDColor in references stage is not blocked
        self.assertEqual(stage_issue(self.settings, "references", model_override="ddcolor"), "")
        # DeOldify in colour stage is not blocked
        self.assertEqual(stage_issue(self.settings, "colour", model_override="deoldify"), "")
        # OSI Masked LAB in colour stage is not blocked
        self.assertEqual(stage_issue(self.settings, "colour", model_override="osi_masked_lab"), "")

        # Qwen-2511 requires audited SHA-256 or audit flag
        qwen_decision = evaluate_component("qwen-image-edit-2511")
        self.assertFalse(qwen_decision.allowed)
        self.assertEqual(qwen_decision.status, "un-audited")

        qwen_audited = evaluate_component("qwen-image-edit-2511", conditional_attestations={"qwen_2511_audited": True})
        self.assertTrue(qwen_audited.allowed)
        self.assertEqual(qwen_audited.status, "allowed_osi")

    def test_hard_block_commercial_models(self):
        hard_blocked = [
            "cmnet2",
            "colormnet",
            "qwen-image-2.1",
            "qwen21",
            "propainter",
            "h3",
            "minimax-h3",
            "sam3.1",
            "sam-3.1",
            "sam3",
        ]
        for cid in hard_blocked:
            with self.subTest(component_id=cid):
                # Even if conditional flags are passed, hard-blocked models must stay blocked
                decision = evaluate_component(
                    cid,
                    conditional_attestations={"company_revenue_under_10m_usd": True, "weight_vgg19_audited": True},
                )
                self.assertFalse(decision.allowed)
                self.assertEqual(decision.status, "hard_blocked")
                with self.assertRaises(CommercialPolicyError):
                    enforce_component(cid)

        # Verify stage_issue blocks each hard-blocked model in relevant stages
        self.guard()
        # CMNET2 and ColorMNet in colour
        for m in ("cmnet2", "colormnet", "both"):
            self.assertTrue(stage_issue(self.settings, "colour", model_override=m))
            self.assertIn("ColorMNet", stage_issue(self.settings, "colour", model_override=m))
        # Qwen-2.1 in references
        self.assertTrue(stage_issue(self.settings, "references", model_override="qwen21"))
        self.assertIn("research-only", stage_issue(self.settings, "references", model_override="qwen21"))
        # ProPainter in cleanup and dust
        self.settings["cleanup"]["ai_descratch"] = "true"
        self.assertIn("ProPainter", stage_issue(self.settings, "cleanup"))
        self.settings["cleanup"]["ai_descratch"] = "false"
        self.assertIn("ProPainter", stage_issue(self.settings, "dust", model_override="propainter"))
        # MiniMax H3 in outpaint
        self.assertIn("MiniMax H3", stage_issue(self.settings, "outpaint", model_override="h3"))

    def test_conditional_commercial_ltx(self):
        # Default fails without revenue attestation and audited components
        default_dec = evaluate_component("ltx")
        self.assertFalse(default_dec.allowed)
        self.assertEqual(default_dec.status, "conditional_blocked")

        # Revenue alone is insufficient
        rev_only = evaluate_component("ltx", conditional_attestations={"company_revenue_under_10m_usd": True})
        self.assertFalse(rev_only.allowed)
        self.assertEqual(rev_only.status, "conditional_blocked")

        # Components alone are insufficient (when revenue un-attested or False)
        comp_only = evaluate_component("ltx", conditional_attestations={"ltx_components_audited": True})
        self.assertFalse(comp_only.allowed)
        self.assertEqual(comp_only.status, "conditional_blocked")

        # If revenue >= $10M (revenue flag explicitly False), it must be blocked even if components are audited
        rev_over_10m = evaluate_component(
            "ltx",
            conditional_attestations={
                "company_revenue_under_10m_usd": False,
                "ic_lora_audited": True,
                "gemma_encoder_audited": True,
            },
        )
        self.assertFalse(rev_over_10m.allowed)
        self.assertEqual(rev_over_10m.status, "conditional_blocked")
        self.assertIn("company_revenue_under_10m_usd", rev_over_10m.reason)

        # Partial component audits are insufficient
        ic_only = evaluate_component(
            "ltx",
            conditional_attestations={
                "company_revenue_under_10m_usd": True,
                "ic_lora_audited": True,
                "gemma_encoder_audited": False,
            },
        )
        self.assertFalse(ic_only.allowed)
        self.assertEqual(ic_only.status, "conditional_blocked")

        gemma_only = evaluate_component(
            "ltx",
            conditional_attestations={
                "company_revenue_under_10m_usd": True,
                "ic_lora_audited": False,
                "gemma_encoder_audited": True,
            },
        )
        self.assertFalse(gemma_only.allowed)
        self.assertEqual(gemma_only.status, "conditional_blocked")

        # Both revenue and audited components satisfy clearance (with individual flags)
        cleared = evaluate_component(
            "ltx",
            conditional_attestations={
                "company_revenue_under_10m_usd": True,
                "ic_lora_audited": True,
                "gemma_encoder_audited": True,
            },
        )
        self.assertTrue(cleared.allowed)
        self.assertEqual(cleared.status, "conditional_cleared")

        # Bundle flag also satisfies component requirement when revenue < $10M
        cleared_bundle = evaluate_component(
            "ltx",
            conditional_attestations={
                "company_revenue_under_10m_usd": True,
                "ltx_components_audited": True,
            },
        )
        self.assertTrue(cleared_bundle.allowed)
        self.assertEqual(cleared_bundle.status, "conditional_cleared")

        # Test LTX aliases resolve properly
        for alias in ("ltx", "ltx23", "ltx-2.3", "ltx25", "ltx-2.5", "dearchive", "oumoumad", "official"):
            with self.subTest(alias=alias):
                dec = evaluate_component(
                    alias,
                    conditional_attestations={
                        "company_revenue_under_10m_usd": True,
                        "ic_lora_audited": True,
                        "gemma_encoder_audited": True,
                    },
                )
                self.assertTrue(dec.allowed)
                self.assertEqual(dec.status, "conditional_cleared")

        # In stage_issue across stages:
        # 1. cleanup (dearchive alone)
        self.settings["cleanup"].update({"ai_descratch": "false", "dearchive": "true", "detect_defects": "false"})
        self.assertTrue(stage_issue(self.settings, "cleanup"))  # Blocked by default
        self.settings["global"]["company_revenue_under_10m_usd"] = "true"
        self.settings["global"]["ltx_components_audited"] = "true"
        self.assertEqual(stage_issue(self.settings, "cleanup"), "")  # Cleared with conditions

        # 2. outpaint (oumoumad, official, ltx25)
        for model in ("oumoumad", "official", "ltx25"):
            self.settings["outpaint"]["outpaint_model"] = model
            # With flags set, cleared
            self.assertEqual(stage_issue(self.settings, "outpaint"), "")
            # Clear revenue flag, blocked
            self.settings["global"]["company_revenue_under_10m_usd"] = "false"
            self.assertTrue(stage_issue(self.settings, "outpaint"))
            self.settings["global"]["company_revenue_under_10m_usd"] = "true"

        # 3. colour (ltx)
        self.settings["colour"]["method"] = "ltx"
        self.assertEqual(stage_issue(self.settings, "colour"), "")
        self.settings["global"]["company_revenue_under_10m_usd"] = "false"
        self.assertTrue(stage_issue(self.settings, "colour"))
        self.settings["global"]["company_revenue_under_10m_usd"] = "true"

        # 4. upscale (ltx25)
        self.settings["upscale"]["method"] = "ltx25"
        self.assertEqual(stage_issue(self.settings, "upscale"), "")
        self.settings["global"]["company_revenue_under_10m_usd"] = "false"
        self.assertTrue(stage_issue(self.settings, "upscale"))
        self.settings["global"]["company_revenue_under_10m_usd"] = "true"

    def test_conditional_commercial_deep_exemplar(self):
        # Default fails without weight/VGG19 audit flag
        default_dec = evaluate_component("deepexemplar")
        self.assertFalse(default_dec.allowed)
        self.assertEqual(default_dec.status, "conditional_blocked")

        # Cleared when weight_vgg19_audited is true
        cleared = evaluate_component("deepexemplar", conditional_attestations={"weight_vgg19_audited": True})
        self.assertTrue(cleared.allowed)
        self.assertEqual(cleared.status, "conditional_cleared")

        # In stage_issue: colour with deepexemplar
        self.settings["colour"]["method"] = "deepexemplar"
        self.assertTrue(stage_issue(self.settings, "colour"))
        self.settings["global"]["weight_vgg19_audited"] = "true"
        self.assertEqual(stage_issue(self.settings, "colour"), "")

    def test_fail_closed_unknown_component(self):
        unknown_id = "unknown-vision-model-xyz-v9"
        decision = evaluate_component(unknown_id)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.status, "unknown")
        self.assertIn("has not been reviewed", decision.reason)

        with self.assertRaises(CommercialPolicyError):
            enforce_component(unknown_id)

    def test_diagnostic_error_for_unaudited_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            test_cases = [
                ("custom_lora", "custom_lora_experiment.safetensors", "lora", b"bytes for custom lora"),
                ("custom_checkpoint", "base_model_v1.ckpt", "checkpoint", b"bytes for checkpoint"),
                ("custom_encoder", "text_encoder.safetensors", "text_encoder", b"bytes for text encoder"),
            ]
            for cid, filename, comp_type, content in test_cases:
                with self.subTest(component_type=comp_type, filename=filename):
                    file_path = Path(tmp_dir) / filename
                    file_path.write_bytes(content)
                    expected_hash = hashlib.sha256(content).hexdigest()

                    # Evaluating an un-audited component with a local file
                    decision = evaluate_component(
                        cid,
                        file_path=file_path,
                        component_type=comp_type,
                    )
                    self.assertFalse(decision.allowed)
                    self.assertEqual(decision.sha256, expected_hash)
                    # The diagnostic message MUST include component type, filename, and computed SHA-256
                    self.assertIn(comp_type, decision.reason.lower())
                    self.assertIn(filename, decision.reason)
                    self.assertIn(expected_hash, decision.reason)

                    # enforce_component raises CommercialPolicyError with the exact diagnostic message
                    with self.assertRaises(CommercialPolicyError) as ctx:
                        enforce_component(cid, file_path=file_path, component_type=comp_type)
                    self.assertIn(comp_type, str(ctx.exception).lower())
                    self.assertIn(filename, str(ctx.exception))
                    self.assertIn(expected_hash, str(ctx.exception))

    def test_acceptance_gate_commercial_and_nc_rejection(self):
        """Acceptance Gate: verify DDColor and audited Qwen-2511 succeed while NC models fail cleanly."""
        self.guard()

        # 1. Commercial reference pass with DDColor succeeds
        ddcolor_issue = stage_issue(self.settings, "references", model_override="ddcolor")
        self.assertEqual(ddcolor_issue, "", "DDColor reference pass must succeed under commercial guard")
        ddcolor_decision = evaluate_component("ddcolor")
        self.assertTrue(ddcolor_decision.allowed)
        self.assertEqual(ddcolor_decision.status, "allowed_osi")
        self.assertEqual(ddcolor_decision.license, "Apache-2.0")

        # 2. Commercial reference pass with audited Qwen-2511 succeeds
        self.settings["global"]["qwen_2511_audited"] = "true"
        qwen_issue = stage_issue(self.settings, "references", model_override="qwen")
        self.assertEqual(qwen_issue, "", "Audited Qwen-2511 reference pass must succeed")
        qwen_decision = evaluate_component("qwen-image-edit-2511", conditional_attestations={"qwen_2511_audited": True})
        self.assertTrue(qwen_decision.allowed)

        # 3. Clean rejection when any Non-Commercial (NC) model is selected
        nc_cases = [
            ("references", "qwen21", "Qwen-Image-2.1"),
            ("colour", "colormnet", "ColorMNet"),
            ("colour", "cmnet2", "ColorMNet"),
            ("cleanup", "propainter", "ProPainter"),
            ("outpaint", "h3", "MiniMax H3"),
        ]
        for stage, model, expected_text in nc_cases:
            with self.subTest(stage=stage, model=model):
                if stage == "cleanup":
                    self.settings["cleanup"]["ai_descratch"] = "true"
                    issue = stage_issue(self.settings, "cleanup")
                    self.settings["cleanup"]["ai_descratch"] = "false"
                else:
                    issue = stage_issue(self.settings, stage, model_override=model)
                self.assertTrue(issue, f"{stage} with {model} must be blocked")
                self.assertIn(expected_text, issue)

                # enforce_component fails closed
                with self.assertRaises(CommercialPolicyError):
                    enforce_component(model)

    def test_zero_placeholder_hashes_in_policy_registry(self):
        reg = load_policy_registry()
        self.assertEqual(reg.get("schema_version"), "1.0.0")
        policies = reg.get("policies", {})

        for category_name, category in policies.items():
            models = category.get("models", {})
            for model_id, model_def in models.items():
                hashes = model_def.get("audited_hashes", [])
                for h in hashes:
                    self.assertIsInstance(h, str)
                    self.assertEqual(len(h), 64, f"Hash for {model_id} must be 64 characters")
                    self.assertFalse(all(c == "0" for c in h), f"Placeholder zero-hash found in {model_id}")
                    self.assertNotIn("placeholder", h.lower())
                    self.assertNotIn("todo", h.lower())

    def test_missing_or_corrupt_registry_fails_closed(self):
        missing_path = ROOT / "configs" / "non_existent_policy_registry_9999.json"
        reg = load_policy_registry(missing_path)
        decision = evaluate_component("ddcolor", registry=reg)
        self.assertFalse(decision.allowed)
        self.assertEqual(decision.status, "unknown")

    def test_load_policy_registry_coerces_string_paths(self):
        from ai_remaster_gui.commercial_policy import REGISTRY_PATH
        # Passing string path must not raise AttributeError
        reg_from_str = load_policy_registry(str(REGISTRY_PATH))
        self.assertEqual(reg_from_str.get("schema_version"), "1.0.0")
        self.assertIn("policies", reg_from_str)

        # Missing string path fails closed cleanly without AttributeError
        missing_str = str(ROOT / "configs" / "non_existent_policy_registry_9999.json")
        reg_missing = load_policy_registry(missing_str)
        self.assertEqual(reg_missing, {"schema_version": "1.0.0", "policies": {}})

    def test_server_update_settings_syncs_commercial_guard_and_override(self):
        """Verify update_settings automatically syncs non_commercial_benchmark_override when commercial_model_guard changes."""
        from unittest.mock import MagicMock
        from ai_remaster_gui.server import PipelineApp

        app_inst = PipelineApp.__new__(PipelineApp)
        app_inst.settings = {"global": {}}
        app_inst.lock = MagicMock()
        app_inst.save = MagicMock()
        app_inst.log = []
        app_inst.clear_derived_stage_inputs = MagicMock()
        app_inst.hydrate_stage_inputs = MagicMock()

        # Guard set to false -> non_commercial_benchmark_override becomes "true"
        app_inst.update_settings("global", {"commercial_model_guard": "false"})
        self.assertEqual(app_inst.settings["global"]["commercial_model_guard"], "false")
        self.assertEqual(app_inst.settings["global"]["non_commercial_benchmark_override"], "true")

        # Guard set to true -> non_commercial_benchmark_override becomes "false"
        app_inst.update_settings("global", {"commercial_model_guard": "true"})
        self.assertEqual(app_inst.settings["global"]["commercial_model_guard"], "true")
        self.assertEqual(app_inst.settings["global"]["non_commercial_benchmark_override"], "false")

        # Explicit override is preserved
        app_inst.update_settings("global", {"commercial_model_guard": "false", "non_commercial_benchmark_override": "custom"})
        self.assertEqual(app_inst.settings["global"]["non_commercial_benchmark_override"], "custom")

    def test_server_stage_compliance_recording_and_collection(self):
        """Verify _record_stage_compliance resolves models for references/colour and records via append_compliance_record."""
        from unittest.mock import MagicMock, patch
        from ai_remaster_gui.server import PipelineApp

        app_inst = PipelineApp.__new__(PipelineApp)
        app_inst.settings = {
            "global": {"commercial_model_guard": "true"},
            "references": {"method": "ddcolor"},
            "colour": {"method": "osi_masked_lab"},
        }
        app_inst.lock = MagicMock()
        app_inst.save = MagicMock()
        app_inst.log = []
        app_inst.hydrate_stage_inputs = MagicMock()
        app_inst._start_console_progress_reporter = MagicMock(return_value=(MagicMock(), MagicMock()))
        app_inst._stop_console_progress_reporter = MagicMock()

        # 1. references with ddcolor
        with patch("ai_remaster_gui.compliance.append_compliance_record") as mock_append:
            app_inst._record_stage_compliance("references")
            mock_append.assert_called_once()
            _, kwargs = mock_append.call_args
            self.assertEqual(kwargs["stage"], "references")
            self.assertEqual(kwargs["models"], [{"model_id": "ddcolor", "component_type": "checkpoint"}])

        # 2. references with qwen
        app_inst.settings["references"]["method"] = "qwen"
        with patch("ai_remaster_gui.compliance.append_compliance_record") as mock_append:
            app_inst._record_stage_compliance("references")
            mock_append.assert_called_once()
            _, kwargs = mock_append.call_args
            self.assertEqual(kwargs["stage"], "references")
            self.assertEqual(kwargs["models"], [{"model_id": "qwen_2511", "component_type": "checkpoint"}])

        # 3. colour with osi_masked_lab
        with patch("ai_remaster_gui.compliance.append_compliance_record") as mock_append:
            app_inst._record_stage_compliance("colour")
            mock_append.assert_called_once()
            _, kwargs = mock_append.call_args
            self.assertEqual(kwargs["stage"], "colour")
            self.assertEqual(kwargs["models"], [{"model_id": "osi_masked_lab", "component_type": "backend"}])

        # 4. Unknown/unresolved method does not call append_compliance_record
        app_inst.settings["colour"]["method"] = "other_custom"
        with patch("ai_remaster_gui.compliance.append_compliance_record") as mock_append:
            app_inst._record_stage_compliance("colour")
            mock_append.assert_not_called()

        # Every LTX route is recorded, otherwise the report would lack its notice
        for stage, values, component in (
            ("cleanup", {"dearchive": "true"}, "dearchive"), ("cleanup", {"dearchive": "false"}, ""),
            ("outpaint", {"outpaint_model": "oumoumad"}, "oumoumad"), ("outpaint", {"outpaint_model": "official"}, "official"),
            ("outpaint", {"outpaint_model": "ltx25"}, "ltx25"), ("outpaint", {"outpaint_model": "wanvace"}, ""),
            ("colour", {"method": "ltx"}, "ltx"),
            ("upscale", {"method": "ltx25"}, "ltx25"), ("upscale", {"method": "ltx25cq"}, "ltx25cq"),
        ):
            app_inst.settings[stage] = values
            with self.subTest(stage=stage, values=values), patch("ai_remaster_gui.compliance.append_compliance_record") as mock_append:
                app_inst._record_stage_compliance(stage)
                self.assertEqual([call.kwargs["models"][0]["model_id"] for call in mock_append.call_args_list], [component] if component else [])
        self.assertEqual(app_inst.log, [])

        # 5. Exception during compliance recording is safely caught and logged
        with patch("ai_remaster_gui.compliance.append_compliance_record", side_effect=RuntimeError("Disk failure")):
            app_inst.settings["references"]["method"] = "ddcolor"
            app_inst._record_stage_compliance("references")
            self.assertTrue(any("Compliance recording skipped for references: Disk failure" in str(msg) for msg in app_inst.log))

        # 6. _collect_output calls _record_stage_compliance on exit code 0
        app_inst.process = MagicMock()
        app_inst.process.stdout = ["Done line"]
        app_inst.process.wait.return_value = 0
        app_inst.running_stage = "references"
        app_inst.running_stage_key = "references"
        with patch.object(app_inst, "_record_stage_compliance") as mock_record:
            app_inst._collect_output("references")
            mock_record.assert_called_once_with("references")


if __name__ == "__main__":
    unittest.main()
