"""GPU-free tests for the DDColor Reference Generator script, wrapper, and integration."""

from __future__ import annotations

from contextlib import redirect_stdout
import csv
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

from ai_remaster_gui.commercial_policy import (
    CommercialPolicyError,
    enforce_component,
    evaluate_component,
    stage_issue,
)
from ai_remaster_gui import references
from ai_remaster_gui.config import ROOT
from ai_remaster_gui.runtime_settings import base_settings
from scripts.ddcolor_reference import (
    DDColorModel,
    build_parser,
    colorize_frame,
    colorize_reference_shot,
    load_model,
    process_manifest,
    read_manifest_lines,
    resolve_device,
    write_manifest_lines,
)
import scripts.ddcolor_reference as ddcolor_script
from scripts import further_stills
from scripts.ddcolor_arch import DDColorOfficial, _LastPixelShuffleICNR, _UnetBlockWide
from scripts.osi_masked_lab import apply_strict_l_lock
from scripts.reference_sets import reference_items, remove_reference_item


class DDColorReferenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp_dir_obj = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp_dir_obj.name)

    def tearDown(self):
        self.tmp_dir_obj.cleanup()

    def _create_test_image(self, width: int = 64, height: int = 64) -> tuple[Path, np.ndarray]:
        """Create a synthetic test image file with varying luminance and color."""
        img_path = self.tmp_dir / f"test_input_{width}x{height}.png"
        # Gradient pattern with diverse luminance levels
        y, x = np.mgrid[0:height, 0:width]
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[:, :, 0] = (x * (255 / max(1, width - 1))).astype(np.uint8)
        arr[:, :, 1] = (y * (255 / max(1, height - 1))).astype(np.uint8)
        arr[:, :, 2] = ((x + y) * (127 / max(1, width + height - 2))).astype(np.uint8)
        Image.fromarray(arr).save(img_path)
        return img_path, arr

    # --------------------------------------------------------------------------
    # 1. CLI Parameter Parsing and Wrapper Invocation
    # --------------------------------------------------------------------------

    def test_cli_parser_defaults_and_options(self):
        parser = build_parser()

        # Requires either --manifest or --input-image when invoked via CLI main
        with patch.object(sys, "argv", ["ddcolor_reference.py"]):
            with self.assertRaises(SystemExit) as ctx:
                ddcolor_script.main()
            self.assertEqual(ctx.exception.code, 2)

        # Parses input-image mode
        args = parser.parse_args(["--input-image", "input.png", "--output", "out.png", "--dry-run"])
        self.assertEqual(args.input_image, Path("input.png"))
        self.assertEqual(args.output, Path("out.png"))
        self.assertTrue(args.dry_run)
        self.assertEqual(args.device, "auto")
        self.assertEqual(args.input_size, 512)

        # Parses manifest mode with custom parameters
        args = parser.parse_args([
            "--manifest", "shots.csv",
            "--output-root", "out_stills",
            "--device", "cpu",
            "--seed", "1234",
            "--limit", "5",
            "--compliance-output-dir", "comp_out",
        ])
        self.assertEqual(args.manifest, Path("shots.csv"))
        self.assertEqual(args.output_root, Path("out_stills"))
        self.assertEqual(args.device, "cpu")
        self.assertEqual(args.seed, 1234)
        self.assertEqual(args.limit, 5)
        self.assertEqual(args.compliance_output_dir, Path("comp_out"))

    def test_wrapper_invocation_and_help(self):
        wrapper_path = ROOT / "wrappers" / "ddcolor_reference.bat"
        self.assertTrue(wrapper_path.is_file(), f"Wrapper script missing: {wrapper_path}")

        # Run wrapper with --help on Windows
        if sys.platform == "win32":
            res = subprocess.run(
                ["cmd.exe", "/c", str(wrapper_path), "--help"],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(res.returncode, 0)
            self.assertIn("DDColor fast deterministic reference draft generator", res.stdout)
            self.assertIn("--dry-run", res.stdout)
            self.assertIn("--manifest", res.stdout)
            self.assertIn("--input-image", res.stdout)

    def test_cli_main_dry_run_single_image(self):
        img_path, _ = self._create_test_image(32, 32)
        out_path = self.tmp_dir / "out_cli.png"
        comp_dir = self.tmp_dir / "compliance"

        test_args = [
            "ddcolor_reference.py",
            "--input-image", str(img_path),
            "--output", str(out_path),
            "--dry-run",
            "--seed", "42",
            "--compliance-output-dir", str(comp_dir),
        ]
        with patch.object(sys, "argv", test_args):
            exit_code = ddcolor_script.main()
            self.assertEqual(exit_code, 0)

        self.assertTrue(out_path.is_file())
        with Image.open(out_path) as im:
            self.assertEqual(im.size, (32, 32))

        # Check compliance report recorded
        comp_report = comp_dir / "compliance_report.json"
        self.assertTrue(comp_report.is_file())
        with comp_report.open("r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertTrue(data["overall_commercial_compliant"])
        self.assertEqual(data["runs"][0]["stage"], "references")
        self.assertEqual(data["runs"][0]["models"][0]["model_id"], "ddcolor")
        self.assertEqual(data["runs"][0]["seeds"], {"references": 42})

    # --------------------------------------------------------------------------
    # 2. Deterministic Synthetic Dry-Run Inference Preserving Luminance
    # --------------------------------------------------------------------------

    def test_dry_run_strictly_preserves_grayscale_luminance(self):
        """Verify 'The original pixels win': luminance L in Lab space is preserved within integer conversion tolerance."""
        # 1. Midtone grayscale image test (where sRGB gamut clipping does not occur)
        h, w = 48, 48
        gray_midtones = np.random.default_rng(7).integers(60, 200, size=(h, w), dtype=np.uint8)
        out_mid_rgb = colorize_frame(gray_midtones, model_path="fake.pth", dry_run=True, seed=42)
        self.assertEqual(out_mid_rgb.shape, (h, w, 3))
        self.assertEqual(out_mid_rgb.dtype, np.uint8)

        # Extract L channel from input and output
        in_mid_rgb = cv2.cvtColor(gray_midtones, cv2.COLOR_GRAY2RGB)
        orig_l_mid = cv2.cvtColor(in_mid_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
        out_l_mid = cv2.cvtColor(out_mid_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]

        # On midtones, L must be preserved within integer rounding tolerance (atol=3)
        np.testing.assert_allclose(
            orig_l_mid,
            out_l_mid,
            atol=3,
            err_msg="Midtone luminance L must be preserved within integer conversion tolerance (atol=3)",
        )
        self.assertLess(
            float(np.mean(np.abs(orig_l_mid.astype(float) - out_l_mid.astype(float)))),
            0.5,
            "Mean luminance error across midtones must be minimal (<0.5)",
        )

        # 2. Full dynamic range [0, 255] gradient test
        y, x = np.mgrid[0:h, 0:w]
        gray_gradient = (x * (255 / (w - 1))).astype(np.uint8)
        out_grad_rgb = colorize_frame(gray_gradient, model_path="fake.pth", dry_run=True, seed=42)
        in_grad_rgb = cv2.cvtColor(gray_gradient, cv2.COLOR_GRAY2RGB)
        orig_l_grad = cv2.cvtColor(in_grad_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]
        out_l_grad = cv2.cvtColor(out_grad_rgb, cv2.COLOR_RGB2LAB)[:, :, 0]

        # Across full dynamic range (including deep shadows where sRGB gamut limits apply),
        # max deviation is bounded (atol=10) and mean absolute deviation is under 1.0.
        np.testing.assert_allclose(
            orig_l_grad,
            out_l_grad,
            atol=10,
            err_msg="Full-range luminance must be preserved within gamut conversion bounds (atol=10)",
        )
        self.assertLess(
            float(np.mean(np.abs(orig_l_grad.astype(float) - out_l_grad.astype(float)))),
            1.0,
            "Mean luminance error across gradient must be under 1.0",
        )

        # 3. Grayscale 3D array input (H, W, 1)
        gray_3d = np.expand_dims(gray_midtones, axis=2)
        out_rgb_gray3d = colorize_frame(gray_3d, model_path="fake.pth", dry_run=True, seed=42)
        out_l_3d = cv2.cvtColor(out_rgb_gray3d, cv2.COLOR_RGB2LAB)[:, :, 0]
        np.testing.assert_allclose(orig_l_mid, out_l_3d, atol=3)

    def test_dry_run_determinism_and_seed_variation(self):
        h, w = 32, 32
        gray_midtones = np.random.default_rng(7).integers(60, 200, size=(h, w), dtype=np.uint8)

        # Same seed produces bit-identical RGB output
        out1 = colorize_frame(gray_midtones, model_path="fake.pth", dry_run=True, seed=999)
        out2 = colorize_frame(gray_midtones, model_path="fake.pth", dry_run=True, seed=999)
        np.testing.assert_array_equal(out1, out2)

        # Different seed produces distinct chromaticity while preserving luminance
        out3 = colorize_frame(gray_midtones, model_path="fake.pth", dry_run=True, seed=111)
        self.assertFalse(np.array_equal(out1, out3), "Different seeds should produce different color tones")

        lab1 = cv2.cvtColor(out1, cv2.COLOR_RGB2LAB)
        lab3 = cv2.cvtColor(out3, cv2.COLOR_RGB2LAB)
        np.testing.assert_allclose(
            lab1[:, :, 0],
            lab3[:, :, 0],
            atol=2,
            err_msg="Luminance must remain preserved across seeds within integer conversion tolerance",
        )

    # --------------------------------------------------------------------------
    # 3. Fail-Closed Behavior on Missing Weights
    # --------------------------------------------------------------------------

    def test_missing_weights_raises_fatal_file_not_found(self):
        missing_path = self.tmp_dir / "nonexistent_ddcolor_weights_9999.pth"
        _, rgb_arr = self._create_test_image(16, 16)

        # Running colorize_frame without dry-run when weights are missing MUST raise FileNotFoundError
        with self.assertRaises(FileNotFoundError) as ctx:
            colorize_frame(rgb_arr, model_path=missing_path, dry_run=False)
        self.assertIn("DDColor model checkpoint not found", str(ctx.exception))

        # load_model also fails closed
        with self.assertRaises(FileNotFoundError) as ctx:
            load_model(missing_path)
        self.assertIn("DDColor model weights not found", str(ctx.exception))

        # CLI invocation without --dry-run fails closed
        img_path, _ = self._create_test_image(16, 16)
        test_args = [
            "ddcolor_reference.py",
            "--input-image", str(img_path),
            "--model-path", str(missing_path),
        ]
        with patch.object(sys, "argv", test_args):
            with self.assertRaises(FileNotFoundError):
                ddcolor_script.main()

    # --------------------------------------------------------------------------
    # 4. Mocked Neural Inference in CI without GPU
    # --------------------------------------------------------------------------

    def test_mocked_neural_inference_pipeline(self):
        """Verify real non-dry-run neural execution path on CPU with mocked PyTorch weights."""
        torch.manual_seed(42)
        orig_h, orig_w = 40, 40
        _, rgb_arr = self._create_test_image(orig_w, orig_h)
        orig_lab = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB)
        orig_l = orig_lab[:, :, 0]

        # Construct a real PyTorch module or mock model on CPU
        mock_model = DDColorModel(in_channels=3, out_channels=2)
        mock_model.eval()

        dummy_path = self.tmp_dir / "mock_weights.pth"
        dummy_path.write_bytes(b"dummy checkpoint content")

        # Colorize through neural path (dry_run=False)
        out_rgb = colorize_frame(
            rgb_arr,
            model_path=dummy_path,
            device="cpu",
            dry_run=False,
            input_size=64,
            model=mock_model,
        )

        self.assertEqual(out_rgb.shape, (orig_h, orig_w, 3))
        self.assertEqual(out_rgb.dtype, np.uint8)

        # Verify luminance preservation through neural path within integer conversion tolerance
        out_lab = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2LAB)
        np.testing.assert_allclose(
            orig_l,
            out_lab[:, :, 0],
            atol=12,
            err_msg="Neural colorization path must preserve original luminance L within conversion bounds",
        )

        # Test with neutral mock model (zero chroma) preserving exact luminance
        zero_model = MagicMock()
        zero_model.to.return_value = zero_model
        zero_model.eval.return_value = zero_model
        zero_model.return_value = torch.zeros((1, 2, 64, 64), dtype=torch.float32)

        out_zero_rgb = colorize_frame(
            rgb_arr,
            model_path=dummy_path,
            device="cpu",
            dry_run=False,
            input_size=64,
            model=zero_model,
        )
        out_zero_lab = cv2.cvtColor(out_zero_rgb, cv2.COLOR_RGB2LAB)
        np.testing.assert_allclose(
            orig_l,
            out_zero_lab[:, :, 0],
            atol=2,
            err_msg="Zero-chroma neural path must preserve original luminance within atol=2",
        )

    def test_mocked_checkpoint_loading_via_torch_load(self):
        """Verify load_model correctly unpacks state_dict checkpoint from torch.load."""
        dummy_path = self.tmp_dir / "mock_checkpoint.pth"
        dummy_path.write_bytes(b"mock state dict")

        # Create dummy state dict matching DDColorModel
        dummy_state = DDColorModel().state_dict()
        with patch("torch.load", return_value={"state_dict": dummy_state}):
            loaded = load_model(dummy_path, device="cpu")
            self.assertIsInstance(loaded, nn.Module)

        # Mismatched checkpoint dictionary (0 matching keys) raises ValueError
        with patch("torch.load", return_value={"state_dict": {"completely_unrelated_layer.weight": torch.zeros(10)}}):
            with self.assertRaises(ValueError) as ctx:
                load_model(dummy_path, device="cpu")
            self.assertIn("does not match DDColorModel architecture (0 matching keys)", str(ctx.exception))

        # Unsupported checkpoint object type raises ValueError
        with patch("torch.load", return_value="invalid_checkpoint_object"):
            with self.assertRaises(ValueError) as ctx:
                load_model(dummy_path, device="cpu")
            self.assertIn("unsupported format", str(ctx.exception))

    def test_official_piddnad_ddcolor_checkpoint_detection_and_loading(self):
        """Verify load_model detects official piddnad/DDColor dual-decoder checkpoints and fails closed if package missing."""
        dummy_path = self.tmp_dir / "official_ddcolor.pth"
        dummy_path.write_bytes(b"mock official ddcolor")

        # Official hallmarks: encoder.backbone, color_decoder, pixel_decoder
        for hallmark in (
            "encoder.backbone.layer1.conv1.weight",
            "color_decoder.layers.0.weight",
            "pixel_decoder.mask_features.weight",
        ):
            with self.subTest(hallmark=hallmark):
                with patch("torch.load", return_value={"params": {hallmark: torch.zeros(10)}}):
                    with self.assertRaises(RuntimeError) as ctx:
                        load_model(dummy_path, device="cpu")
                    self.assertIn("official piddnad/DDColor model", str(ctx.exception))
                    self.assertIn("requires the optional 'ddcolor' package", str(ctx.exception))
                    self.assertIn("pip install ddcolor", str(ctx.exception))

        # Checkpoint is already nn.Module
        mock_module = nn.Linear(2, 2)
        with patch("torch.load", return_value=mock_module):
            loaded = load_model(dummy_path, device="cpu")
            self.assertIs(loaded, mock_module)

        # Official hallmarks when ddcolor builder is importable
        mock_built_model = nn.Linear(3, 2)
        mock_builder = MagicMock(return_value=mock_built_model)
        mock_built_model.load_state_dict = MagicMock()
        with patch("torch.load", return_value={"params": {"encoder.backbone.conv.weight": torch.zeros(5)}}):
            with patch.dict(sys.modules, {"ddcolor": MagicMock(), "ddcolor.builder": MagicMock(build_model=mock_builder)}):
                loaded = load_model(dummy_path, device="cpu")
                mock_builder.assert_called_once()
                self.assertIs(loaded, mock_built_model)

    def test_builtin_arch_normalizes_input_like_upstream(self):
        """Upstream DDColor.forward feeds ImageNet-normalized RGB to both the encoder and refine_net."""
        torch.manual_seed(0)
        model = DDColorOfficial(encoder_name="convnext-t", dec_layers=1).eval()
        seen = {}
        model.encoder.register_forward_pre_hook(lambda _m, args: seen.update(encoder=args[0]))
        model.refine_net.register_forward_pre_hook(lambda _m, args: seen.update(refine=args[0]))
        x = torch.rand(1, 3, 64, 64)
        with torch.no_grad():
            model(x)
        expected = (x - torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)) / torch.tensor(
            [0.229, 0.224, 0.225]
        ).view(1, 3, 1, 1)
        torch.testing.assert_close(seen["encoder"], expected)
        torch.testing.assert_close(seen["refine"][:, -3:], expected)

    def test_builtin_arch_blurs_and_rectifies_like_upstream(self):
        """Upstream blurs the last pixel shuffle and applies ReLU to the merged skip features."""
        torch.manual_seed(0)
        last = _LastPixelShuffleICNR(4, 4, scale=4).eval()
        x = torch.randn(1, 4, 3, 3)
        with torch.no_grad():
            sharp = last.shuf(last.conv(x))
            padded = nn.functional.pad(sharp, (1, 0, 1, 0), mode="replicate")
            expected = (padded[..., :-1, :-1] + padded[..., :-1, 1:] + padded[..., 1:, :-1] + padded[..., 1:, 1:]) / 4
            torch.testing.assert_close(last(x), expected)

        block = _UnetBlockWide(4, 4, 4).eval()
        merged = {}
        block.conv.register_forward_pre_hook(lambda _m, args: merged.update(x=args[0]))
        with torch.no_grad():
            block(torch.randn(1, 4, 3, 3), torch.randn(1, 4, 6, 6))
        self.assertGreaterEqual(float(merged["x"].min()), 0.0)

    def coloured_by(self, answer: tuple[float, float], picture: np.ndarray, **options: object) -> np.ndarray:
        """The picture in CIE Lab, coloured by an official model that answers a and b everywhere."""
        model = nn.Module()
        model._is_official_ddcolor = True
        model.forward = lambda given: torch.tensor(answer).view(1, 2, 1, 1).expand(1, 2, *given.shape[2:])
        weights = self.tmp_dir / "weights.pth"
        weights.write_bytes(b"any")
        rgb = colorize_frame(picture, weights, device="cpu", model=model, **options)
        return cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)

    def test_strength_scales_the_colours_and_borders_and_shadows_stay_neutral(self):
        picture = np.zeros((90, 160), dtype=np.uint8)
        picture[:, 20:140] = 120
        picture[60:, 20:140] = 12
        full, half = self.coloured_by((30.0, 40.0), picture), self.coloured_by((30.0, 40.0), picture, strength=0.5)
        np.testing.assert_allclose(np.median(full[:60, 20:140, 1:], axis=(0, 1)), (30, 40), atol=1)
        np.testing.assert_allclose(np.median(half[:60, 20:140, 1:], axis=(0, 1)), (15, 20), atol=1)
        for coloured in (full, half):
            self.assertLess(float(np.abs(coloured[:, :20, 1:]).max()), 0.5, "the border is no part of the picture")
            self.assertLess(float(np.linalg.norm(coloured[60:, 20:140, 1:], axis=2).max()), 10, "a shadow this dark has little colour")
            np.testing.assert_allclose(coloured[:60, 20:140, 0], full[:60, 20:140, 0], atol=0.5)

    def test_a_text_card_stays_black_and_white(self):
        card = np.full((480, 640), 25, dtype=np.uint8)
        cv2.putText(card, "Driven off their course", (90, 230), cv2.FONT_HERSHEY_DUPLEX, 1.0, 220, 1, cv2.LINE_AA)
        self.assertLess(float(np.abs(self.coloured_by((30.0, 40.0), card)[..., 1:]).max()), 0.5)

    def test_builtin_arch_wins_over_installed_ddcolor_package(self):
        """Upstream's bare DDColor() has another size than the released weights and cannot load them."""
        path = self.tmp_dir / "official.pth"
        path.write_bytes(b"mock")
        state = {"params": {"encoder.arch.norm.weight": torch.zeros(1), "refine_net.0.0.bias": torch.zeros(1)}}
        package = MagicMock()
        with (
            patch("torch.load", return_value=state),
            patch.dict(sys.modules, {"ddcolor": package, "ddcolor.builder": package}),
            patch("scripts.ddcolor_arch.build_official_ddcolor", return_value=nn.Linear(2, 2)) as builtin,
        ):
            loaded = load_model(path, device="cpu", allow_builtin_arch=True)
        self.assertIs(loaded, builtin.return_value)
        package.DDColor.assert_not_called()
        package.build_model.assert_not_called()

    def test_ddcolor_references_stage_does_not_require_comfy(self):
        """Verify REV-MAJ-01: DDColor references stage does not trigger ensure_comfy_available_for_stage."""
        from ai_remaster_gui.server import PipelineApp
        app_inst = PipelineApp.__new__(PipelineApp)
        app_inst.settings = {
            "global": {"source": "fake_input.mp4", "colorize": "true", "commercial_model_guard": "false"},
            "cloud": {},
            "references": {"method": "ddcolor", "manifest": "shots.csv"},
        }
        app_inst.quitting = False
        app_inst.colorize_enabled = lambda: True
        app_inst.upscale_enabled = lambda: False
        app_inst.cleanup_enabled = lambda: False
        app_inst.stabilize_enabled = lambda: False
        app_inst.detail_enabled = lambda: False
        app_inst.preprocessing_problem = lambda _: ""
        app_inst.missing_step = lambda *_: ""
        app_inst.ensure_pipeline_source = lambda: None
        app_inst.lock = MagicMock()
        app_inst.process = None
        app_inst.stage_stamp = MagicMock(return_value="")
        app_inst.command_for = MagicMock(return_value=["echo", "done"])
        app_inst.log = []

        with (
            patch("ai_remaster_gui.server.ensure_comfy_available_for_stage") as mock_ensure,
            patch("subprocess.Popen") as mock_popen,
        ):
            mock_proc = MagicMock()
            mock_proc.poll.return_value = 0
            mock_popen.return_value = mock_proc

            # 1. ddcolor method does NOT require comfy
            app_inst.run_stage("references")
            mock_ensure.assert_not_called()

            # 2. qwen method DOES require comfy
            app_inst.settings["references"]["method"] = "qwen"
            mock_ensure.return_value = (True, "")
            app_inst.run_stage("references")
            self.assertTrue(mock_ensure.called)

    # --------------------------------------------------------------------------
    # 5. Manifest Processing and Header Comment Preservation
    # --------------------------------------------------------------------------

    def test_manifest_processing_preserves_comments_and_updates_color_reference(self):
        # 1. Create source still images
        shot1_path = self.tmp_dir / "shot_001.png"
        shot2_path = self.tmp_dir / "shot_002.png"
        shot3_path = self.tmp_dir / "shot_003.png"
        _, arr1 = self._create_test_image(32, 32)
        Image.fromarray(arr1).save(shot1_path)
        Image.fromarray(arr1).save(shot2_path)
        Image.fromarray(arr1).save(shot3_path)

        # 2. Write CSV manifest with leading '#' comments
        manifest_path = self.tmp_dir / "references_manifest.csv"
        manifest_lines = [
            "# AI Remaster Pipeline Shot References Manifest\n",
            "# Source Video: test_archive_1928.mp4\n",
            "# Generated by shots detector stage\n",
            "index,shot_id,source_reference,reference,enabled\n",
            f"0,shot_1,{shot1_path.name},{shot1_path.name},true\n",
            f"1,shot_2,{shot2_path.name},{shot2_path.name},true\n",
            f"2,shot_3,{shot3_path.name},{shot3_path.name},false\n",
        ]
        manifest_path.write_text("".join(manifest_lines), encoding="utf-8")

        # 3. Process manifest in dry-run mode
        out_root = self.tmp_dir / "colorized_stills"
        out_manifest = self.tmp_dir / "updated_manifest.csv"

        # Mock resolve_path to locate shot stills in tmp_dir
        with patch("scripts.ddcolor_reference.resolve_path", side_effect=lambda p: (self.tmp_dir / p) if not Path(p).is_absolute() else Path(p)):
            count = process_manifest(
                manifest_path=manifest_path,
                output_manifest_path=out_manifest,
                output_root=out_root,
                model_path=Path("dummy.pth"),
                device="cpu",
                dry_run=True,
                seed=42,
            )

        self.assertEqual(count, 2, "Only enabled shots (shot_1, shot_2) should be processed")

        # 4. Verify output files created
        self.assertTrue((out_root / shot1_path.name).is_file())
        self.assertTrue((out_root / shot2_path.name).is_file())
        self.assertFalse((out_root / shot3_path.name).is_file(), "Disabled shot_3 must not be colorized")

        # 5. Verify manifest content and comment preservation
        self.assertTrue(out_manifest.is_file())
        raw_manifest_text = out_manifest.read_text(encoding="utf-8")
        self.assertTrue(raw_manifest_text.startswith("# AI Remaster Pipeline Shot References Manifest"))
        self.assertIn("# Source Video: test_archive_1928.mp4", raw_manifest_text)
        self.assertIn("# Generated by shots detector stage", raw_manifest_text)

        comments, fieldnames, rows = read_manifest_lines(out_manifest)
        self.assertEqual(len(comments), 3)
        self.assertIn("color_reference", fieldnames)
        self.assertEqual(len(rows), 3)

        # Check color_reference column values
        self.assertIn(shot1_path.name, rows[0]["color_reference"])
        self.assertIn(shot2_path.name, rows[1]["color_reference"])
        self.assertEqual(rows[2].get("color_reference", ""), "", "Disabled shot must not have color_reference")

    def test_manifest_limit_parameter(self):
        shot1 = self.tmp_dir / "limit_1.png"
        shot2 = self.tmp_dir / "limit_2.png"
        _, arr = self._create_test_image(16, 16)
        Image.fromarray(arr).save(shot1)
        Image.fromarray(arr).save(shot2)

        manifest = self.tmp_dir / "limit_manifest.csv"
        manifest.write_text(
            f"index,source_reference,reference,enabled\n0,{shot1.name},{shot1.name},true\n1,{shot2.name},{shot2.name},true\n",
            encoding="utf-8",
        )

        out_root = self.tmp_dir / "limit_out"
        with patch("scripts.ddcolor_reference.resolve_path", side_effect=lambda p: (self.tmp_dir / p) if not Path(p).is_absolute() else Path(p)):
            count = process_manifest(
                manifest_path=manifest,
                output_manifest_path=None,
                output_root=out_root,
                model_path=Path("dummy.pth"),
                dry_run=True,
                limit=1,
            )
        self.assertEqual(count, 1)

    # --------------------------------------------------------------------------
    # 6. Acceptance Gate Verification
    # --------------------------------------------------------------------------

    def test_acceptance_gate_dry_run_reference_pass_commercial_models(self):
        """Acceptance Gate: dry-run commercial reference pass succeeds with DDColor and audited Qwen-2511."""
        settings = base_settings()
        settings["global"]["commercial_model_guard"] = "true"
        settings["global"]["non_commercial_benchmark_override"] = "false"

        # DDColor in references succeeds
        self.assertEqual(stage_issue(settings, "references", model_override="ddcolor"), "")
        dec_ddcolor = evaluate_component("ddcolor")
        self.assertTrue(dec_ddcolor.allowed)
        self.assertEqual(dec_ddcolor.license, "Apache-2.0")

        # Qwen-2511 in references succeeds when audited
        settings["global"]["qwen_2511_audited"] = "true"
        self.assertEqual(stage_issue(settings, "references", model_override="qwen"), "")
        dec_qwen = evaluate_component("qwen-image-edit-2511", conditional_attestations={"qwen_2511_audited": True})
        self.assertTrue(dec_qwen.allowed)

    def test_acceptance_gate_reference_pass_fails_cleanly_on_non_commercial_models(self):
        """Acceptance Gate: reference pass fails cleanly when any NC model is selected."""
        settings = base_settings()
        settings["global"]["commercial_model_guard"] = "true"

        # 1. Qwen-Image-2.1 (research-only)
        issue = stage_issue(settings, "references", model_override="qwen21")
        self.assertTrue(issue)
        self.assertIn("Qwen-Image-2.1 has a research-only licence", issue)
        with self.assertRaises(CommercialPolicyError):
            enforce_component("qwen21")

        # 2. ColorMNet / CMNET2 (CC BY-NC-SA)
        for nc_col in ("colormnet", "cmnet2", "both"):
            issue = stage_issue(settings, "colour", model_override=nc_col)
            self.assertTrue(issue)
            self.assertIn("non-commercial", issue)
            with self.assertRaises(CommercialPolicyError):
                enforce_component(nc_col)

        # 3. ProPainter (NTU S-Lab License 1.0)
        issue = stage_issue(settings, "dust", model_override="propainter")
        self.assertTrue(issue)
        self.assertIn("ProPainter is non-commercial", issue)
        with self.assertRaises(CommercialPolicyError):
            enforce_component("propainter")

        # 4. MiniMax H3 (territorial / non-commercial restrictions)
        issue = stage_issue(settings, "outpaint", model_override="h3")
        self.assertTrue(issue)
        self.assertIn("MiniMax H3", issue)
        with self.assertRaises(CommercialPolicyError):
            enforce_component("h3")

        # 5. SAM 3.1 (non-commercial research)
        dec_sam = evaluate_component("sam3.1")
        self.assertFalse(dec_sam.allowed)
        self.assertEqual(dec_sam.status, "hard_blocked")
        with self.assertRaises(CommercialPolicyError):
            enforce_component("sam3.1")

    def test_colorize_reference_shot_dry_run(self) -> None:
        """Verify programmatic colorize_reference_shot function in dry_run mode."""
        src_path, orig_arr = self._create_test_image(width=64, height=64)
        out_path = self.tmp_dir / "colorized_out.png"

        res = colorize_reference_shot(
            source_path=src_path,
            output_path=out_path,
            dry_run=True,
            seed=42,
        )

        self.assertEqual(res, out_path.resolve())
        self.assertTrue(out_path.is_file())

        with Image.open(out_path) as im:
            out_arr = np.asarray(im)
        self.assertEqual(out_arr.shape, (64, 64, 3))

        # Check luminance preservation in Lab space (bounded within gamut quantization atol=10)
        src_lab = cv2.cvtColor(orig_arr, cv2.COLOR_RGB2LAB)
        out_lab = cv2.cvtColor(out_arr, cv2.COLOR_RGB2LAB)
        np.testing.assert_allclose(src_lab[:, :, 0], out_lab[:, :, 0], atol=10)
        self.assertLess(float(np.mean(np.abs(src_lab[:, :, 0].astype(float) - out_lab[:, :, 0].astype(float)))), 1.5)

    def test_main_enforces_commercial_policy_fail_closed(self) -> None:
        """Verify main() evaluates commercial policy prior to inference and fails closed."""
        src_path, _ = self._create_test_image(width=32, height=32)
        out_path = self.tmp_dir / "blocked_out.png"

        from ai_remaster_gui.commercial_policy import PolicyDecision

        blocked_decision = PolicyDecision(
            allowed=False,
            status="hard_blocked",
            license="Disallowed-Licence",
            reason="Blocked by test policy",
        )

        with patch("scripts.ddcolor_reference.evaluate_component", return_value=blocked_decision):
            with patch.object(
                sys,
                "argv",
                ["ddcolor_reference.py", "--input-image", str(src_path), "--output", str(out_path), "--dry-run"],
            ):
                with self.assertRaises(CommercialPolicyError) as ctx:
                    ddcolor_script.main()
                self.assertIn("Blocked by test policy", str(ctx.exception))

    def test_colorize_reference_shot_enforce_policy_fail_closed(self) -> None:
        """Verify colorize_reference_shot with enforce_policy=True fails closed on blocked model."""
        src_path, _ = self._create_test_image(width=32, height=32)
        out_path = self.tmp_dir / "blocked_shot.png"

        from ai_remaster_gui.commercial_policy import PolicyDecision

        blocked_decision = PolicyDecision(
            allowed=False,
            status="hard_blocked",
            license="Disallowed-Licence",
            reason="Commercial Model Guard test rejection",
        )

        with patch("scripts.ddcolor_reference.evaluate_component", return_value=blocked_decision):
            with self.assertRaises(CommercialPolicyError) as ctx:
                colorize_reference_shot(
                    source_path=src_path,
                    output_path=out_path,
                    dry_run=True,
                    enforce_policy=True,
                )
            self.assertIn("Commercial Model Guard test rejection", str(ctx.exception))

    def test_main_compliance_reporting_dynamic_decision(self) -> None:
        """Verify compliance reporting populates status, license, sha256, reason dynamically."""
        src_path, _ = self._create_test_image(width=32, height=32)
        out_path = self.tmp_dir / "comp_still.png"
        comp_dir = self.tmp_dir / "comp_report"

        with patch.object(
            sys,
            "argv",
            [
                "ddcolor_reference.py",
                "--input-image", str(src_path),
                "--output", str(out_path),
                "--dry-run",
                "--compliance-output-dir", str(comp_dir),
                "--seed", "99",
            ],
        ):
            ret = ddcolor_script.main()
            self.assertEqual(ret, 0)

        report_file = comp_dir / "compliance_report.json"
        self.assertTrue(report_file.is_file())
        data = json.loads(report_file.read_text(encoding="utf-8"))
        self.assertEqual(len(data["runs"]), 1)
        run = data["runs"][0]
        self.assertEqual(run["stage"], "references")
        self.assertEqual(len(run["models"]), 1)
        model = run["models"][0]
        self.assertEqual(model["model_id"], "ddcolor")
        self.assertEqual(model["status"], "allowed_osi")
        self.assertEqual(model["license"], "Apache-2.0")
        self.assertIn("DDColor", model["reason"])


class StillsCase(unittest.TestCase):

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.dir = Path(folder.name).resolve()
        self.grey, self.colour = self.dir / "outpainted_references", self.dir / "outpainted_references_color"
        for name, value in {
            "GREY_STILLS_ROOT": self.grey, "DEFAULT_OUTPUT_ROOT": self.colour, "EDITED_STILLS_ROOT": self.dir / "edits",
        }.items():
            patcher = patch.object(ddcolor_script, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def still(self, path: Path, value: int) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.full((16, 24, 3), value, dtype=np.uint8)).save(path)
        return path

    def shot_list(self, film: str, *rows: dict[str, object]) -> Path:
        path = self.dir / f"{film}.csv"
        fields = ["enabled", "start_frame", "end_frame", "selected_frame", "source_reference", "color_reference", "prompt", "additional_references"]
        write_manifest_lines(path, ["# source_video=x.mkv\n"], fields, [{"enabled": "true", **{key: str(value) for key, value in row.items()}} for row in rows])
        return path

    def colour_stills(self, manifest: Path, **options: object) -> list[dict[str, str]]:
        options = {"output_root": self.colour, **options}
        process_manifest(manifest, None, model_path=Path("none.pth"), dry_run=True, **options)
        return read_manifest_lines(manifest)[2]

    def row(self, film: str, name: str, color: Path, value: int = 90) -> dict[str, object]:
        return {"start_frame": 0, "end_frame": 9, "selected_frame": 4, "source_reference": self.still(self.grey / film / name, value), "color_reference": color}


class StillOwnershipTests(StillsCase):
    """A coloured still that belongs to another shot, another film or the user is never written over."""

    def test_a_still_of_another_film_or_shot_is_used_but_never_written(self) -> None:
        for owner in ("first", "second"):
            with self.subTest(owner=owner):
                theirs = self.colour / owner / "cut_0003_c.png"
                self.colour_stills(self.shot_list("first", self.row(owner, "cut_0003_c.png", theirs)))
                before = theirs.read_bytes()
                own = self.colour / "second" / "cut_0000_a.png"
                own.unlink(missing_ok=True)
                manifest = self.shot_list("second", self.row("second", "cut_0000_a.png", theirs, value=140))
                self.assertEqual(self.colour_stills(manifest)[0]["color_reference"], str(theirs))
                self.assertFalse(own.exists())
                for run in range(2):  # asked for, and asked for again
                    self.assertEqual(self.colour_stills(manifest, force=True)[0]["color_reference"], str(own))
                    self.assertTrue(own.is_file())
                self.assertEqual(theirs.read_bytes(), before)

    def test_a_missing_still_is_made_in_the_folder_of_its_own_film(self) -> None:
        manifest = self.shot_list("second", self.row("second", "cut_0000_a.png", self.colour / "first" / "cut_0003_c.png"))
        own = self.colour / "second" / "cut_0000_a.png"
        self.assertEqual(self.colour_stills(manifest)[0]["color_reference"], str(own))
        self.assertTrue(own.is_file())
        self.assertFalse((self.colour / "first").exists())

    def test_stills_made_or_edited_by_hand_stay(self) -> None:
        for path in (self.colour / "film" / "cut_0000_a.png", self.dir / "edits" / "film" / "shot_0000" / "edit_1.png"):
            with self.subTest(path=path.name):
                before = self.still(path, 77).read_bytes()
                rows = self.colour_stills(self.shot_list("film", self.row("film", "cut_0000_a.png", path)))
                self.assertEqual((rows[0]["color_reference"], path.read_bytes()), (str(path), before))

    def test_a_picture_chosen_by_the_user_stays_when_the_grey_still_changes(self) -> None:
        manifest = self.shot_list("film", self.row("film", "cut_0000_a.png", ""))
        self.colour_stills(manifest)
        chosen = self.still(self.dir / "chosen.png", 200)
        with patch.object(references, "browse_path", return_value=str(chosen)), patch.object(references.state, "APP", MagicMock()):
            references.install_custom_color_reference(str(manifest), 0)
        self.still(self.grey / "film" / "cut_0000_a.png", 30)
        self.assertEqual(Path(self.colour_stills(manifest)[0]["color_reference"]).read_bytes(), chosen.read_bytes())

    def test_edits_made_during_the_run_are_kept(self) -> None:
        manifest = self.shot_list("film", self.row("film", "cut_0000_a.png", ""), {**self.row("film", "cut_0001_b.png", ""), "start_frame": 9, "end_frame": 20})
        colour = ddcolor_script.colorize_frame

        def edit_meanwhile(*args: object, **kwargs: object) -> np.ndarray:
            comments, fields, rows = read_manifest_lines(manifest)
            rows[-1]["prompt"] = "typed meanwhile"
            write_manifest_lines(manifest, comments, fields, rows[-1:])  # and the first shot removed
            return colour(*args, **kwargs)

        with patch.object(ddcolor_script, "colorize_frame", edit_meanwhile):
            rows = self.colour_stills(manifest)
        self.assertEqual([row["prompt"] for row in rows], ["typed meanwhile"])
        self.assertEqual(rows[0]["color_reference"], str(self.colour / "film" / "cut_0001_b.png"))

    def test_shots_held_back_for_review_are_named_at_the_end(self) -> None:
        manifest = self.shot_list("film", self.row("film", "cut_0000_a.png", ""), {**self.row("film", "cut_0001_b.png", ""), "start_frame": 9, "end_frame": 20})

        def resolve(rows: list[dict[str, str]], index: int, **_: object) -> SimpleNamespace:
            return SimpleNamespace(needs_review=index == 1, review_reasons=["colour not approved"], color_bible_version="v", retrieved_ref_ids=[])

        log = io.StringIO()
        with patch("ai_remaster_gui.semantic_matching.ColorBibleMatcher.resolve_references", resolve), redirect_stdout(log):
            rows = self.colour_stills(manifest, film_id="film", color_bible_db=self.dir / "bible.db")
        self.assertIn("Not coloured, waiting for your review: shot 2.", log.getvalue())
        self.assertEqual([(row.get("qc_status") or "", bool(row["color_reference"])) for row in rows], [("", True), ("needs_review", False)])


class FurtherStillsTests(StillsCase):
    """A shot that moves on to other parts of the scene gets more stills, and stills of one place agree."""

    FPS, HEIGHT, WIDTH, PAN = 8, 120, 200, 32

    def setUp(self) -> None:
        super().setUp()
        rng = np.random.default_rng(3)
        scene = cv2.resize(rng.integers(40, 215, (15, 60), dtype=np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC)
        self.pan = [scene[:, 8 * frame : 8 * frame + self.WIDTH].copy() for frame in range(self.PAN)]
        self.video = self.dir / "film.avi"
        writer = cv2.VideoWriter(str(self.video), cv2.VideoWriter_fourcc(*"FFV1"), self.FPS, (self.WIDTH, self.HEIGHT))
        for picture in [*self.pan, *[scene[:, : self.WIDTH]] * self.PAN]:
            writer.write(cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR))
        writer.release()

    def shot(self, number: int, **columns: object) -> dict[str, object]:
        """The first shot pans across the scene, the second one stands still."""
        start = number * self.PAN
        source = self.grey / "film" / f"cut_{number:04d}_first.png"
        source.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.pan[16] if number == 0 else self.pan[0]).convert("RGB").save(source)
        return {
            "start_frame": start, "end_frame": start + self.PAN, "selected_frame": start + 16, "source_reference": source,
            "color_reference": self.colour / "film" / source.name, **columns,
        }

    def shot_list(self, film: str, *rows: dict[str, object]) -> Path:
        path = super().shot_list(film, *rows)
        path.write_text(path.read_text(encoding="utf-8").replace("x.mkv", str(self.video)), encoding="utf-8")
        return path

    def test_only_shots_that_show_more_than_their_first_still_get_others(self) -> None:
        rows = self.colour_stills(self.shot_list("film", self.shot(0), self.shot(1), self.shot(0, enabled="false")))
        items = [reference_items(row) for row in rows]
        self.assertEqual([len(item) for item in items], [len(items[0]), 1, 1])
        frames = [int(item["selected_frame"]) for item in items[0]]
        self.assertEqual(frames, sorted(frames, key=lambda frame: abs(frame - 16)))  # colours are handed on in this order
        frames.sort()
        # The pan shows a third of a new picture every nine frames.
        self.assertEqual(len(frames), 3)
        np.testing.assert_allclose(frames, [7, 16, 25], atol=2)
        for item in items[0]:
            self.assertTrue(Path(item["color_reference"]).is_file())
            grey = cv2.imread(item["source_reference"], cv2.IMREAD_GRAYSCALE)
            np.testing.assert_allclose(grey, self.pan[int(item["selected_frame"])], atol=2)

    def test_what_was_hidden_once_does_not_count_as_shown_later(self) -> None:
        flow = further_stills.ShotFlow(48, 96, cv2.DISOPTICAL_FLOW_PRESET_FAST, 1.0, None)
        still, moved = np.zeros((48, 96, 2), np.float32), np.zeros((48, 96, 2), np.float32)
        moved[12:36, 30:66] = 9
        shown = further_stills._still_shown(flow, np.ones((48, 96), np.float32), still, moved)  # the way there and back disagree in the middle
        shown = further_stills._still_shown(flow, shown, still, still)
        self.assertLess(shown[14:34, 32:64].max(), 0.01)
        self.assertGreater(shown[:10].min(), 0.99)

    def test_what_the_user_decided_about_the_stills_of_a_shot_stays(self) -> None:
        manifest = self.shot_list("film", self.shot(0))
        rows = self.colour_stills(manifest)
        self.assertGreater(len(reference_items(rows[0])), 2)
        comments, fields, rows = read_manifest_lines(manifest)
        while len(reference_items(rows[0])) > 1:
            remove_reference_item(rows[0], 1)
        write_manifest_lines(manifest, comments, fields, rows)
        self.assertEqual(len(reference_items(self.colour_stills(manifest)[0])), 1)

        own = {"selected_frame": "9", "source_reference": str(self.still(self.grey / "film" / "own.png", 90)), "color_reference": "", "prompt": ""}
        rows = self.colour_stills(self.shot_list("film", self.shot(0, additional_references=json.dumps([own]))))
        self.assertEqual([item["selected_frame"] for item in reference_items(rows[0])], ["16", "9"])
        rows = self.colour_stills(self.shot_list("film", self.shot(0)), further_stills=False)
        self.assertEqual(len(reference_items(rows[0])), 1)

    def test_a_very_long_pan_gets_a_limited_number_of_stills(self) -> None:
        with patch.object(further_stills, "MAX_STILLS", 2), patch.object(further_stills, "WINDOW", 5):
            frames = further_stills.frames_for_further_stills(self.video, 0, self.PAN, 0, self.FPS, self.HEIGHT, self.WIDTH)
        self.assertEqual(len(frames), 1)
        with patch.object(further_stills, "WINDOW", 5):  # read in small pieces, forwards and backwards
            forwards = further_stills.frames_for_further_stills(self.video, 0, self.PAN, 0, self.FPS, self.HEIGHT, self.WIDTH)
            backwards = further_stills.frames_for_further_stills(self.video, 0, self.PAN, 31, self.FPS, self.HEIGHT, self.WIDTH)
        np.testing.assert_allclose(forwards, [9, 18, 27], atol=2)
        np.testing.assert_allclose(backwards, [22, 13, 4], atol=2)

    def test_a_run_that_was_stopped_before_the_stills_were_matched_is_made_up_for(self) -> None:
        manifest = self.shot_list("film", self.shot(0), self.shot(1))
        options = {"output_root": self.colour, "model_path": Path("none.pth"), "further_stills": False}
        calls: list[int] = []

        def grey(image: np.ndarray, **_: object) -> np.ndarray:
            calls.append(1)
            return image

        with patch.object(ddcolor_script, "load_model"), patch.object(ddcolor_script, "colorize_frame", grey), redirect_stdout(io.StringIO()):
            with patch("scripts.match_stills.match_new_stills", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                process_manifest(manifest, None, **options)
            process_manifest(manifest, None, **options)
            self.assertEqual(len(calls), 4)
            process_manifest(manifest, None, **options)
            self.assertEqual(len(calls), 4)

    def test_stills_of_one_place_get_the_same_colours_and_stay_that_way(self) -> None:
        tints = iter([(24, 12), (-22, 18), (4, -26), (-25, 25), (18, -20), (12, 24)])

        def tinted(image: np.ndarray, **_: object) -> np.ndarray:
            return apply_strict_l_lock(image[..., 0], np.full((*image.shape[:2], 2), next(tints), np.float32))

        def hues(rows: list[dict[str, str]]) -> list[np.ndarray]:
            stills = [cv2.imread(item["color_reference"]).astype(np.float32) / 255 for row in rows for item in reference_items(row)]
            return [np.median(cv2.cvtColor(still, cv2.COLOR_BGR2Lab)[..., 1:], axis=(0, 1)) for still in stills]

        manifest = self.shot_list("film", self.shot(0), self.shot(1))
        options = {"output_root": self.colour, "model_path": Path("none.pth"), "further_stills": False}
        with patch.object(ddcolor_script, "load_model"), patch.object(ddcolor_script, "colorize_frame", tinted), redirect_stdout(io.StringIO()):
            process_manifest(manifest, None, **options)
            first, second = hues(read_manifest_lines(manifest)[2])
            self.assertLess(np.linalg.norm(first - (24, 12)), 4)
            self.assertLess(np.linalg.norm(second - first), 4)

            files = {path: path.read_bytes() for path in self.colour.rglob("*") if path.is_file()}
            process_manifest(manifest, None, **options)
            self.assertEqual({path: path.read_bytes() for path in self.colour.rglob("*") if path.is_file()}, files)

            process_manifest(manifest, None, **options, force=True, row_index=1)  # one still again: it follows as well
            self.assertLess(np.linalg.norm(hues(read_manifest_lines(manifest)[2])[1] - first), 4)
            process_manifest(manifest, None, **options, force=True, row_index=1, match_stills=False)
            self.assertLess(np.linalg.norm(hues(read_manifest_lines(manifest)[2])[1] - (-25, 25)), 4)


if __name__ == "__main__":
    unittest.main()
