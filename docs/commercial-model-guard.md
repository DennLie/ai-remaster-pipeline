# Commercial model guard

The [model licence audit](model-license-audit.md) and its
[machine-readable inventory](model-license-inventory.json) describe the
primary-source evidence and unresolved model-chain issues.

The **Commercial model guard** (**Use only AI models that are allowed for
commercial use** on the **Settings** tab) enables a
conservative *model selection* preflight for GUI and HTTP-launched workflows.
It is **ON by default (`True`)** as of Phase 1 to guarantee out-of-the-box
compliance safety. Any selected generative backend without an audited,
commercially cleared complete model bundle is blocked rather than assumed safe.

### Non-commercial benchmark override

For non-commercial research, evaluation, and comparative benchmarking where
restricted models (e.g. ProPainter, Qwen research models, ColorMNet) must be executed,
the guard can be bypassed via:
- Setting `non_commercial_benchmark_override: "true"` in project settings.
- Explicitly passing `--allow-non-commercial-benchmark` (or `--guard-mode benchmark_override`)
  in CLI tools (`scripts/compliance_report.py`, `scripts/ddcolor_reference.py`).
- Setting `commercial_model_guard: "false"` in settings or CLI.

When the benchmark override is active, execution proceeds without blocking, but generated
compliance reports permanently record `guard_mode: "benchmark_override"` and flag the
run as non-compliant (`is_commercial_compliant: false`, `overall_commercial_compliant: false`).

**Not a licence certification or grant.** Commercial clearance of the
application, any film footage, training data, exact model checkpoint,
quantized derivative, LoRA, ComfyUI custom node, FFmpeg build, dependency
and cloud provider must be assessed separately. Direct CLI execution of
`scripts/*.py` bypasses this GUI guard unless explicitly invoked with compliance
reporting enabled. Existing outputs are not audited.

## Backend decisions

| Stage / backend | Strict guard result | Rationale |
| --- | --- | --- |
| DDColor (reference generation) | Allowed (OSI) | Apache-2.0 upstream code and checkpoints, OSI-compliant |
| DINOv2 small (like things get one colour in all stills) | Allowed (OSI) | Apache-2.0 code and checkpoint, one reviewed file |
| DeVignette only | Not blocked | No generative model; toolchain still needs review |
| ProPainter / AI DeScratch | Blocked | NTU S-Lab License 1.0, non-commercial |
| LTX Dearchive | Blocked until confirmed | LTX 2.3, see below. The licence link of its LoRA is dead; ask the author before you confirm it |
| LTX outpainting (2.3/2.5) | Blocked until confirmed | Revenue limit, LoRA and text encoder, see below |
| MiniMax H3 | Blocked | Territorial and model-use restrictions |
| Wan VACE 2.1 | Pending audit, blocked | Base weights may be Apache-2.0; exact GGUF, LoRA and nodes require verification |
| Qwen-Image-2.1 | Blocked | Research-only |
| Qwen-Image-Edit-2511 | Blocked until confirmed (`qwen_2511_audited`) | Check exact quantized weights, Lightning LoRA, VAE and node chain |
| OpenAI image/colour | Blocked | API governed by separate service terms |
| ColorMNet / CMNET2 / both | Blocked | ColorMNet CC BY-NC-SA; `both` invokes ColorMNet |
| Deep Exemplar | Pending audit, blocked | MIT code does not automatically license every checkpoint/dependency |
| LTX Colorizer | Blocked until confirmed | LTX 2.3: revenue limit, LoRA and text encoder, see below |
| OSI Masked LAB (video colorization) | Allowed (OSI) | Apache-2.0 / OpenCV DIS Optical Flow + native He et al. Guided Filter + SAM 2.1 Apache-2.0 masks, 100% OSI commercial-cleared |
| Shot mask segmenters (`sam21`, `samurai`, `edgetam`, `cutie`, `grounded_sam2`, `rf_detr_seg`) | Allowed (OSI) | Apache-2.0 / MIT video segmentation and matting backends writing compressed `.masks.npz` |
| VideoMaMa (`videomama`) | Blocked | Code is CC BY-NC 4.0; checkpoints under the Stability AI Community License |
| Shot mask segmenters (`sam3`, `sam31`) | Blocked | Meta SAM License — non-commercial / benchmark-only unless guard override is explicitly active |
| Keyframe still segmenters (`evf_sam2`, `florence2`, `birefnet`, `oneformer`, `grounding_dino`, `rf_detr_seg`, `sam21_image`) | Allowed (OSI) | Apache-2.0 / MIT still-image segmentation models generating binary masks and JSON sidecars |
| Mask2Former (`mask2former`) | Blocked | Code is MIT, but every published checkpoint is CC BY-NC 4.0 |
| Keyframe still segmenters (`sam3_image`, `sam31_image`) | Blocked | Meta SAM License — non-commercial / benchmark-only unless guard override is explicitly active |
| Own sound file (Create Audio Track) | Allowed | No model is involved. The rights to the sound are the user's own matter |
| Stable Audio Open / MMAudio | Pending audit, blocked | Weight and dependency terms need review |
| FlashVSR / SeedVR2 upscale | Allowed (OSI) | Apache-2.0 weights; only the model files listed in the registry. The guard checks the selected model name, not the file content on disk |
| LTX 2.5 Pixel Spatial upscale | Blocked until confirmed | Revenue limit, LoRA and text encoder, see below |
| LTX 2.5 CQ Enhancer | Blocked | Its LoRA declares no licence. No box in Settings opens it |
| Stabilization / detail enhancement / shot detection / recomposition | Not blocked | No AI checkpoint selected; other obligations remain |
| Single scenes | Each restoration step of each scene is checked like the same step of the film | A blocked method stays blocked for a single scene |

The LTX backends, except the CQ Enhancer, open when Settings confirm company revenue below USD 10 million
(`company_revenue_under_10m_usd`), the IC-LoRA audit (`ic_lora_audited`) and the Gemma encoder audit
(`gemma_encoder_audited`). These are the user's own statements; the guard does not verify them.

| Box | What to check |
| --- | --- |
| Company revenue | Annual revenues of your company **and** its affiliated companies together, below USD 10 million |
| LTX IC-LoRA audited | The licence of each LoRA you use. The Dearchive LoRA links to a licence that does not exist |
| Gemma encoder audited | **LTX 2.3** (outpainting Oumoumad and official, Dearchive, LTX Colorizer): Gemma 3 under Google's Gemma Terms of Use. **LTX 2.5** (outpainting, upscaling): Gemma 4 under Apache-2.0; the file is also under the LTX-2.x licence |

LTX 2.3 is under the [LTX-2 Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) (January 5, 2026),
LTX 2.5 under the [LTX-2.x Community License](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x)
(August 11, 2026, amended November 11, 2026). Two duties stay with you whatever the guard says:

- The film must say expressly that it contains machine generated content. The default notice in `output/compliance_report.json`
  does; a `disclosure_notice` of your own has to say it too.
- Lightricks' [Acceptable Use Policy](https://static.lightricks.com/legal/ltx-acceptable-use-policy.pdf) bars graphic violence
  and sex scenes and names no exception for old films.

Google's page with the Gemma terms could not be opened for the audit; they were read in a third-party copy and still need
confirming at the source. Details, file hashes and sources: [model licence audit](model-license-audit.md#third-evidence-pass-2026-12-24-ltx-and-its-gemma-text-encoders).

DDColor is cleared under Apache-2.0 as an OSI-compliant reference still colorizer.
OSI Masked LAB is cleared under Apache-2.0 as an OSI-compliant video colorizer.
FlashVSR and SeedVR2 are cleared under Apache-2.0 for upscaling.
Other generative backends remain subject to audit and clearance before being allowed
under strict guard mode.

## Enforcement points

- Whole-pipeline preflight before the background queue starts, including stages
  whose results might otherwise be reused.
- Individual stage run, outpaint-chunk regeneration, manual reference
  regeneration/edit previews, guide generation/editing and upscale preview.
- The setting is saved per project; projects default to guard ON (`commercial_model_guard: "true"`).
- Intermediate outputs created before guard activation are neither deleted nor
  retroactively cleared.

## Sources to re-check against pinned model revisions

- [ARP model inventory](installer-model-sources.md)
- [DDColor](https://github.com/piddnad/DDColor)
- [ProPainter](https://github.com/sczhou/ProPainter)
- [ColorMNet licences](https://github.com/yyang181/colormnet/blob/main/LICENSES)
- [CMNET2](https://github.com/dan64/cmnet2)
- [Qwen-Image-2.1](https://huggingface.co/Qwen/Qwen-Image-2.1)
- [Wan 2.1 VACE](https://github.com/Wan-Video/Wan2.1)
- [LTX-2 Community License (LTX 2.3)](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2) and [LTX-2.x Community License (LTX 2.5)](https://github.com/Lightricks/LTX-2/blob/main/LICENSE-2_x)
- [Gemma Terms of Use](https://ai.google.dev/gemma/terms) (Gemma 3)
- [Deep Exemplar](https://github.com/zhangmozhe/Deep-Exemplar-based-Video-Colorization)
