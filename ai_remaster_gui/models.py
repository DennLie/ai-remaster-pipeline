from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .config import OUTPAINT_PROMPT, REFERENCE_PROMPT, REFERENCE_PROMPT_SUFFIX

SHOT_STAGE_KEYS = {"shots"}
COLORIZE_STAGE_KEYS = {"references", "colour"}

CLEANUP_PROMPT = (
    "A modern, high-resolution video shot in vivid color, sharp detail, clean tonality, "
    "and contemporary cinematography."
)
CLEANUP_NEGATIVE_PROMPT = "monochrome"

LTX25_UPSCALE_PROMPT = (
    "A modern high-resolution live-action video, professionally photographed with a contemporary "
    "cinema camera and a sharp modern lens. Re-render the scene with crisp natural facial features, "
    "realistic skin texture, finely resolved hair and fabric, clean optical detail, rich micro-contrast, "
    "controlled highlights, natural depth, and stable coherent motion. Preserve the original people, "
    "action, composition, timing, clothing, objects, location, lighting intent, and camera movement."
)
LTX25_UPSCALE_NEGATIVE_PROMPT = (
    "soft focus, blurry, smeared detail, waxy faces, plastic skin, painterly, illustration, cartoon, "
    "video game, CGI, oversharpened, halos, ringing, warped faces, changed identity, changed clothing, "
    "changed objects, altered composition, duplicate limbs, temporal inconsistency, flicker, invented "
    "text, compression artifacts, film damage, dust, scratches"
)

OPENAI_COLOUR_PROMPT = (
    "Enhance and colourise the first image while preserving its exact composition, camera framing, "
    "geometry, identities, faces, hands, poses, objects, fine texture, film grain and luminance. "
    "Use its existing colour as evidence rather than removing it. Make the colour vivid, natural, "
    "period-appropriate and consistent with the supplied shot references. Do not add, remove, move, "
    "redesign or sharpen objects. Output one edited version of the first image only."
)


EXPERIMENTAL_DUST_DETECTORS = {
    "experimental_e2": {
        "name": "experimental_e2",
        "label": "Experimental E2 · Scene-vs-Film (Experimental)",
        "preset": "experimental_e2_research",
        "opt_in_field": "research_confirmed",
        "default_promoted": False,
        "three_state": True,
    },
}


@dataclass(frozen=True)
class Stage:
    key: str
    title: str
    description: str
    folders: tuple[str, ...]
    fields: tuple[tuple[str, str, str, str], ...]
    required: tuple[str, ...]


STAGES = (
    Stage(
        "denoise",
        "Remove Noise",
        "Compare classical spatial and temporal noise reduction methods before film cleanup. Optional; preserve the original for A/B comparison.",
        ("intermediate/denoised",),
        (
            ("method", "Denoising algorithm", "select:off|motion|hqdn3d|nlmeans|bm3d", "motion"),
            ("preset", "Intensity (method-specific)", "select:gentle|balanced|strong", "balanced"),
        ),
        (),
    ),
    Stage(
        "deflicker",
        "Light Deflicker",
        "Compare model-free brightness correction after Remove Noise and before Clean Up. Experimental; inspect intentional lighting, cuts and fades.",
        ("intermediate/deflickered",),
        (
            ("method", "Deflicker algorithm", "select:off|motion|arp|ffmpeg_median|ffmpeg_am|localized_research|localized_stream", "motion"),
            ("window", "FFmpeg window (frames)", "select:3|5|7|9", "5"),
            ("strength", "ARP correction strength", "range:0|1|0.05", "0.65"),
            ("max_correction", "ARP maximum brightness correction", "range:0|0.15|0.01", "0.08"),
            ("localized_confirm_single_shot", "Localized short experiment: I confirm a single shot without cuts, fades or intentional exposure changes", "checkbox", "false"),
            ("localized_confirm_film_experiment", "Localized streaming experiment: I acknowledge fallible scene/fade detection and will review the full output", "checkbox", "false"),
        ),
        (),
    ),
    Stage(
        "enhancement",
        "Detail Enhancement / Deblur",
        "Native 1x enhancement after Light Deflicker. Compare sharpening, assumed-PSF deconvolution and pretrained image deblurring; sharper does not prove recovered detail.",
        ("intermediate/enhanced",),
        (
            ("method", "Enhancement method", "select:off|unsharp|cas|multiscale|richardson_lucy|nafnet|restormer", "off"),
            ("preset", "Classical method strength", "select:gentle|balanced|strong", "gentle"),
            ("mix", "Enhanced picture mix (%)", "range:0|100|1", "100"),
        ),
        (),
    ),
    Stage(
        "cleanup",
        "Clean Up",
        "Reconstruct masked scratches with ProPainter, correct vignettes, then optionally restore archive footage with Dearchive at a selectable model-safe resolution.",
        ("intermediate/cleaned",),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("detect_defects", "Detect film damage (mask only; no AI)", "checkbox", "false"),
            ("defect_sensitivity", "Temporal defect sensitivity", "range:0|1|0.05", "0.65"),
            ("defect_mask_height", "Defect mask resolution", "select:540|720|1080|source", "720"),
            ("defect_detector", "Defect detector", "select:farneback_3f|dis_flow|ridge|consensus_5f|legacy", "farneback_3f"),
            ("ai_descratch", "AI DeScratch (ProPainter)", "checkbox", "false"),
            ("scratch_sensitivity", "Scratch detection sensitivity", "range:0|1|0.05", "0.65"),
            ("scratch_mask_dilate", "Scratch mask expansion", "range:0|12|1", "3"),
            ("ai_descratch_height", "AI DeScratch resolution", "select:540|720|1080|source", "720"),
            ("ai_chunk_frames", "AI DeScratch chunk frames", "select:25|33|41|49", "41"),
            ("save_scratch_mask", "Save scratch-mask preview", "checkbox", "true"),
            ("devignette", "DeVignette", "checkbox", "false"),
            ("dearchive", "Dearchive (LTX 2.3 LoRA)", "checkbox", "false"),
            ("dearchive_height", "Dearchive resolution", "select:540|720|1080|source", "720"),
            ("repair_device", "DeVignette processor", "select:auto|cuda|cpu", "auto"),
            ("chunk_seconds", "Dearchive chunk length", "range:2|20|0.01", "4.04"),
            ("overlap_frames", "Overlap frames", "number", "8"),
            ("source_fidelity", "Source Fidelity", "range:0|1|0.05", "1.0"),
            ("prompt", "Prompt", "text", CLEANUP_PROMPT),
            ("negative_prompt", "Negative prompt", "text", CLEANUP_NEGATIVE_PROMPT),
            ("lora_strength", "Dearchive LoRA strength", "number", "1.0"),
            ("seed", "Seed", "number", "42"),
        ),
        (),
    ),
    Stage(
        "stabilize",
        "Stabilization",
        "Remove gate weave, frame jitter, and unwanted rotation before framing and colour work. Pans and other camera moves stay as they are.",
        ("intermediate/stabilized",),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("smoothing", "Weave length (frames)", "range:1|60|1", "12"),
            ("max_shift", "Maximum translation (px; 0 = as far as the zoom hides)", "range:0|200|1", "48"),
            ("max_angle", "Maximum rotation (degrees; 0 = as far as the zoom hides)", "range:0|10|0.1", "3.0"),
            ("zoom", "Fixed safety zoom (%)", "range:0|10|0.1", "3.0"),
            ("scene_aware", "Reset stabilization at detected cuts", "checkbox", "true"),
            ("shot_threshold", "Shot detection threshold", "range:0.01|0.5|0.005", "0.075"),
            ("min_shot_seconds", "Minimum shot length (seconds)", "number", "1.0"),
        ),
        (),
    ),
    Stage(
        "dust",
        "Dust & Scratches",
        "Inspect defect proposals, then explicitly repair and adopt. Experimental; no proven historical ground truth.",
        ("intermediate/dust_repaired", "intermediate/dust_scratches"),
        (
            ("preset", "Detector preset", "select:motion_standard|balanced|fast_preview|high_quality_precision|scratch_focused|dust_focused|high_recall|conservative_low_fp|dart_optimal_f1|dart_high_recall|dart_conservative|bopb_scratch_balanced|bopb_scratch_high_recall|film_artefact_balanced|cnn_blotches_precision|patchcore_anomaly_research|padim_anomaly_research|temporal_scratch_balanced|experimental_e2_research|custom", "motion_standard"),
            ("detector", "Defect detector", "select:motion_check|farneback_3f|dis_flow|ridge|consensus_5f|legacy|dart|bopb|film_artefact_segmenter|cnn_blotches|patchcore|padim|temporal_scratch|correl_net|experimental_e2", "motion_check"),
            ("enable_temporal_scratch", "Temporal scratch enhancement (motion-compensated)", "checkbox", "false"),
            ("repair", "Repair method", "select:motion_fill|telea|propainter|dart", "motion_fill"),
            ("sensitivity", "Detection sensitivity", "range:0|1|0.05", "0.65"),
            ("radius", "Telea radius (px)", "number", "3"),
            ("dilate", "Repair mask expansion (px)", "number", "0"),
            ("threshold", "DART soft-mask threshold", "number", "160"),
            ("research_confirmed", "I acknowledge experimental detection and unvalidated real-damage accuracy", "checkbox", "false"),
            ("license_confirmed", "I acknowledge non-commercial ProPainter / unresolved DART RTN rights", "checkbox", "false"),
            ("dart_repo", "External pinned DART checkout override (optional)", "text", ""),
            ("dart_python", "External DART Python override (optional)", "text", ""),
        ),
        (),
    ),
    Stage(
        "detail",
        "Detail Enhancement",
        "Optional 1x sharpening after Clean Up and Stabilization. Choose Unsharp, CAS, two-scale detail enhancement or assumed-PSF Richardson–Lucy deblurring without changing dimensions.",
        ("intermediate/detail_enhanced",),
        (
            ("method", "Detail method", "select:off|unsharp|cas|multiscale|richardson_lucy", "off"),
            ("preset", "Method strength", "select:gentle|balanced|strong", "gentle"),
            ("mix", "Enhanced picture mix (%)", "range:0|100|1", "100"),
        ),
        (),
    ),
    Stage(
        "scenes",
        "Single Scenes",
        "Restore single scenes in another way than the rest of the film, and put them into the restored film.",
        ("intermediate/scenes",),
        (),
        (),
    ),
    Stage(
        "outpaint",
        "Outpainting",
        "Prepare the source clip chosen on the Global tab for outpainting.",
        ("input", "intermediate/outpaint_prepared", "intermediate/outpainted"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("target_aspect", "Target aspect ratio", "select:16:9|9:16|4:3|3:4|1:1|21:9|2.39:1|2.35:1|1.85:1|3:2|2:3|5:4|4:5", "16:9"),
            ("target_height", "Output height", "select:source|480|544|576|720|768|1080|custom", "source"),
            ("outpaint_model", "Outpaint model", "select:oumoumad|official|ltx25|wanvace|h3", "oumoumad"),
            ("h3_license_confirmed", "I am licensed to use MiniMax H3", "checkbox", "false"),
            ("h3_pdd", "H3 PDD 8-step (distilled)", "checkbox", "false"),
            ("generation_fps", "LTX 2.5 generation FPS", "select:24-fast|24|source", "24-fast"),
            ("offset_x", "Horizontal offset (px)", "number", "0"),
            ("offset_y", "Vertical offset (px)", "number", "0"),
            ("chunk_seconds", "Chunk seconds", "number", "20"),
            ("overlap_frames", "Overlap frames", "range:0|48|1", "8"),
            ("generation_mask_overlap", "Generation mask overlap", "range:0|96|8", "8"),
            ("mask_blend_dilation", "Mask seam blend", "range:0|15|1", "2"),
            ("frame_patch_retries", "Frame patch retries", "range:0|3|1", "0"),
            ("reference_half_res", "Half-res reference (faster)", "checkbox", "false"),
            ("frozen_reference", "Frozen reference (experimental, faster)", "checkbox", "false"),
            ("seed_qwen_guides", "Seed with Qwen guide frames", "checkbox", "false"),
            ("outpaint_all_black_regions", "Outpaint all black regions", "checkbox", "false"),
            ("black_mask_threshold", "Black mask threshold", "range:0|32|1", "12"),
            ("prompt", "Prompt", "text", OUTPAINT_PROMPT),
            ("negative_prompt", "Negative prompt", "text", "cartoon, game, 3d render, still image, static, warped geometry, flicker, smeared details, extra fingers, broken fingers, deformed hands"),
            ("edge_left", "Left (− trim / + extend)", "range:-960|960|1", "0"),
            ("edge_right", "Right (− trim / + extend)", "range:-960|960|1", "0"),
            ("edge_top", "Top (− trim / + extend)", "range:-960|960|1", "0"),
            ("edge_bottom", "Bottom (− trim / + extend)", "range:-960|960|1", "0"),
        ),
        (),
    ),
    Stage(
        "shots",
        "Shot Detection",
        "Detect cuts and divide the video into sections for independent colorization and per-shot upscaling controls.",
        ("intermediate/outpainted", "intermediate/outpainted_references", "manifests/references"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("outpainted_video", "Outpainted video", "file", ""),
            ("sample_seconds", "Sample seconds", "number", "0"),
            ("shot_threshold", "Shot threshold", "number", "0.075"),
            ("min_shot_seconds", "Minimum shot seconds", "number", "1.0"),
            ("limit", "Limit rows", "number", ""),
        ),
        ("outpainted_video",),
    ),
    Stage(
        "references",
        "Reference Generation",
        "Colorize extracted stills through DDColor or a Qwen Image Edit ComfyUI workflow.",
        ("intermediate/outpainted_references", "intermediate/outpainted_references_color", "manifests/references"),
        (
            ("compute", "Qwen compute", "select:local|runpod", "local"),
            ("method", "Method", "select:ddcolor|qwen|qwen21|openai", "ddcolor"),
            ("manifest", "Manifest", "file", ""),
            ("prompt", "Prompt", "text", REFERENCE_PROMPT),
            ("prompt_suffix", "Prompt suffix", "text", REFERENCE_PROMPT_SUFFIX),
            ("limit", "Limit rows", "number", ""),
            ("reference_runner", "Reference runner", "select:guided_only|auto|ddcolor_only", "guided_only"),
            ("ddcolor_model", "DDColor model", "select:piddnad/ddcolor_modelscope|piddnad/ddcolor_paper_tiny|piddnad/ddcolor_artistic", "piddnad/ddcolor_modelscope"),
            ("ddcolor_model_path", "DDColor custom checkpoint", "file", ""),
            ("ddcolor_strength", "Colour strength (DDColor, %)", "range:0|150|5", "75"),
            ("further_stills", "More stills for shots with much movement (DDColor)", "checkbox", "true"),
            ("color_bible_db", "Color Bible DB override", "file", ""),
            ("film_id", "Color Bible Film ID override", "text", ""),
            ("confidence_threshold", "Confidence threshold", "number", "0.8"),
        ),
        ("manifest",),
    ),
    Stage(
        "colour",
        "Colorization",
        "Run reference-guided video colorization over the outpainted video.",
        ("intermediate/outpainted_references_color", "intermediate/outpainted_colorized", "manifests/references"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("manifest", "Manifest", "file", ""),
            ("method", "Method", "select:osi_masked_lab|deepexemplar|colormnet|cmnet2|ltx|openai|both", "osi_masked_lab"),
            ("processing_height", "Processing scale", "select:source|2160|1440|1080|720|540", "source"),
            ("openai_image_model", "OpenAI image model", "select:gpt-image-2|gpt-image-1.5|gpt-image-1|gpt-image-1-mini", "gpt-image-2"),
            ("openai_previous_frames", "Preceding generated frames", "range:0|12|1", "3"),
            ("openai_image_size", "OpenAI output size", "select:auto|1024x1024|1536x1024|1024x1536", "auto"),
            ("openai_image_quality", "OpenAI quality", "select:auto|low|medium|high", "auto"),
            ("openai_prompt", "OpenAI frame prompt", "text", OPENAI_COLOUR_PROMPT),
            ("frame_propagate", "Frame propagation", "select:true|false", "true"),
            ("use_half_resolution", "Half-resolution processing", "checkbox", "true"),
            ("use_torch_compile", "Torch compile", "select:false|true", "false"),
            ("use_sage_attention", "SageAttention", "select:false|true", "false"),
            ("colormnet_memory_mode", "ColorMNet memory", "select:balanced|low_memory|high_quality", "balanced"),
            ("colormnet_feature_encoder", "ColorMNet encoder", "select:resnet50|vgg19|dinov2_vits|dinov2_vitb|dinov2_vitl|clip_vitb", "resnet50"),
            ("colormnet_text_guidance", "ColorMNet text guidance", "text", ""),
            ("ltx_describe", "Describe shots with Qwen3-VL", "checkbox", "true"),
            ("ltx_chunk_seconds", "LTX max chunk length (s)", "range:2|20|0.5", "15"),
            ("ltx_lora_strength", "LTX Colorizer strength", "range:0.5|1|0.05", "1"),
            ("ltx_reference_strength", "Reference guide strength", "range:0|1|0.05", "1"),
            ("masks_dir", "Shot masks directory", "file", ""),
            ("image_segmenter", "Keyframe still segmenter", "select:evf_sam2|florence2|birefnet|mask2former|oneformer|grounding_dino|rf_detr_seg|sam21_image|sam3_image|sam31_image", "birefnet"),
            ("segmenter", "Shot mask segmenter", "select:sam21|samurai|edgetam|cutie|grounded_sam2|rf_detr_seg|videomama|sam3|sam31", "sam21"),
            ("segmenter_text_prompts", "Segmenter text prompt", "text", ""),
            ("color_bible_db", "Color Bible DB override", "file", ""),
            ("film_id", "Color Bible Film ID override", "text", ""),
            ("osi_flow_scale", "Optical flow scale", "select:0.25|0.5|0.75|1.0", "0.5"),
            ("osi_anchor_strength", "Anchor chroma strength", "range:0.1|1|0.05", "0.75"),
            ("guided_radius", "Guided filter radius (at 1080 lines)", "range:2|24|1", "8"),
            ("guided_eps", "Guided filter epsilon", "text", "1e-3"),
            ("osi_run_qc", "Check the colours after the render", "checkbox", "true"),
            ("osi_workers", "Shots coloured at the same time", "number", "2"),
        ),
        ("manifest",),
    ),
    Stage(
        "recomp",
        "Recomposition",
        "Composite outpainted video, original centre footage, and optional colorized video.",
        ("input", "intermediate/outpainted", "intermediate/outpainted_colorized", "output/reassembled"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("outpainted_video", "Outpainted video", "file", ""),
            ("source", "Original source", "file", ""),
            ("colorization_method", "Colorization layer", "select:osi_masked_lab|deepexemplar|colormnet|cmnet2|ltx|openai", "osi_masked_lab"),
            ("colorized_video", "Colorized video", "file", ""),
            ("feather_pixels", "Feather pixels", "range:0|240|1", "80"),
            ("native_source_resolution", "Recomposite at source resolution", "checkbox", "false"),
            ("saturation", "Saturation", "range:0|200|1", "82"),
            ("temperature", "Temperature", "range:2500|9500|1", "6500"),
            ("color_opacity", "Color opacity", "range:0|100|1", "100"),
            ("color_luminance", "Luminance from colour layer (%)", "range:0|100|1", "0"),
            ("reference_luminance_match", "Match luminance to colour references", "checkbox", "false"),
            ("reference_luminance_strength", "Reference luminance strength (%)", "range:0|100|1", "70"),
        ),
        ("source",),
    ),
    Stage(
        "audio",
        "Create Audio Track",
        "Put a sound file of your own on the film. For a silent film, AI models can make music and sound effects instead.",
        ("output/reassembled", "intermediate/audio", "output/with_soundtrack"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("input_video", "Input video", "file", ""),
            ("sound_file", "Your sound file", "sound", ""),
            ("sound_original", "Sound that the film already has", "select:replace|mix", "replace"),
            ("sound_end", "If your sound is shorter than the film", "select:once|repeat", "once"),
            ("sound_gain_db", "Volume", "range:-30|12|1", "0"),
            ("sound_fade", "Fade out at the end", "range:0|10|1", "3"),
            ("sound_offset", "Start of the sound (seconds)", "number", "0"),
            ("create_music", "Create Music", "checkbox", "true"),
            ("create_sfx", "Create Sound Effects", "checkbox", "true"),
            ("music_prompt", "Music style hint", "text", ""),
            ("music_negative_prompt", "Music negative", "text", "low quality, distorted, noisy, clipping"),
            ("music_cue_seconds", "Music cue seconds", "number", "30"),
            ("music_checkpoint", "Stable Audio checkpoint", "text", "stable_audio_open_1.0.safetensors"),
            ("sfx_prompt", "Sound effects hint", "text", ""),
            ("sfx_negative_prompt", "Sound effects negative", "text", "music, song, singing, speech, voice"),
            ("sfx_chunk_seconds", "SFX chunk seconds", "number", "8"),
            ("sfx_short_side", "MMAudio analysis short side", "number", "384"),
            ("music_gain_db", "Music level (dB)", "number", "-9"),
            ("sfx_gain_db", "Sound effects level (dB)", "number", "0"),
            ("seed", "Seed", "number", "42"),
            ("caption_node", "Qwen-VL caption node (advanced)", "text", ""),
            ("ollama_vision_model", "Ollama caption model (auto/off/name)", "text", "auto"),
        ),
        (),
    ),
    Stage(
        "upscale",
        "Upscaling",
        "Optionally upscale the composited render or selected source section.",
        ("output/reassembled", "output/upscaled"),
        (
            ("compute", "Compute", "select:local|runpod", "local"),
            ("input_video", "Input video", "file", ""),
            ("auto_target_size", "Auto target size", "checkbox", "false"),
            ("target_width", "Target width", "number", "3840"),
            ("target_height", "Target height", "number", "2160"),
            ("output", "Upscaled output", "save", ""),
            ("method", "Upscale method", "select:flashvsr|seedvr2|ltx25|ltx25cq", "flashvsr"),
            ("flashvsr_model", "FlashVSR model", "select:FlashVSR|FlashVSR-v1.1", "FlashVSR-v1.1"),
            ("flashvsr_mode", "FlashVSR mode", "select:tiny|tiny-long|full", "tiny"),
            ("flashvsr_scale", "FlashVSR scale", "select:2|3|4", "2"),
            ("flashvsr_pre_downscale", "Pre-downscale input", "checkbox", "false"),
            ("flashvsr_tiled_dit", "Tiled diffusion (tiled_dit)", "checkbox", "true"),
            ("flashvsr_tile_size", "Tile size (px)", "number", "256"),
            ("flashvsr_tile_overlap", "Tile overlap (px)", "number", "24"),
            ("flashvsr_vae_tile_multiplier", "VAE tile multiplier", "number", "1"),
            ("flashvsr_local_range", "Temporal window (local_range)", "select:9|11", "11"),
            ("flashvsr_sparse_ratio", "Attention density (sparse_ratio)", "number", "2.0"),
            ("flashvsr_kv_ratio", "Attention memory (kv_ratio)", "number", "3.0"),
            ("flashvsr_color_fix", "Wavelet color fix (color_fix)", "checkbox", "true"),
            ("flashvsr_tiled_vae", "Tiled decode (tiled_vae)", "checkbox", "true"),
            ("flashvsr_unload_dit", "Unload before decode (unload_dit)", "checkbox", "false"),
            ("flashvsr_seed", "FlashVSR seed", "number", "0"),
            ("seedvr2_model", "SeedVR2 model", "select:seedvr2_ema_3b_fp8_e4m3fn.safetensors|seedvr2_ema_3b-Q4_K_M.gguf|seedvr2_ema_3b_fp16.safetensors|seedvr2_ema_7b-Q4_K_M.gguf|seedvr2_ema_7b_fp8_e4m3fn_mixed_block35_fp16.safetensors|seedvr2_ema_7b_fp16.safetensors|seedvr2_ema_7b_sharp-Q4_K_M.gguf|seedvr2_ema_7b_sharp_fp8_e4m3fn_mixed_block35_fp16.safetensors|seedvr2_ema_7b_sharp_fp16.safetensors", "seedvr2_ema_3b_fp8_e4m3fn.safetensors"),
            ("seedvr2_batch_size", "SeedVR2 batch size", "select:1|5|9|13|17|21", "5"),
            ("seedvr2_color_correction", "SeedVR2 color correction", "select:wavelet|adain|none", "wavelet"),
            ("seedvr2_input_noise_scale", "Input noise", "range:0|1|0.01", "0"),
            ("seedvr2_latent_noise_scale", "Latent noise", "range:0|1|0.01", "0"),
            ("seedvr2_tiled_vae", "Tiled VAE", "checkbox", "true"),
            ("seedvr2_vae_tile_size", "VAE tile size (px)", "number", "512"),
            ("seedvr2_vae_tile_overlap", "VAE tile overlap (px)", "number", "64"),
            ("seedvr2_preserve_vram", "Preserve VRAM", "checkbox", "true"),
            ("seedvr2_cache_model", "Cache model between chunks", "checkbox", "false"),
            ("seedvr2_blocks_to_swap", "Transformer blocks to swap", "range:0|36|1", "16"),
            ("seedvr2_offload_io_components", "Offload I/O components", "checkbox", "false"),
            ("seedvr2_seed", "SeedVR2 seed", "number", "100"),
            ("ltx25_source_fidelity", "LTX 2.5 source fidelity", "range:0|100|1", "85"),
            ("ltx25_lora_strength", "LTX 2.5 LoRA strength", "number", "1.0"),
            ("ltx25_guidance_scale", "LTX 2.5 creativity guidance", "range:1|5|0.25", "1.0"),
            ("ltx25_seed", "LTX 2.5 seed", "number", "42"),
            ("ltx25_prompt", "LTX 2.5 upscale prompt", "text", LTX25_UPSCALE_PROMPT),
            ("ltx25_negative_prompt", "LTX 2.5 negative prompt", "text", LTX25_UPSCALE_NEGATIVE_PROMPT),
            ("cq_finish", "Then upscale with", "select:flashvsr|seedvr2|ltx25|lanczos|none", "flashvsr"),
            ("cq_base", "CQ base model", "select:distilled|dev", "distilled"),
            ("cq_short_edge", "CQ working short edge (px)", "number", "720"),
            ("cq_frame_rate", "CQ frame-rate handling", "select:resample|retime", "resample"),
            ("cq_colour", "CQ colour", "select:model|source", "model"),
            ("cq_guide_strength", "CQ source fidelity", "range:0|100|1", "100"),
            ("cq_lora_strength", "CQ LoRA strength", "number", "1.0"),
            ("cq_chunk_seconds", "CQ max chunk seconds", "number", "15"),
            ("cq_continuity", "CQ chunk continuity", "range:0|100|1", "100"),
            ("cq_seed", "CQ seed", "number", "42"),
            ("cq_prompt", "CQ prompt (optional)", "text", ""),
            ("blend_strength", "Default AI upscale strength", "range:0|100|1", "100"),
            ("chunk_seconds", "Chunk seconds", "number", "6"),
            ("overlap_frames", "Overlap frames", "number", "8"),
            ("preview_seconds", "Preview seconds", "number", "6"),
        ),
        (),
    ),
    Stage(
        "film",
        "Film File",
        "Save the restored film as a finished film, in the chosen format and with the subtitles of the source film.",
        ("output/finished",),
        (),
        (),
    ),
    Stage(
        "output",
        "Output",
        "Preview the best available render once processing has finished.",
        ("output/reassembled", "output/upscaled"),
        (
            ("output", "Selected output", "file", ""),
            ("film_format", "Film format", "select:|h264|hevc10|prores", ""),
        ),
        (),
    ),
)


def chosen_sound(audio: Mapping[str, str]) -> str:
    """The user's own sound file in the settings of the audio stage. Without one, that stage has models make a sound."""
    return str(audio.get("sound_file") or "").strip().strip('"')      # Windows copies a path with quotation marks


def generated_sounds(audio: Mapping[str, str]) -> list[str]:
    """What the audio stage has models make, by the names of the switches. Nothing, if the user has a sound of their own."""
    return [key for key in ("create_music", "create_sfx") if not chosen_sound(audio) and str(audio.get(key, "true")).lower() == "true"]


def output_stage() -> Stage:
    return next(stage for stage in STAGES if stage.key == "output")
