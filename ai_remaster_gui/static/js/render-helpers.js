const drawnIcon = path => `<svg viewBox="0 0 24 24" width="18" height="18" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="${path}"/></svg>`;
const ICON_SAVE = drawnIcon('M12 4v11m-5-5 5 5 5-5M5 20h14'), ICON_BIN = drawnIcon('M4 7h16M9 7V4h6v3M6 7l1 13h10l1-13M10 11v5m4-5v5');

const SOURCE_INFO_LABELS = {
  resolution: 'Resolution',
  aspect: 'Aspect',
  duration: 'Duration',
  frame_rate: 'Frame rate',
  frames: 'Frames',
  video_codec: 'Video codec',
  pixel_format: 'Pixel format',
  colour: 'Color',
  audio: 'Audio',
  container: 'Container',
  overall_bitrate: 'Overall bitrate',
  video_bitrate: 'Video bitrate',
  size: 'File size',
  codec_note: 'Note',
};

const SOURCE_INFO_KEYS = [
  'resolution',
  'aspect',
  'duration',
  'frame_rate',
  'frames',
  'video_codec',
  'pixel_format',
  'colour',
  'audio',
  'container',
  'overall_bitrate',
  'video_bitrate',
  'size',
  'codec_note',
];

function sourceInfoHtml(info) {
  const items = SOURCE_INFO_KEYS
    .filter(key => info[key])
    .map(key => `
      <div>
        <dt>${esc(SOURCE_INFO_LABELS[key] || key)}</dt>
        <dd>${esc(info[key])}</dd>
      </div>
    `)
    .join('');

  const short = ['resolution', 'duration', 'frame_rate', 'audio'].map(key => info[key]).filter(Boolean).map(esc).join(' · ');
  return items ? `<details class="source-metadata"><summary>${short || 'Source clip info'}</summary><dl>${items}</dl></details>` : '';
}

// Help text shown under stage fields. Keys are "<stage>.<field>" with a bare
// "<field>" fallback for keys that are unique across stages.
const FIELD_DESCRIPTIONS = {
  'audio.sound_file':
    'WAV, FLAC, MP3, M4A, AAC, OGG or Opus. If you want to sell the film, you need the right to use this sound.',
  'audio.sound_gain_db':
    '0 leaves your sound as loud as it is in the file.',
  'audio.sound_fade':
    'So that your sound does not break off with the last picture. 0 switches it off.',
  'audio.sound_offset':
    '5 begins five seconds after the first picture. -5 leaves out the first five seconds of your sound.',
  'deflicker.method':
    'Along the motion is the default: it tells flicker from light that is meant to change. Localized short-clip mode is for reference tests; Localized Streaming processes entire films with bounded memory and approximate scene/fade protection. Both Localized modes are research-only, not validated.',
  'deflicker.localized_confirm_single_shot':
    'Research only: confirm a short clip without cuts or deliberate exposure changes. Limit: 240 frames and 75 million decoded pixels. This stage never runs AI cleanup.',
  'deflicker.localized_confirm_film_experiment':
    'Allows film-length streaming with bounded memory and automatic (fallible) cut/fade protection. Requires visual inspection; this is not a production-quality guarantee.',
  'deflicker.window':
    'FFmpeg Median/Arithmetic Mean only: temporal window in frames, default 5. Large windows can change fades and cuts. This is NOT ARP correction strength.',
  'deflicker.strength':
    'ARP Conservative only. Fraction of the estimated correction to apply. Zero leaves frames unchanged; 0.65 is conservative.',
  'deflicker.max_correction':
    'Absolute limit on per-frame gain (e.g. 0.08 = up to 8% brighter or darker). Lower values reduce the risk of changing intentional lighting and scene tone.',
  'cleanup.detect_defects':
    'Create independent, motion-aligned pixel masks of transient dust, small blotches and short scratches. The detector uses only OpenCV/NumPy and does not edit frames or run DART/ProPainter. Saved alongside the cleaned video as _defect_mask.mp4. For commercial mask-only operation, switch off Dearchive and AI DeScratch.',
  'cleanup.defect_sensitivity':
    'Higher values catch fainter transient blemishes but can produce false positives at motion boundaries; review the mask preview before ever using it for repair.',
  'cleanup.defect_mask_height':
    'Mask analysis height. Lower resolutions use less CPU and miss finer defects; source may be slow on 4K film scans. The saved preview is scaled to the source dimensions.',
  'cleanup.defect_detector':
    'Commercial-safe film defect detector strategy. Farneback 3F uses optical flow temporal consensus; DIS Flow is lower-latency; Temporal Ridge detects vertical scratches; Consensus 5F uses a 5-frame temporal median; Legacy uses spatial horizontal bandpass filtering.',
  'dust.preset':
    'Benchmark-calibrated preset configurations for classical and neural detection backends. Selecting a preset updates detector, sensitivity, threshold and dilation to empirical operating points.',
  'dust.detector':
    'Film defect detector strategy. Commercial-safe: Farneback 3F (balanced), DIS Flow (fast), Temporal Ridge (vertical scratches), Consensus 5F (high precision), Legacy (spatial). Research-only: DART neural MaskNet (unresolved upstream RTN license).',
  'denoise.method':
    'Off leaves the source image unchanged. Along the motion compares every picture with its neighbours, measures the noise by itself and keeps the most detail. hqdn3d is fast, NLMeans works on each picture alone. None of them uses a trained AI model.',
  'detail.method':
    'Off copies the original frames. Unsharp amplifies luminance edges, CAS adapts to local contrast, Multiscale combines two unsharp radii. Richardson-Lucy attempts true deconvolution with an assumed, NOT measured Gaussian point-spread function and can strongly amplify grain/scratches. No learned model is used.',
  'detail.preset':
    'Gentle, Balanced and Strong map to method-specific filter settings. More sharpness does not mean recovered original details.',
  'detail.mix':
    '0% uses the unprocessed upstream picture and 100% the sharpened version. Blending is within the processing codec and may incur re-encoding.',
  'denoise.preset':
    'Gentle, Balanced and Strong map to native parameters for the selected algorithm, not a universal strength percentage. Compare versions at identical source frames and protect film grain as desired.',
  'cleanup.ai_descratch':
    'Detect only scratch-shaped damage, reconstruct those masked pixels across neighbouring frames with ProPainter, and composite them back over the untouched source. Runs after DeVignette and before Dearchive. ProPainter is licensed for non-commercial use only.',
  'cleanup.scratch_sensitivity':
    'How readily vertical, temporally persistent damage enters the AI repair mask. Higher values catch fainter scratches but can mistake narrow scene detail for damage. The mask preview makes this trade-off visible.',
  'cleanup.scratch_mask_dilate':
    'Expand each detected scratch by this many working-resolution pixels so ProPainter also replaces its damaged edges. Larger values remove wider streaks but reconstruct more source detail.',
  'cleanup.ai_descratch_height':
    'Working height used by ProPainter; the result is composited back at the exact source resolution. 720 is the safe default for a 24 GB GPU. Source and 1080 use substantially more VRAM.',
  'cleanup.ai_chunk_frames':
    'Frames processed together by ProPainter. Longer windows provide more temporal evidence but use more VRAM. 41 is a conservative default for 720p on a 24 GB GPU.',
  'cleanup.save_scratch_mask':
    'Save a companion black-and-white mask video beside the Clean Up output. White shows the detected base mask; Scratch mask expansion adds the chosen safety margin around those marks during repair.',
  'cleanup.devignette':
    'Estimate stationary dark falloff or a pale additive edge veil from samples across the clip, then apply a bounded edge correction. Black presentation bars are excluded and preserved. Runs locally before Dearchive and keeps colour intact.',
  'cleanup.repair_device':
    'Auto uses CUDA through ARP\'s PyTorch installation when an NVIDIA GPU is available, otherwise it falls back to CPU. Dearchive continues to use ComfyUI separately.',
  'cleanup.dearchive':
    'Run the LTX 2.3 Dearchive LoRA after the selected DeVignette and AI DeScratch repairs.',
  'cleanup.dearchive_height':
    'Resolution sent to Dearchive and kept in the finished file. 720p is the 24 GB GPU default and becomes the nearest LTX-safe size (for example 928x704 for a 4096x3112 source). Source can be impractical for 4K footage. Frame timing and source audio are preserved.',
  'cleanup.chunk_seconds':
    'Requested duration, from 2 to 20 seconds. At the source frame rate it is rounded to the nearest frame count where frames % 8 = 1 (8n + 1). For example, 4.04 seconds becomes 97 frames at 24 fps. Longer chunks reduce seams but use more VRAM.',
  'cleanup.overlap_frames':
    'Frames shared by neighbouring LTX chunks. They are trimmed during stitching so the final frame count stays identical to the source.',
  'cleanup.source_fidelity':
    'How strongly the complete input video controls LTX. 1.0 is the safe default and preserves the source most exactly, but can also preserve scratches. Lower values give Dearchive more freedom to repaint damage; very low values can change faces, hands, fine motion, or period detail.',
  'cleanup.lora_strength':
    'How strongly Dearchive rewrites the archive footage. 1.0 is the model author\'s workflow default.',
  'stabilize.smoothing':
    'Movement that swings back and forth within this many frames counts as weave and is removed. 12 suits gate weave. Higher values also remove slower swaying, such as a hand-held camera.',
  'stabilize.max_shift':
    'Caps horizontal and vertical correction at this many source pixels. The picture never moves further than the safety zoom hides, whatever is set here. 0 sets no further limit.',
  'stabilize.max_angle':
    'Caps rotational correction in degrees. The picture never turns further than the safety zoom hides, whatever is set here. 0 sets no further limit.',
  'stabilize.zoom':
    'Fixed safety crop that hides the moving edges. It also limits how far the picture can be corrected: 3% of a 1440-pixel wide picture allows about 20 pixels to each side. At 0% nothing is cropped and black edges show as the picture moves. ARP deliberately avoids automatic zoom so the framing cannot pulse or unexpectedly crop far beyond this value.',
  'stabilize.scene_aware':
    'Restart tracking at detected cuts. Turn this off for one continuous pan or tracking shot; otherwise a false cut can reset the transform and create a visible jump.',
  'stabilize.shot_threshold':
    'Uses the same visual shot detector as Reference Generation. Lower values detect subtler cuts and dissolves; values that are too low can split energetic camera movement into false shots.',
  'stabilize.min_shot_seconds':
    'Prevents closely spaced detections from creating tiny stabilization spans. Tracking and camera smoothing restart at every accepted boundary.',
  'outpaint.offset_x':
    'Shift the source horizontally for the whole video before outpainting. Positive values move it right; negative values move it left. Chunks inherit this unless overridden.',
  'outpaint.outpaint_model':
    'Oumoumad is the default and recommended: on long, full-resolution chunks the official LoRA (with either 2.3 or 2.5) tends to paint static, repeating patterns at the edges. The three LTX choices use the same full-resolution ARP outpainting pass. Official uses Lightricks\' explicit in/outpainting mask; Oumoumad uses its earlier pure-black guide. The LTX 2.5 option uses the newer Q4_K_M transformer, Gemma 4 text encoder, and 2.5 VAE with Lightricks\' official in/outpainting LoRA. Wan 2.1 VACE and MiniMax H3 are experimental: neither produced usable outpaints on real archive footage in testing. Wan 2.1 VACE is a different model family (14B Q4_K_M with the lightx2v few-step LoRA, about 19 GB downloaded on first use). Wan compresses video far less than LTX, so its chunks are capped at 161 frames (6.7s at 24 fps; shorter above 720p to stay within 24 GB of VRAM) and overlap by at least 13 frames, each chunk continuing from the previous chunk\'s finished frames. Switching back to an LTX model restores the full Chunk seconds. Describe the scene in its prompt; the negative prompt has no effect at its CFG-free setting. MiniMax H3 uses its Fun ControlNet inpainting on the same masks, one pass per chunk, as long as fits in 24 GB (about 3.75 s at 1536x640), on a canvas of at most 1344x768 pixels; its open weights need a licence in the EU, UK, South Korea and USA (about 38 GB downloaded once licensed, plus 1.4 GB for the optional PDD 8-step distillation).',
  'outpaint.generation_fps':
    'LTX 2.5 is tuned around 24 fps. 24 fps fast keeps only original frames and retimes them, 24 fps motion-interpolates without changing duration, and Source keeps the original cadence.',
  'outpaint.offset_y':
    'Shift the source vertically for the whole video before outpainting. Positive values move it down; negative values move it up. Chunks inherit this unless overridden.',
  'references.method':
    'How the coloured stills are made. The first method needs no other program and may be used commercially.',
  'references.reference_runner':
    'Controls how Qwen 2511 and DDColor route shots. Guided only uses the chosen Method on every shot; Auto drafts unmapped shots with local DDColor; DDColor only forces Apache-2.0 drafts.',
  'references.ddcolor_model':
    'Official piddnad/DDColor checkpoint variant used when DDColor renders a keyframe still.',
  'references.ddcolor_model_path':
    'Optional local checkpoint override (.pth/.bin). Leave blank to auto-download the selected DDColor variant.',
  'references.ddcolor_strength':
    'How strong the colours are. 100 is what the model makes by itself, which is about a third stronger than in a real film. 0 is black and white. Changing it makes the stills of this film again, except those you edited or replaced.',
  'references.further_stills':
    'A still can only colour what it shows. Where the camera moves on, the shot gets another still as soon as a third of the picture is new, at most eight. They take over the colours of the first one. Stills you remove do not come back.',
  'references.color_bible_db':
    'Optional per-stage override. Leave empty to use the active Color Bible SQLite DB automatically.',
  'references.film_id':
    'Optional per-stage override. Leave empty to inherit the active film selected or synced in Color Bible.',
  'references.confidence_threshold':
    'Color Bible assignments below this confidence score trigger human review before colorizing the shot still.',
  'colour.method':
    'How the colours of the stills reach every picture of the film. The first method needs no other program and may be used commercially.',
  'colour.masks_dir':
    'Optional shot masks folder override. Leave blank to auto-detect *.masks.npz under intermediate/shot_masks.',
  'colour.image_segmenter':
    'Single-image Keyframe / Reference Still segmenter used for binary Color Bible masks and optional Video Mask Tracker seeds. SAM 3 / 3.1 Still-Image require benchmark override (Meta SAM License).',
  'colour.segmenter':
    'Shot-local video segmentation or matting backend used when generating compressed .masks.npz object masks. SAM 3 / 3.1 carry the Meta SAM License (non-commercial / benchmark-only).',
  'colour.segmenter_text_prompts':
    'Optional period-separated object queries (e.g. "man in coat. red car.") for text-capable segmenters: Grounded-SAM-2, SAM 3, or SAM 3.1.',
  'colour.color_bible_db':
    'Optional per-stage override. Leave empty to use the active Color Bible SQLite DB automatically.',
  'colour.film_id':
    'Optional per-stage override. Leave empty to inherit the active film selected or synced in Color Bible.',
  'colour.processing_height':
    'Downscale frames before colourisation. Source keeps the original resolution; 1080p is a practical first stop for 4K material.',
  'colour.openai_image_model':
    'The OpenAI image model used for every frame. The API key is shared with Reference Generation and is configured in Settings.',
  'colour.openai_previous_frames':
    'How many immediately preceding generated frames to send for temporal continuity. History resets at each shot boundary. Three is a practical starting point; more inputs increase API cost.',
  'colour.openai_image_size':
    'Requested OpenAI edit size. Auto lets the image model choose; every result is normalized back to the processing resolution before video assembly.',
  'colour.openai_image_quality':
    'OpenAI image quality for every frame request. Higher quality costs more and takes longer.',
  'colour.openai_prompt':
    'Instructions applied to every current frame. ARP separately labels preceding generated frames and all approved shot references so they influence colour continuity without replacing current-frame geometry.',
  'colour.use_half_resolution':
    'DeepExemplar node option. Keep this separate from Processing scale: Processing scale changes the input video size, while this asks the node to work internally at half resolution.',
  'recomp.temperature':
    'To the left the colours get warmer, like lamplight; to the right cooler, like shade.',
  'recomp.saturation':
    'Color layer saturation as a percentage before chroma is blended onto the luminance of the base composite.',
  'recomp.color_opacity':
    'How strongly the colorized chroma layer contributes, as a percentage.',
  'colour.ltx_describe':
    'Qwen3-VL describes each shot\'s grey frame and the colours in its reference; both go into the LTX prompt, which the Colorization LoRA was trained to read. Off uses a generic prompt and relies on the reference guide frame alone.',
  'colour.ltx_chunk_seconds':
    'Longest single LTX pass. A shot up to this long is coloured in one go, which keeps its colour consistent; longer shots are split into overlapping chunks joined by crossfades. The Colorization LoRA was trained on 5-second clips, and longer chunks take more time and memory per pass.',
  'colour.ltx_lora_strength':
    'Colorization LoRA strength. Lightricks suggest 0.8-0.9 if colour bleeds or oversaturates.',
  'colour.ltx_reference_strength':
    'How firmly each colour reference is imposed at its own frame. Any reference frame can have its own strength on its shot\'s card below. Neighbouring chunks of a long shot are then guided by each other\'s overlap frames.',
  'recomp.color_luminance':
    'How much of the colour layer\'s brightness to use. 0% keeps the film\'s own luminance exactly, so a colour can never be darker or lighter than the grey it replaces: near-white shorts coloured red come out pale pink. Raise it for a colouriser that redraws brightness (LTX Colorizer). Only broad brightness comes across; the source keeps its line work and grain.',
  'recomp.reference_luminance_match':
    'Derive one stable tonal curve for each shot by comparing its original black-and-white reference with its approved colour reference. This brings the moving result closer to the reference lighting without frame-by-frame exposure flicker.',
  'recomp.reference_luminance_strength':
    'Blend between the original film luminance and the colour-reference luminance. 70% retains most source shadow detail while giving the references a clear influence; 100% applies the complete bounded curve.',
  'recomp.feather_pixels':
    'Only used when an outpainted video is present. It softens the original source edge over the generated sides.',
  'recomp.native_source_resolution':
    'Off: the composite comes out at the outpainting resolution, which is the usual way to keep working. On: the outpainted canvas is scaled up (or down) around the original source instead, so the source overlays it pixel for pixel at its native resolution, with any trim or extend taken into account. Only the generated sides are resampled; the source loses nothing but the re-encode. The feather width scales with the canvas.',
  'upscale.method':
    'Start with the fast method. The ones that invent or paint details can change faces: make a preview first.',
  'upscale.flashvsr_mode':
    'tiny = fastest, but its distilled decoder can smear fine motion such as lips. ' +
    'full = real VAE decoder with the best fidelity for faces and small movements, slowest. ' +
    'tiny-long = tiny with lower VRAM use on long clips.',
  'upscale.flashvsr_scale':
    'How far the model upscales before the final resize to the target size. 2 stays closest to the source; 3-4 invent more detail (and hallucinate more).',
  'upscale.flashvsr_pre_downscale':
    'Downscale the input to target size divided by FlashVSR scale before processing. Much faster, but asks FlashVSR to reconstruct more detail.',
  'upscale.flashvsr_tiled_dit':
    'Processes the frame as small tiles to save VRAM. Tiles only see their own patch, so small faces can lose identity ' +
    '(the model invents a plausible face). Untick for full-frame context if VRAM allows - the biggest lever against changed faces.',
  'upscale.flashvsr_tile_size':
    'Tile edge in pixels when tiled diffusion is on (multiples of 32, max 1024). Larger tiles give faces more surrounding context at the cost of VRAM. Try 512 if full-frame does not fit.',
  'upscale.flashvsr_tile_overlap':
    'Feathered overlap between tiles that hides seams. Raise it if you can see tile borders.',
  'upscale.flashvsr_vae_tile_multiplier':
    'Multiplies full-model VAE decode tile size. Higher is faster if VRAM allows; try 2 before disabling tiled decode.',
  'upscale.flashvsr_local_range':
    'Temporal attention window. 11 = more stable but can freeze small motion such as mouths; 9 = sharper, livelier detail with slightly more shimmer.',
  'upscale.flashvsr_sparse_ratio':
    'Sparse attention density, 1.5 to 2.0. 2.0 = most stable output; 1.5 = faster.',
  'upscale.flashvsr_kv_ratio':
    'Attention memory budget, 1.0 to 3.0. 3.0 = highest quality; lower it to save VRAM, e.g. when turning tiled diffusion off.',
  'upscale.flashvsr_color_fix':
    'Wavelet transform that matches output colors back to the source. Leave on to prevent color drift on colorized footage.',
  'upscale.flashvsr_tiled_vae':
    'Decode the output in tiles to reduce VRAM at some speed cost. Negligible quality impact.',
  'upscale.flashvsr_unload_dit':
    'Unload the diffusion model before decoding to lower peak VRAM. Slower; only needed if decoding runs out of memory.',
  'upscale.flashvsr_seed':
    'Changes the detail the model invents. If a face renders wrong, re-rolling the seed (with Regenerate) often fixes it.',
  'upscale.seedvr2_model':
    '3B FP8 is the practical default. GGUF variants reduce memory; 7B and 7B Sharp can recover more detail but need considerably more compute and memory. Models download automatically on first use.',
  'upscale.seedvr2_batch_size':
    'Frames processed together. SeedVR2 needs at least 5 frames for temporal consistency and accepts the 4n+1 sequence (1, 5, 9, ...). Larger batches can improve continuity but use more VRAM.',
  'upscale.seedvr2_color_correction':
    'Wavelet is the recommended natural color match. AdaIN matches broader image statistics; None leaves the generated colors untouched.',
  'upscale.seedvr2_input_noise_scale':
    'Adds noise before encoding to suppress high-resolution input artefacts. Leave at 0 unless the result preserves unwanted compression or ringing.',
  'upscale.seedvr2_latent_noise_scale':
    'Adds noise in latent space and can soften detail. Leave at 0 unless input noise alone does not resolve artefacts.',
  'upscale.seedvr2_tiled_vae':
    'Processes VAE encode/decode in tiles to reduce peak VRAM. It is slower and can introduce seams, but is safer on a 24 GB GPU.',
  'upscale.seedvr2_vae_tile_size':
    'VAE tile edge in pixels. Larger tiles are faster and reduce seam risk; smaller tiles use less VRAM.',
  'upscale.seedvr2_vae_tile_overlap':
    'Overlap used to blend neighbouring VAE tiles. It must be smaller than the tile size.',
  'upscale.seedvr2_preserve_vram':
    'Offload components between SeedVR2 phases. Keep enabled below 24 GB or when other models occupy VRAM; disabling it is faster.',
  'upscale.seedvr2_cache_model':
    'Keep SeedVR2 in RAM between ComfyUI prompts. This speeds multi-chunk runs but retains substantial system memory.',
  'upscale.seedvr2_blocks_to_swap':
    'Transformer blocks swapped between GPU and CPU. 16 is a balanced default; increase toward 32-36 after an out-of-memory error, or lower it for speed.',
  'upscale.seedvr2_offload_io_components':
    'Also move embeddings and I/O layers to CPU for additional VRAM savings at a speed cost.',
  'upscale.seedvr2_seed':
    'Controls SeedVR2 reconstruction detail. Keep fixed for reproducible output or change it to try another restoration.',
  'upscale.ltx25_source_fidelity':
    'How strongly the low-resolution reference controls the LTX 2.5 result. 85 is the modern reconstruction default: enough freedom to replace softness while retaining the scene. Raise toward 100 for literal archival fidelity.',
  'upscale.ltx25_lora_strength':
    'Strength of the official LTX 2.5 Pixel Spatial Upscaler IC-LoRA. Lightricks recommends 1.0.',
  'upscale.ltx25_guidance_scale':
    'How strongly the text prompt steers the reconstruction. Keep 1 for the fast distilled path. Values above 1 run both positive and negative passes, are much slower on a 24 GB GPU, and may invent detail.',
  'upscale.ltx25_seed':
    'Controls the detail synthesized by LTX 2.5. Keep it fixed for reproducible output; change it to try another reconstruction.',
  'upscale.ltx25_prompt':
    'Describes the intended high-resolution reconstruction. The default deliberately asks LTX to re-photograph the scene with modern optical clarity while the reference video anchors layout and motion.',
  'upscale.ltx25_negative_prompt':
    'Identity, geometry, temporal, and sharpening failures that the LTX 2.5 reconstruction should avoid.',
  'upscale.auto_target_size':
    'Set the target to exactly what FlashVSR produces: its input size times the FlashVSR scale, so nothing is resized afterwards. With the CQ Enhancer in front, FlashVSR’s input is CQ’s output (for example 1280x720 for a 16:9 source). The size is filled in once the upscale input exists, e.g. after Recomposition.',
  'upscale.cq_finish':
    'The CQ Enhancer restores detail at its working size (720p) without enlarging the picture. This upscaler then takes the restored video to the target size, using its own settings below. Lanczos keeps exactly what CQ produced. None delivers CQ’s render at its working size, ignoring the target size.',
  'upscale.cq_base':
    'Distilled reuses the LTX 2.5 transformer ARP already has. Dev + distilled LoRA at 0.5 is the LoRA author’s own recipe and may look more natural, but downloads about 25 GB on first use.',
  'upscale.cq_short_edge':
    'Short edge of the frame the CQ Enhancer works at, snapped to LTX’s 32 px grid. The LoRA was made for 720; larger sizes take much longer and are untested.',
  'upscale.cq_frame_rate':
    'The LoRA expects 30 fps. Resample repeats frames to reach 30 fps, as the author’s workflow does. Retime plays the original frames at 30 fps, so motion looks faster to the model (25% faster for 24 fps footage). Either way every source frame comes back once, at the source frame rate.',
  'upscale.cq_colour':
    'CQ’s colour usually looks natural, but it can colourise black-and-white film and shift the hues of colour footage. Keep source colour takes only brightness detail from CQ and keeps the source’s colour, leaving colour to the Colorize stage. This is the default for every shot; each shot in Per-shot Upscale can override it. It is applied when the upscale is delivered, so changing it re-encodes the output but never re-renders CQ or the finishing upscaler.',
  'upscale.cq_guide_strength':
    'How strongly the source video conditions the CQ render. 100 is the author’s setting; lower values give the model more freedom to invent.',
  'upscale.cq_lora_strength':
    'Strength of the CQ Enhancer LoRA. The author uses 1.0.',
  'upscale.cq_chunk_seconds':
    'Longest span the CQ Enhancer renders in one generation. With a shot list, each shot is rendered whole so all its frames match, and only a shot longer than this is split into equal pieces that dissolve into each other across the Overlap frames; shot changes simply cut. Without a shot list the film is split into equal pieces up to this length. Longer chunks take more VRAM and time (the cost grows faster than the length), and the LoRA author renders about 5 seconds (153 frames at 30 fps).',
  'upscale.cq_continuity':
    'When a long shot is split into several CQ chunks, each chunk after the first starts from the previous chunk’s render of the Overlap frames, so it carries on the same colours, clothing and faces instead of inventing them afresh. 100 locks those frames; 0 renders every chunk independently (the old behaviour). Raise Overlap frames to 16-24 for a longer hand-over. Chunks are then rendered in order, and re-rendering one re-renders the rest of its shot.',
  'upscale.cq_seed':
    'Controls the detail the CQ Enhancer synthesizes. Keep it fixed for reproducible output; change it to try another restoration.',
  'upscale.cq_prompt':
    'Optional. The CQ LoRA needs no prompt; leave empty unless you want to steer the restoration.',
  'upscale.blend_strength':
    'How much of the AI reconstruction is used by default. The remainder is a conventional resize of the source, which restores source-derived motion blur and reduces the stop-motion look. Each shot can override this.',
  'upscale.chunk_seconds':
    'The clip is upscaled in chunks of roughly this many seconds; each chunk restarts the model’s temporal stream. 0 sends the whole clip at once.',
  'upscale.overlap_frames':
    'Warm-up frames repeated before each chunk and trimmed afterwards. Raise to 16-24 if chunk starts look unstable or faces flip identity mid-scene.',
};

// Outpainting help names the selected model: {model} reads "Wan" or "LTX", and entries whose
// advice differs between the two are functions (see outpaintHelpText).
// Wan VACE and MiniMax H3 both render a chunk as masked passes: exact-frame guides, one pass per chunk.
function outpaintUsesMaskedModel() {
  return ['wanvace', 'h3'].includes(settings('outpaint').outpaint_model);
}

function outpaintModelName() {
  return { wanvace: 'Wan', h3: 'H3' }[settings('outpaint').outpaint_model] || 'LTX';
}

function outpaintHelpText(text) {
  if (typeof text === 'function') return text();
  return String(text || '').replace(/\{model\}/g, outpaintModelName());
}

const OUTPAINT_FIELD_TOOLTIPS = {
  target_aspect:
    'Shape of the expanded canvas. The cropped source is fitted inside it and {model} generates the new pillarbox or letterbox regions.',
  target_height:
    'Requested delivery height. Source keeps the source height; numbered choices set a preset height; Custom reveals a numeric field. {model} may render at a nearby model-safe multiple of 32 before Recomposition scales to the requested size.',
  offset_x:
    'Shift the fitted source horizontally before outpainting. Positive values move it right and create more room on the left; negative values move it left. Chunks inherit this unless overridden.',
  offset_y:
    'Shift the fitted source vertically before outpainting. Positive values move it down and create more room above; negative values move it up. Chunks inherit this unless overridden.',
  chunk_seconds:
    'Approximate duration sent to the model in each job. Longer chunks improve continuity and create fewer joins but use more VRAM; 0 sends the whole clip at once. Wan VACE caps chunks at 161 frames (6.7s at 24 fps, fewer above 720p) and uses the full value again when you switch back to LTX. Changing the chunk layout keeps guide frames on the same picture.',
  overlap_frames:
    'Frames repeated between neighbouring chunks to give each join temporal context. They are trimmed during stitching, so they do not lengthen the finished video. Wan VACE always overlaps by at least 13 frames, the finished frames each chunk continues from.',
  generation_mask_overlap:
    'Extend the generation mask this many pixels beneath the protected source edge. A small overlap helps the mask survive {model}\'s spatial compression; too much can make edge objects get regenerated, changed, or omitted. Default: 8.',
  mask_blend_dilation:
    'How far the Laplacian seam blend reaches into the protected source when the generated plate is assembled. Higher values soften a hard join but can create halos or ghosting. Default: 2.',
  frame_patch_retries:
    'When {model} leaves a frame patch unfilled, re-render the chunk with a new seed and take only those patches from the new render. Each retry renders the whole chunk again, so it can add a long wait. At 0, unfilled patches are listed in the log and Recomposition leaves the original picture on those frames. Default: 0.',
  seed_qwen_guides:
    'Generate a Qwen-outpainted guide frame at every detected shot change before {model} renders. Use this when {model} returns the original black bars. It is slower, but helps stubborn shots begin from an already-filled frame.',
  outpaint_all_black_regions:
    'Treat every near-black region as an outpaint target instead of protecting black pixels inside the source. Useful for mixed-size footage or changing bars, but it can also replace genuine shadows, silhouettes, or black objects.',
  black_mask_threshold:
    'Maximum pixel brightness treated as black when Outpaint all black regions is enabled. Raise it only when encoded bars are dark grey rather than true black; higher values risk selecting real picture detail.',
  prompt: () => (outpaintUsesMaskedModel()
    ? `Instruction used for every ${outpaintModelName()} chunk. Describe the scene, period, lighting, or style the generated sides should show. ARP removes the word "outpaint" before sending it, because ${outpaintModelName()} reads it as a request to paint.` +
      (settings('outpaint').outpaint_model === 'h3' ? ' If nothing else is left, ARP asks H3 for a plain continuation of the scene.' : '')
    : 'Instruction used for every LTX outpaint chunk. Keep the word "outpaint" in it so the IC-LoRA activates; add scene, period, lighting, or style guidance when the generated sides need direction.'),
  negative_prompt: () => (outpaintUsesMaskedModel()
    ? `${outpaintModelName()} runs without classifier-free guidance, so negative text has no effect. It is kept for when you switch back to an LTX model.`
    : 'Details and failure modes LTX should avoid in every chunk. Chunk-specific negative text is appended to this global list.'),
  edge_left:
    'Signed left-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
  edge_right:
    'Signed right-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
  edge_top:
    'Signed top-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
  edge_bottom:
    'Signed bottom-edge adjustment. Negative values trim source pixels; positive values reserve extra canvas for {model} to generate. The selected target aspect remains unchanged.',
};

function fieldDescription(stageKey, key) {
  const text = FIELD_DESCRIPTIONS[`${stageKey}.${key}`] || FIELD_DESCRIPTIONS[key] || '';
  return stageKey === 'outpaint' ? outpaintHelpText(text) : text;
}

function fieldTooltip(stageKey, key) {
  return stageKey === 'outpaint' ? outpaintHelpText(OUTPAINT_FIELD_TOOLTIPS[key]) : '';
}

function tooltipTitle(tooltip) {
  return tooltip ? ` title="${esc(tooltip)}"` : '';
}

function fieldHelpHtml(help) {
  return help ? `<small class="field-help">${esc(help)}</small>` : '';
}

function fieldHtml(st, field, opts = {}) {
  const [key, label, kind, defaultValue] = field;
  const value = settings(st.key)[key] ?? defaultValue ?? '';
  const help = fieldDescription(st.key, key);
  const tooltip = fieldTooltip(st.key, key);
  const title = tooltipTitle(tooltip);
  const disabledAttr = opts.disabled ? ' disabled' : '';
  const placeholderAttr = opts.placeholder ? ` placeholder="${esc(opts.placeholder)}"` : '';
  const blocked = state.blocked_choices?.[st.key]?.[key] || {};
  const note = opts.note || (blocked[value] ? `Not permitted for commercial use: ${blocked[value]}.` : '');
  const inlineNote = note ? `<small class="field-inline-note">${esc(note)}</small>` : '';
  const wrap = body => (opts.disabled || note)
    ? `<div class="field-group${opts.disabled ? ' field-disabled' : ''}">${body}</div>`
    : body;

  if (st.key === 'outpaint' && key === 'target_height') {
    return outpaintHeightFieldHtml(label, kind, value, tooltip) + fieldHelpHtml(help);
  }
  if (kind.startsWith('select:')) return wrap(selectFieldHtml(key, label, kind, value, tooltip, { ...opts, blocked }) + inlineNote + fieldHelpHtml(help));
  if (kind.startsWith('range:')) return wrap(rangeFieldHtml(key, label, kind, value, tooltip) + inlineNote + fieldHelpHtml(help));
  if (kind === 'checkbox') return wrap(checkboxFieldHtml(key, label, value, help, tooltip) + inlineNote);

  const input = `
    <input data-field="${key}" data-kind="${kind}" type="${kind === 'number' ? 'number' : 'text'}" step="any" value="${esc(value)}"${placeholderAttr}${disabledAttr}${title}>
  `;

  if (['file', 'folder', 'save', 'sound'].includes(kind)) {
    return wrap(`
      <label${title}>${label}</label>
      <div class="field-row">
        ${input}
        <button type="button" onclick="browseField('${st.key}','${key}','${kind}')"${disabledAttr}>Browse</button>
        ${kind === 'sound' && value ? `<button type="button" onclick="clearField('${st.key}','${key}')">Remove</button>` : ''}
      </div>
      ${inlineNote}
      ${fieldHelpHtml(help)}
    `);
  }

  return wrap(`<label${title}>${label}</label>${input}${inlineNote}${fieldHelpHtml(help)}`);
}

function outpaintHeightFieldHtml(label, kind, value, tooltip = '') {
  const options = kind.slice(7).split('|');
  const presets = options.filter(option => option !== 'custom');
  const storedHeight = String(value || 'source');
  const isCustom = !presets.includes(storedHeight);
  const selectedMode = isCustom ? 'custom' : storedHeight;
  const remembered = String(settings('outpaint').custom_target_height || '960');
  const customHeight = isCustom && /^\d+$/.test(storedHeight) ? storedHeight : remembered;
  const optionHtml = options
    .map(option => `<option value="${esc(option)}" ${selectedMode === option ? 'selected' : ''}>${esc(selectOptionLabel('target_height', option))}</option>`)
    .join('');
  const title = tooltipTitle(tooltip);
  return `
    <label${title}>${label}</label>
    <select id="outpaintTargetHeightMode"${title} onchange="selectOutpaintHeightMode(this.value)">${optionHtml}</select>
    <input id="outpaintTargetHeightValue" data-field="target_height" type="hidden" value="${esc(storedHeight)}">
    <div id="outpaintCustomHeightField" class="custom-height-field ${isCustom ? '' : 'hidden'}">
      <label for="outpaintCustomHeightInput">Custom output height (px)</label>
      <input
        id="outpaintCustomHeightInput"
        data-field="custom_target_height"
        data-kind="number"
        type="number"
        min="64"
        max="4320"
        step="2"
        value="${esc(customHeight)}"
        onchange="syncCustomOutpaintHeight(this.value)"
      >
      <small class="field-help">${outpaintModelName()} renders at the nearest model-safe multiple of 32, then Recomposition restores this requested delivery height.</small>
    </div>
  `;
}

function normalizedCustomOutpaintHeight(value) {
  const parsed = Math.round(Number(value));
  if (!Number.isFinite(parsed)) return 960;
  return Math.max(64, Math.min(4320, parsed));
}

function syncCustomOutpaintHeight(value) {
  const height = normalizedCustomOutpaintHeight(value);
  const input = document.getElementById('outpaintCustomHeightInput');
  const target = document.getElementById('outpaintTargetHeightValue');
  if (input) input.value = String(height);
  if (target) target.value = String(height);
}

async function selectOutpaintHeightMode(mode) {
  const customField = document.getElementById('outpaintCustomHeightField');
  const customInput = document.getElementById('outpaintCustomHeightInput');
  const target = document.getElementById('outpaintTargetHeightValue');
  if (!target) return;

  if (mode === 'custom') {
    customField?.classList.remove('hidden');
    syncCustomOutpaintHeight(customInput?.value || '960');
    customInput?.focus();
  } else {
    customField?.classList.add('hidden');
    target.value = mode;
  }
  await saveStage('outpaint', false);
}

// Measured against a known original these hardly help; a project that already uses one still sees it.
const RETIRED_OPTIONS = { denoise_method: 'bm3d', deflicker_method: 'ffmpeg_median' };

function selectFieldHtml(key, label, kind, value, tooltip = '', opts = {}) {
  const isSelected = option => value === option || (option === 'farneback_3f' && (value === 'temporal' || value === ''));
  const options = kind.slice(7).split('|')
    .filter(option => RETIRED_OPTIONS[key] !== option || value === option)
    .map(option => {
      const reason = opts.blocked?.[option];
      return `<option value="${esc(option)}" ${isSelected(option) ? 'selected' : ''}${reason ? ` disabled title="${esc(reason)}"` : ''}>${esc((key === 'method' && METHOD_IN_WORDS[option]) || selectOptionLabel(key, option))}${reason ? ' (not for commercial use)' : ''}</option>`;
    })
    .join('');
  const title = tooltipTitle(tooltip);
  const disabledAttr = opts.disabled ? ' disabled' : '';
  const realName = key === 'method' && METHOD_IN_WORDS[value] ? `<small class="field-help expert-only">${esc(selectOptionLabel(key, value))}</small>` : '';
  return `<label${title}>${label}</label><select data-field="${key}"${disabledAttr}${title}>${options}</select>${realName}`;
}

/* What a method does, for the choice on the step's page. Its real name stands below, under "Advanced settings". */
const METHOD_IN_WORDS = {
  ddcolor: 'ARP chooses the colours (commercial use allowed)',
  qwen: 'By your words and the Color Bible',
  qwen21: 'By your words, newer method',
  openai: 'On the internet, by OpenAI (costs money)',
  osi_masked_lab: 'Adds only colour (commercial use allowed)',
  deepexemplar: 'From the first coloured still, older method',
  colormnet: 'From the first coloured still, newer method',
  cmnet2: 'From all coloured stills of a shot',
  both: 'Both methods that use the first coloured still',
  ltx: 'Paints colour and brightness anew',
  flashvsr: 'Fast',
  seedvr2: 'Better, needs much graphics memory',
  ltx25: 'Invents details, double size',
  ltx25cq: 'Paints details anew, can change faces',
};

function selectOptionLabel(key, option) {
  if (key === 'defect_detector' || key === 'detector') {
    if (option === 'farneback_3f' || option === 'temporal') return 'Farneback 3F (optical flow consensus)';
    if (option === 'dis_flow' || option === 'dis') return 'DIS Flow (fast optical flow)';
    if (option === 'ridge' || option === 'multiscale_ridge') return 'Temporal Ridge (vertical scratches)';
    if (option === 'consensus_5f' || option === 'median_5f') return 'Consensus 5F (5-frame median)';
    if (option === 'legacy' || option === 'spatial_scratch') return 'Legacy (single-frame spatial)';
  }
  if (key === 'deflicker_method' && option === 'arp') return 'ARP Conservative';
  if (['denoise_method', 'deflicker_method'].includes(key) && option === 'motion') return 'Along the motion (recommended)';
  if (key === 'deflicker_method' && option === 'ffmpeg_median') return 'FFmpeg Median (experimental)';
  if (key === 'deflicker_method' && option === 'ffmpeg_am') return 'FFmpeg Arithmetic Mean (experimental)';
  if (key === 'deflicker_method' && option === 'localized_research') return 'Localized · short experiment (at most 240 frames)';
  if (key === 'deflicker_method' && option === 'localized_stream') return 'Localized · whole film (experimental)';
  if (key === 'detector' && option === 'motion_check') return 'Motion check (recommended)';
  if (key === 'repair' && option === 'motion_fill') return 'From the neighbouring pictures';
  if (key === 'repair' && option === 'telea') return 'From the surroundings (Telea)';
  if (key === 'denoise_method' && option === 'hqdn3d') return 'Fast (hqdn3d)';
  if (key === 'denoise_method' && option === 'nlmeans') return 'Thorough (NLMeans)';
  if (key === 'denoise_method' && option === 'bm3d') return 'Very thorough, slow (BM3D)';
  if (['enhancement_method', 'detail_method'].includes(key) && option === 'unsharp') return 'Edges (unsharp mask)';
  if (['enhancement_method', 'detail_method'].includes(key) && option === 'cas') return 'By contrast (CAS)';
  if (['enhancement_method', 'detail_method'].includes(key) && option === 'multiscale') return 'Fine and coarse edges (multiscale)';
  if (['enhancement_method', 'detail_method'].includes(key) && option === 'richardson_lucy') return 'Against blur (Richardson-Lucy)';
  if (key === 'compute' && option === 'local') return 'This computer';
  if (key === 'sound_original' && option === 'replace') return 'Replace it with my sound';
  if (key === 'sound_original' && option === 'mix') return 'Keep it and mix my sound in';
  if (key === 'sound_end' && option === 'once') return 'Quiet after it';
  if (key === 'sound_end' && option === 'repeat') return 'Repeat it until the film ends';
  if (key === 'compute' && option === 'runpod') return 'RunPod cloud worker';
  if (key === 'outpaint_model' && option === 'official') return '2.3 - Official LoRA';
  if (key === 'outpaint_model' && option === 'ltx25') return '2.5 - Official LoRA';
  if (key === 'outpaint_model' && option === 'oumoumad') return '2.3 - Oumoumad LoRA';
  if (key === 'outpaint_model' && option === 'wanvace') return 'Wan 2.1 VACE (14B) - experimental';
  if (key === 'outpaint_model' && option === 'h3') return 'MiniMax H3 - experimental, licence required';
  if (key === 'generation_fps' && option === '24') return '24 fps (recommended)';
  if (key === 'generation_fps' && option === '24-fast') return '24 fps fast (original frames only)';
  if (key === 'generation_fps' && option === 'source') return 'Source frame rate';
  if (key === 'method' && option === 'flashvsr') return 'FlashVSR';
  if (key === 'method' && option === 'seedvr2') return 'SeedVR2';
  if (key === 'method' && option === 'ltx25') return 'LTX 2.5 Pixel Spatial (2x IC-LoRA)';
  if (key === 'method' && option === 'ltx25cq') return 'LTX 2.5 CQ Enhancer (generative restore)';
  if (key === 'cq_finish' && option === 'flashvsr') return 'FlashVSR';
  if (key === 'cq_finish' && option === 'seedvr2') return 'SeedVR2';
  if (key === 'cq_finish' && option === 'ltx25') return 'LTX 2.5 Pixel Spatial (2x IC-LoRA)';
  if (key === 'cq_finish' && option === 'lanczos') return 'Lanczos resize (no AI)';
  if (key === 'cq_finish' && option === 'none') return 'None (keep CQ size)';
  if (key === 'cq_base' && option === 'distilled') return 'Distilled (installed, faster)';
  if (key === 'cq_base' && option === 'dev') return 'Dev + distilled LoRA 0.5 (author recipe, +25 GB)';
  if (key === 'cq_colour' && option === 'model') return 'Use CQ’s colour';
  if (key === 'cq_colour' && option === 'source') return 'Keep source colour (CQ luma only)';
  if (key === 'cq_frame_rate' && option === 'resample') return 'Resample to 30 fps (author recipe)';
  if (key === 'cq_frame_rate' && option === 'retime') return 'Retime original frames to 30 fps';
  if (key === 'repair_device' && option === 'auto') return 'Auto (prefer GPU)';
  if (key === 'repair_device' && option === 'cuda') return 'NVIDIA GPU (CUDA)';
  if (key === 'repair_device' && option === 'cpu') return 'CPU';
  if (key === 'method' && option === 'ddcolor') return 'DDColor (local Apache-2.0)';
  if (key === 'method' && option === 'qwen') return 'Qwen 2511 (local)';
  if (key === 'method' && option === 'qwen21') return 'Qwen-Image-2.1 (local, non-commercial)';
  if (key === 'method' && option === 'openai') return 'OpenAI API (cloud)';
  if (key === 'reference_runner' && option === 'guided_only') return 'Guided only (use selected Method)';
  if (key === 'reference_runner' && option === 'auto') return 'Auto (DDColor draft if no Color Bible entities)';
  if (key === 'reference_runner' && option === 'ddcolor_only') return 'DDColor only (force Apache-2.0 drafts)';
  if (key === 'ddcolor_model' && option === 'piddnad/ddcolor_modelscope') return 'DDColor ModelScope (ConvNeXt-L, recommended)';
  if (key === 'ddcolor_model' && option === 'piddnad/ddcolor_paper_tiny') return 'DDColor Paper Tiny (ConvNeXt-T, fast)';
  if (key === 'ddcolor_model' && option === 'piddnad/ddcolor_artistic') return 'DDColor Artistic (ConvNeXt-L, vivid)';
  if ((key === 'method' || key === 'colorization_method') && option === 'osi_masked_lab') return 'OSI Masked LAB (local, commercial-safe)';
  if ((key === 'method' || key === 'colorization_method') && option === 'cmnet2') return 'CMNET2 (multi-reference)';
  if ((key === 'method' || key === 'colorization_method') && option === 'ltx') return 'LTX Colorizer (redraws brightness)';
  if ((key === 'method' || key === 'colorization_method') && option === 'colormnet') return 'ColorMNet (single reference)';
  if ((key === 'method' || key === 'colorization_method') && option === 'deepexemplar') return 'Deep Exemplar (single reference)';
  if (key === 'colorization_method' && option === 'openai') return 'OpenAI Cloud';
  if (key === 'segmenter' && option === 'sam21') return 'SAM 2.1 (Apache-2.0, default)';
  if (key === 'segmenter' && option === 'samurai') return 'SAMURAI (Kalman SAM 2.1, Apache-2.0)';
  if (key === 'segmenter' && option === 'edgetam') return 'Meta EdgeTAM (fast VOS, Apache-2.0)';
  if (key === 'segmenter' && option === 'cutie') return 'Cutie VOS (object memory, MIT)';
  if (key === 'segmenter' && option === 'grounded_sam2') return 'Grounded-SAM-2 (Text + SAM 2.1, Apache-2.0)';
  if (key === 'segmenter' && option === 'rf_detr_seg') return 'RF-DETR-Seg (real-time instance, Apache-2.0)';
  if (key === 'segmenter' && option === 'videomama') return 'VideoMaMa (video matting, Non-Commercial)';
  if (key === 'segmenter' && option === 'sam3') return 'SAM 3 (Meta SAM License — Non-Commercial / Benchmark Only)';
  if (key === 'segmenter' && option === 'sam31') return 'SAM 3.1 (Meta SAM License — Non-Commercial / Benchmark Only)';
  if (key === 'image_segmenter' && option === 'evf_sam2') return 'EVF-SAM-2 (Text Prompt Still, Apache-2.0)';
  if (key === 'image_segmenter' && option === 'florence2') return 'Florence-2 (Text Referring Seg, MIT)';
  if (key === 'image_segmenter' && option === 'birefnet') return 'BiRefNet / BiRefNet_lite (Sharp Foreground, MIT)';
  if (key === 'image_segmenter' && option === 'mask2former') return 'Mask2Former (Panoptic Scene Classes, Non-Commercial weights)';
  if (key === 'image_segmenter' && option === 'oneformer') return 'OneFormer (Universal Panoptic / Instance, MIT)';
  if (key === 'image_segmenter' && option === 'grounding_dino') return 'Grounding DINO (Open-Vocab Boxes, Apache-2.0)';
  if (key === 'image_segmenter' && option === 'rf_detr_seg') return 'RF-DETR-Seg (Real-Time Instance Still, Apache-2.0)';
  if (key === 'image_segmenter' && option === 'sam21_image') return 'SAM 2.1 Single-Image (Points / Boxes, Apache-2.0)';
  if (key === 'image_segmenter' && option === 'sam3_image') return 'SAM 3 Still-Image (Non-Commercial — Meta SAM License)';
  if (key === 'image_segmenter' && option === 'sam31_image') return 'SAM 3.1 Still-Image (Non-Commercial — Meta SAM License)';
  if (key === 'target_height' && option === 'source') {
    const resolution = (state.source_info && state.source_info.resolution) || '';
    const match = String(resolution).match(/x(\d+)/i);
    return match ? `Source height (${match[1]}p)` : 'Source height';
  }
  if (key === 'target_height' && /^\d+$/.test(option)) return `${option}p`;
  if (key === 'target_height' && option === 'custom') return 'Custom';
  if (key === 'processing_height' && option === 'source') return 'Original / source';
  if (key === 'processing_height' && /^\d+$/.test(option)) return `${option}p max height`;
  return option;
}

const RANGE_FIELD_UNITS = {
  chunk_seconds: ' s',
  edge_left: ' px',
  edge_right: ' px',
  edge_top: ' px',
  edge_bottom: ' px',
  feather_pixels: ' px',
  saturation: '%',
  color_opacity: '%',
  color_luminance: '%',
  ltx_chunk_seconds: ' s',
  sound_gain_db: ' dB',
  sound_fade: ' s',
};

const RANGE_NUDGE_FIELDS = new Set(['chunk_seconds', 'source_fidelity', 'edge_left', 'edge_right', 'edge_top', 'edge_bottom', 'feather_pixels', 'saturation', 'temperature', 'color_opacity', 'color_luminance']);

function rangeDisplayValue(key, value) {
  const number = Number(value);
  // 2500 to 9500 Kelvin, 6500 is neutral. The number itself stands beside the buttons, under "Advanced settings".
  if (key === 'temperature') {
    if (number === 6500) return 'neutral';
    return number < 6500 ? `${Math.ceil((6500 - number) / 40)}% warmer` : `${Math.ceil((number - 6500) / 30)}% cooler`;
  }
  if (key === 'osi_anchor_strength') return `${Math.round(number * 100)}%`;
  const shown = Number.isFinite(number) && Number.isInteger(number) ? String(number) : String(value);
  return shown + (RANGE_FIELD_UNITS[key] || '');
}

function rangeFieldHtml(key, label, kind, value, tooltip = '') {
  const [min, max, step] = kind.slice(6).split('|');
  const hasNudge = RANGE_NUDGE_FIELDS.has(key);
  const nudgeAmount = step || '1';
  const title = tooltipTitle(tooltip);
  const controls = hasNudge ? `
    <div class="pixel-nudge-row${key === 'temperature' ? ' expert-only' : ''}">
      <button type="button" onclick="nudgeRangeField('${key}',-1)">-${esc(nudgeAmount)}</button>
      <input
        id="${key}Input"
        class="pixel-input"
        type="number"
        min="${esc(min)}"
        max="${esc(max)}"
        step="${esc(step || '1')}"
        value="${esc(value)}"
        onchange="setRangeFieldValue('${key}',this.value,true)"
      >
      <button type="button" onclick="nudgeRangeField('${key}',1)">+${esc(nudgeAmount)}</button>
    </div>
  ` : '';
  return `
    <label${title}>${label}: <span id="${key}Value">${esc(rangeDisplayValue(key, value))}</span></label>
    <input
      id="${key}Range"
      data-field="${key}"
      data-kind="${kind}"
      type="range"
      min="${esc(min)}"
      max="${esc(max)}"
      step="${esc(step || '1')}"
      value="${esc(value)}"
      oninput="setRangeFieldValue('${key}',this.value,false)"
      ${title}
    >
    ${controls}
  `;
}

const CHECKBOX_DESCRIPTIONS = {
  h3_license_confirmed:
    'MiniMax H3\'s open-weight licence does not cover the EU, UK, South Korea or USA. Tick this only if you are outside those regions or MiniMax has granted you a licence (platform.minimax.io/h3-license). ARP will not download or run H3 until it is ticked.',
  h3_pdd:
    'Use Alibaba PAI\'s official PDD 8-step distillation (Wan2GP\'s "PDD 8-Step") instead of 20 full steps: about 2.5x faster, with guidance built in. Distillation can loosen how closely the model keeps the original picture, so compare against a full-step render. Adds a 1.4 GB download.',
  seed_qwen_guides:
    'Use this if {model} does not outpaint the source material (it hands back the black bars). ' +
    'Before each chunk renders, a guide frame is generated at every detected shot change with ' +
    'Qwen Image Edit ("Replace the black bars.") and fed to {model} as the anchor for that shot, so ' +
    'it extends from a filled frame instead of copying the bars. Slower, but reliable on stubborn clips.',
  outpaint_all_black_regions:
    "Don't expand the canvas, just paint over all pure black areas. Use this when the region to be extended changes, e.g. you have mixed-size footage in your clip.",
  reference_half_res:
    'LTX sees the source clip as a second video alongside the one it paints, which doubles the work. ' +
    'This feeds that reference at half resolution: about twice as fast. Both outpaint LoRAs were trained ' +
    'on a full-resolution reference, and in testing Oumoumad ignored a half-resolution one and invented a ' +
    'different scene. Only for LoRAs trained on a downscaled reference. Needs a canvas that is a multiple of 64 px.',
  frozen_reference:
    'Experimental. The source reference normally attends to the frames being painted at every step. ' +
    'With this on it attends only to itself, so ARP works it out once and reuses it on later steps ' +
    '(about 40% faster sampling when the cache fits in RAM). In testing the outpaint LoRAs then left ' +
    'the bars black: they need that two-way attention. A 20 s 720p chunk also needs ~21 GB of RAM per prompt for the cache.',
};

function checkboxFieldHtml(key, label, value, help = '', tooltip = '') {
  const description = tooltip || outpaintHelpText(CHECKBOX_DESCRIPTIONS[key]);
  if (description) {
    return `
      <label class="checkbox-feature" title="${esc(description)}">
        <input data-field="${key}" data-kind="checkbox" type="checkbox" ${value === 'true' ? 'checked' : ''}>
        <span class="checkbox-feature-text">
          <strong>${esc(label)}</strong>
        </span>
      </label>
    `;
  }
  if (help) {
    return `
      <label class="checkbox-described">
        <input data-field="${key}" data-kind="checkbox" type="checkbox" ${value === 'true' ? 'checked' : ''}>
        <span class="checkbox-described-text">
          <strong>${esc(label)}</strong>
          <small>${esc(help)}</small>
        </span>
      </label>
    `;
  }
  return `
    <label class="checkbox-field">
      <input data-field="${key}" data-kind="checkbox" type="checkbox" ${value === 'true' ? 'checked' : ''}>
      ${esc(label)}
    </label>
  `;
}

function setRangeFieldValue(key, value, save = false) {
  const range = document.getElementById(`${key}Range`);
  if (!range) return;
  const min = Number(range.min || 0);
  const max = Number(range.max || value);
  const step = Number(range.step || 1);
  let next = Number(value);
  if (!Number.isFinite(next)) next = Number(range.value || 0);
  next = Math.max(min, Math.min(max, Math.round(next / step) * step));
  range.value = String(next);
  const label = document.getElementById(`${key}Value`);
  if (label) label.textContent = rangeDisplayValue(key, range.value);
  const input = document.getElementById(`${key}Input`);
  if (input) input.value = range.value;
  if (save) range.dispatchEvent(new Event('change', { bubbles: true }));
}

function nudgeRangeField(key, delta) {
  const range = document.getElementById(`${key}Range`);
  if (!range) return;
  const step = Number(range.step || 1);
  setRangeFieldValue(key, Number(range.value || 0) + Number(delta || 0) * step, true);
}

function aspectPreviewHtml(st) {
  if (st.key !== 'outpaint') return '';

  const img = state.aspect_preview;
  const mask = state.custom_outpaint_mask || {};
  const outputs = (state.expected_outputs && state.expected_outputs.outpaint) || [];
  const range = aspectPreviewRange();

  return `
    <h3>Target Preview</h3>
    <div class="aspect-preview-frame">
      ${img ? `<img id="aspectPreviewImg" src="${media(img)}" alt="Target aspect preview">` : '<p>Choose source material on the Overview tab to preview the target frame.</p>'}
      ${img && outpaintMaskPreviewSource(mask) ? `<canvas id="outpaintMaskPreviewOverlay" data-mask-src="${esc(outpaintMaskPreviewSource(mask))}" aria-label="Custom outpaint mask overlay"></canvas><span class="outpaint-mask-preview-badge">Custom mask</span>` : ''}
    </div>
    ${range.duration ? aspectPreviewSlider(range) : ''}
    ${shotOutputList(outputs, null)}
  `;
}

// The mask is keyed by outpaint geometry, so its URL changes whenever the trim or
// extend values do. Deriving it in one place keeps a first render and a later in-place
// refresh from disagreeing about which file the overlay is showing.
function outpaintMaskPreviewSource(mask) {
  const current = mask || state.custom_outpaint_mask || {};
  if (!current.exists || !current.path) return '';
  return media(current.path) + '&t=' + (current.mtime || Date.now());
}

// Reconcile the overlay, the badge, and the mask buttons with the current state
// without redrawing the tab. Auto Trim replaces the geometry in place, which can mean
// the painted mask now lives at a different path, at no path at all, or at one the
// page has no canvas for yet.
function syncOutpaintMaskPreview() {
  const mask = state.custom_outpaint_mask || {};
  const source = outpaintMaskPreviewSource(mask);
  const frame = document.querySelector('.aspect-preview-frame');
  const hasPreview = !!document.getElementById('aspectPreviewImg');
  let canvas = document.getElementById('outpaintMaskPreviewOverlay');
  let badge = document.querySelector('.outpaint-mask-preview-badge');

  if (!source || !frame || !hasPreview) {
    canvas?.remove();
    badge?.remove();
  } else {
    if (!canvas) {
      canvas = document.createElement('canvas');
      canvas.id = 'outpaintMaskPreviewOverlay';
      canvas.setAttribute('aria-label', 'Custom outpaint mask overlay');
      frame.appendChild(canvas);
    }
    if (!badge) {
      badge = document.createElement('span');
      badge.className = 'outpaint-mask-preview-badge';
      badge.textContent = 'Custom mask';
      frame.appendChild(badge);
    }
    canvas.dataset.maskSrc = source;
    hydrateOutpaintMaskPreview();
  }

  const edit = document.getElementById('outpaintMaskEditButton');
  if (edit) edit.textContent = `${mask.exists ? 'Edit' : 'Create'} Mask`;
  const clear = document.getElementById('outpaintMaskClearButton');
  if (clear) clear.disabled = !mask.exists;
}

function hydrateOutpaintMaskPreview() {
  const canvas = document.getElementById('outpaintMaskPreviewOverlay');
  if (!canvas) return;
  const source = canvas.dataset.maskSrc || '';
  if (!source || canvas.dataset.loadedSrc === source) return;
  const image = new Image();
  image.onload = () => {
    const base = document.getElementById('aspectPreviewImg');
    const paint = () => {
      if (!canvas.isConnected || canvas.dataset.maskSrc !== source) return;
      // The saved mask uses LTX's factor-safe working size (for example
      // 1280x704), while the preview uses the requested delivery aspect
      // (1280x720). Stretch back to the preview dimensions exactly as the
      // editor does, so painted corners stay registered with the picture.
      canvas.width = Math.max(1, base?.naturalWidth || image.naturalWidth);
      canvas.height = Math.max(1, base?.naturalHeight || image.naturalHeight);
      const ctx = canvas.getContext('2d');
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0, canvas.width, canvas.height);
      const pixels = ctx.getImageData(0, 0, canvas.width, canvas.height);
      for (let i = 0; i < pixels.data.length; i += 4) {
        const selected = Math.max(pixels.data[i], pixels.data[i + 1], pixels.data[i + 2]) >= 16;
        pixels.data[i] = 224;
        pixels.data[i + 1] = 92;
        pixels.data[i + 2] = 73;
        pixels.data[i + 3] = selected ? 170 : 0;
      }
      ctx.putImageData(pixels, 0, 0);
      canvas.dataset.loadedSrc = source;
    };
    if (base && !base.complete) base.addEventListener('load', paint, {once: true});
    else paint();
  };
  image.src = source;
}

function aspectPreviewRange() {
  const sourceDuration = parseDuration((state.source_info && state.source_info.duration) || '0');
  const section = state.source_section || {};
  const start = Number(section.enabled ? section.start : 0) || 0;
  const end = Number(section.enabled ? section.end : sourceDuration) || sourceDuration;
  return {
    start,
    end: Math.max(start, end),
    value: section.enabled ? start : Math.min(10, sourceDuration),
    duration: Math.max(0, end - start),
  };
}

function aspectPreviewSlider(range) {
  return `
    <label>Preview time: <span id="aspectPreviewLabel">${formatSeconds(range.value)}</span></label>
    <input id="aspectPreviewTime" type="range" min="${range.start}" max="${range.end}" step="0.041" value="${range.value}" oninput="updateAspectPreview(this.value)">
  `;
}

function outpaintOverlapWarning(s) {
  const warnings = [];
  // Wan and H3 drop the trigger word and continue across a long overlap, so these are LTX-only.
  const wan = ['wanvace', 'h3'].includes(s.outpaint_model);
  if (wan) {
    warnings.push(`${outpaintModelName()} is experimental: on real archive footage it painted unusable surroundings (Wan framed the picture with borders and panels; H3 invented unrelated objects and people). 2.3 - Oumoumad LoRA is recommended.`);
  }
  if (!wan && !String(s.prompt || '').toLowerCase().includes('outpaint')) {
    warnings.push('The global Outpainting prompt does not contain "outpaint". The LTX IC-LoRA usually needs that word to activate.');
  }
  const overlap = Number(s.overlap_frames ?? 8);
  const chunkSeconds = Number(s.chunk_seconds ?? 20);
  if (!wan && Number.isFinite(overlap) && overlap < 8) {
    warnings.push('Overlap below 8 frames can cause held-frame seams if LTX returns short chunks. 8 or 9 frames is recommended.');
  }
  // Wan chunks are capped at 161 frames anyway, so short chunks are expected there.
  if (!wan && Number.isFinite(chunkSeconds) && chunkSeconds > 0 && chunkSeconds < 10) {
    warnings.push('Short chunks create many separate LTX jobs and can make outpainting dramatically slower. Use around 20 seconds unless a shot needs special handling.');
  }
  if (!warnings.length) return '';

  return `<div class="inline-warning">${warnings.map(esc).join('<br>')}</div>`;
}

function shotOutputList(paths, limit) {
  if (!paths.length) return '';

  const shown = limit ? paths.slice(0, limit) : paths;
  const items = shown.map(path => `<li>${esc(path)}</li>`).join('');
  const remainder = limit && paths.length > limit ? `<li>${paths.length - limit} more...</li>` : '';

  return `<h3>Output Path</h3><ul class="output-list">${items}${remainder}</ul>`;
}

function fileRow(st, file) {
  const thumb = file.preview ? `<img class="file-thumb" src="${media(file.preview)}" alt="">` : '';
  const emptyClass = thumb ? '' : 'no-thumb';

  return `
    <div class="file ${emptyClass}" onclick="selected['${st.key}']='${esc(file.path)}';draw()">
      ${thumb}
      <div class="file-path">${esc(file.path)}</div>
    </div>
  `;
}

function drawStage(st) {
  const s = settings(st.key);
  const selectedFile = selected[st.key];
  const expected = (state.expected_outputs && state.expected_outputs[st.key]) || [];
  const sp = stageProgress(st.key);

  if (stepResultFirst(st.key)) return drawStepResult(st);
  if (st.key === 'denoise') return drawDenoise(st, s, expected, sp);
  if (st.key === 'deflicker') return drawDenoise(st, s, expected, sp);
  if (st.key === 'enhancement') return drawDenoise(st, s, expected, sp);
  if (st.key === 'detail') return drawDenoise(st, s, expected, sp);
  if (st.key === 'cleanup') return drawCleanup(st, s, expected, sp);
  if (st.key === 'stabilize') return drawDenoise(st, s, expected, sp);
  if (st.key === 'dust') return drawDust(st);
  if (st.key === 'outpaint') return drawOutpaint(st, s, expected, sp);
  if (st.key === 'audio') return drawAudio(st, expected, sp);

  document.getElementById('app').innerHTML = `
    <div class="grid">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${stageActionsHtml(st.key, `Run ${st.title}`)}
        ${st.fields.filter(f => isEssentialField(st.key, f)).map(f => fieldHtml(st, f)).join('')}
        ${advancedHtml(`
          ${st.fields.filter(f => !isEssentialField(st.key, f)).map(f => fieldHtml(st, f)).join('')}
          ${shotOutputList(expected, null)}
          ${stageCheckboxes(s)}
          <div class="command" id="cmd"></div>`)}
      </section>
      <section class="card files">
        <h3>Intermediate Files</h3>
        ${st.files.map(f => fileRow(st, f)).join('') || '<p>No files yet.</p>'}
      </section>
      <section class="card preview">
        ${aspectPreviewHtml(st)}
        <h3>${selectedFile ? esc(selectedFile) : 'Preview'}</h3>
        ${preview(selectedFile)}
      </section>
    </div>
  `;

  bindStageFields(st.key);
  showCommand(st.key);
}

function drawCleanup(st, s, expected, sp) {
  const comparison = state.cleanup_comparison || {};
  const diagnostics = state.cleanup_diagnostics || {};
  const d = diagnostics.deflicker;
  const prefs = typeof window !== 'undefined' ? (window.arpCleanupPanelPrefs || {}) : {};
  const analysisOpen = Boolean(prefs.analysis);
  const hasOutput = comparison.exists === 'true';
  const summary = d
    ? `<div class="cleanup-results-metrics" aria-label="What was changed?">
        <span><strong>${d.corrected}/${d.frames}</strong> frames corrected</span>
        <span><strong>${Number(d.max_gain_change_pct).toFixed(2)} %</strong> largest change</span>
        <span><strong>${Number(d.mean_abs_gain_change_pct).toFixed(2)} %</strong> average change</span>
        <span><strong>${d.cut_boundaries}</strong> cuts found</span>
      </div>`
    : ['ffmpeg_median', 'ffmpeg_am', 'localized_research', 'localized_stream'].includes(comparison.method) && comparison.exists === 'true'
      ? '<p class="cleanup-results-empty">The measured differences in brightness are below the videos. They say nothing about quality.</p>'
      : '<p class="cleanup-results-empty">No analysis yet.</p>';

  document.getElementById('app').innerHTML = `
    <div class="editor-page cleanup-editor-page" data-cleanup-density="${prefs.density === 'focus' ? 'focus' : 'compact'}">
      <aside class="card cleanup-settings-sidebar" aria-label="Clean Up settings">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        <div class="actions cleanup-primary-actions">
          <button class="primary" onclick="runStage('cleanup')" ${notNow()}>Run Clean Up</button>
          <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
        </div>
        ${cleanupLicenseWarning(s)}
        ${st.fields.map(f => fieldHtml(st, f)).join('')}
        ${shotOutputList(expected, null)}
        ${stageCheckboxes(s)}
        <div class="command" id="cmd"></div>
      </aside>
      <section class="card editor-viewer cleanup-workspace-viewer">
        <div class="cleanup-workspace-heading">
          <div class="cleanup-heading-title"><h2>Clean Up · comparison</h2></div>
          <button type="button" class="cleanup-density-button" data-cleanup-density-toggle
             aria-pressed="${prefs.density === 'focus' ? 'true' : 'false'}"
             aria-label="Switch to larger pictures and back">${prefs.density === 'focus' ? 'Compact view' : 'Large view'}</button>
        </div>
        ${diagnostics.ready ? `
          <section class="cleanup-results-overview" aria-label="What was changed?">
            <div class="cleanup-results-heading">
              <strong>What was changed?</strong>
              <span>${comparison.method === 'ffmpeg_median' ? 'FFmpeg Median' : comparison.method === 'ffmpeg_am' ? 'FFmpeg Arithmetic Mean' : ['localized_research', 'localized_stream'].includes(comparison.method) ? 'Localized · experimental' : comparison.method === 'arp' ? 'ARP Conservative' : 'Clean Up result'} · result</span>
            </div>
            ${summary}
            <details class="cleanup-diagnostics-fold" data-cleanup-fold="analysis" ${analysisOpen ? 'open' : ''}>
              <summary><strong>More values and masks</strong><span>Show details</span></summary>
              ${cleanupDiagnosticsHtml(diagnostics)}
            </details>
          </section>` : ''}
        ${cleanupComparisonHtml(comparison)}
      </section>
    </div>
  `;
  document.querySelectorAll('[data-cleanup-fold]').forEach(fold => {
    fold.addEventListener('toggle', () => {
      if (typeof window === 'undefined') return;
      const next = window.arpCleanupPanelPrefs || {};
      next[fold.dataset.cleanupFold] = fold.open;
      window.arpCleanupPanelPrefs = next;
    });
  });
  const densityButton = document.querySelector('[data-cleanup-density-toggle]');
  densityButton?.addEventListener('click', () => {
    const page = document.querySelector('.cleanup-editor-page');
    const expanded = page?.dataset.cleanupDensity !== 'focus';
    if (page) page.dataset.cleanupDensity = expanded ? 'focus' : 'compact';
    densityButton.setAttribute('aria-pressed', String(expanded));
    densityButton.textContent = expanded ? 'Compact view' : 'Large view';
    if (typeof window !== 'undefined') {
      const next = window.arpCleanupPanelPrefs || {};
      next.density = expanded ? 'focus' : 'compact';
      window.arpCleanupPanelPrefs = next;
    }
  });
  bindStageFields('cleanup');
  bindCleanupComparison();
  showCommand('cleanup');
}

function drawStabilization(st, s, expected, sp) {
  const comparison = state.stabilization_comparison || {};
  document.getElementById('app').innerHTML = `
    <div class="editor-page">
      <section class="card">
        <h2>${st.title}</h2>
        <p>${st.description}</p>
        ${progressHtml(sp.percent, sp.label)}
        ${st.fields.map(f => fieldHtml(st, f)).join('')}
        ${shotOutputList(expected, null)}
        ${stageCheckboxes(s)}
        <div class="actions">
          <button class="primary" onclick="runStage('stabilize')" ${notNow()}>Run Stabilization</button>
          <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
        </div>
        <div class="command" id="cmd"></div>
      </section>
      <section class="card editor-viewer">
        <h2>${esc(comparison.title || 'Stabilization Comparison')}</h2>
        ${stabilizationComparisonHtml(comparison)}
      </section>
    </div>
  `;

  bindStageFields('stabilize');
  bindVideoComparison('stabilizationCompareSlider');
  showCommand('stabilize');
}

function stabilizationComparisonHtml(comparison) {
  const before = comparison.source || '';
  const after = comparison.exists === 'true' ? comparison.output : '';
  if (!before || comparison.source_exists !== 'true') {
    return '<p class="shot-empty">Choose available source material on the Overview page. If Clean Up is enabled, run it before Stabilization.</p>';
  }
  if (!after) {
    return `
      <video src="${media(before)}" controls preload="metadata"></video>
      <p class="shot-empty">The synchronized before/after comparison will appear here when Stabilization finishes.</p>
    `;
  }
  return `
    <div class="comparison-player">
      <video class="compare-before" src="${media(before)}" controls preload="metadata"></video>
      <video class="compare-after" src="${media(after)}" muted preload="metadata"></video>
      <div class="compare-after-mask" style="width:50%"></div>
      <div class="compare-handle" style="left:50%"></div>
    </div>
    <input id="stabilizationCompareSlider" class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Stabilization before after split">
    ${frameInspectorHtml('stabilize')}
    <div class="source-info">
      <div><span>Before master</span><strong>${esc(comparison.master_source || before)}</strong></div>
      <div><span>After master</span><strong>${esc(comparison.master_output || after)}</strong></div>
    </div>
  `;
}

function cleanupLicenseWarning(s) {
  if (s.ai_descratch !== 'true') return '';
  return `
    <div class="inline-warning">
      <strong>AI DeScratch is non-commercial only.</strong>
      ProPainter's code and models use the NTU S-Lab License 1.0. Do not use this option for paid,
      monetised, or other commercial work unless you have separate written permission from the authors.
      <a href="https://github.com/sczhou/ProPainter/blob/main/LICENSE" target="_blank" rel="noopener">View licence</a>.
    </div>
  `;
}

function cleanupDiagnosticsHtml(diagnostics) {
  if (!diagnostics.ready) return '';
  const d = diagnostics.deflicker;
  const mask = diagnostics.defect_mask || '';
  const scratch = diagnostics.scratch_mask || '';
  const ffmpegSelected = ['ffmpeg_median', 'ffmpeg_am'].includes(state.cleanup_comparison?.method);
  const cards = d ? `
    <div class="cleanup-diag-metrics">
      <div><small>Corrected frames</small><strong>${d.corrected} / ${d.frames}</strong></div>
      <div><small>Largest correction</small><strong>${Number(d.max_gain_change_pct).toFixed(2)} %</strong></div>
      <div><small>Average correction</small><strong>${Number(d.mean_abs_gain_change_pct).toFixed(2)} %</strong></div>
      <div><small>Strength / limit</small><strong>${Number(d.strength).toFixed(2)} / ±${Number(d.limit_pct).toFixed(1)} %</strong></div>
      <div><small>Cuts found</small><strong>${d.cut_boundaries}</strong></div>
    </div>
    <h4>Brightness factor of each frame</h4>
    <div class="cleanup-gain-plot" role="group" aria-label="Measured deflicker corrections by frame">
      ${(d.samples || []).map(p => {
        const delta = 100 * (p.gain - 1);
        const height = Math.max(2, Math.min(100, 100 * Math.abs(delta) / Math.max(.01, d.limit_pct)));
        const direction = delta > 0 ? 'bright' : delta < 0 ? 'dark' : 'neutral';
        return `<button type="button" class="cleanup-gain-bar ${direction}"
          data-cleanup-frame="${p.frame}" style="--correction-height:${height.toFixed(1)}%"
          title="Frame ${p.frame + 1}: ${delta >= 0 ? '+' : ''}${delta.toFixed(2)}%" aria-label="Frame ${p.frame + 1}, brightness correction ${delta.toFixed(2)} percent"></button>`;
      }).join('')}
    </div>
    <div class="cleanup-diag-legend"><span>Teal: brighter</span><span>Orange: darker</span><span>Gray: unchanged</span></div>
    <p id="cleanupGainReadout" class="cleanup-diag-readout">Choose a bar or play the video to see the value of a frame.</p>
    ${d.sampled ? '<p class="shot-empty">In long videos only the strongest correction of each block is shown.</p>' : ''}
  ` : ffmpegSelected
    ? `<p class="shot-empty">FFmpeg gives no brightness factors. The chart of measured changes in brightness is directly below the videos.</p>`
    : `<p class="shot-empty">There is no frame report for this result, or Light Deflicker was off.</p>`;
  const maskBlock = mask ? `
    <h4>Defect mask over time (detection only)</h4>
    <video id="cleanupDiagMaskVideo" src="${media(mask)}" muted playsinline preload="metadata"></video>
    <p class="shot-empty">White marks possible damage. The mask changes no pixels and is not a DART repair. It runs roughly in step with the original video.</p>
  ` : '<p class="shot-empty">No defect mask for this run: deflickering alone makes none. For a mask, switch on "Detect film damage" and run it.</p>';
  return `<section class="cleanup-diagnostics" aria-label="Clean Up analysis">
    <h3>What was changed?</h3>
    ${cards}
    ${maskBlock}
    ${scratch ? `<p><a href="${media(scratch)}" target="_blank" rel="noopener">Open the saved AI DeScratch mask</a></p>` : ''}
    <p class="shot-empty">The values come from the saved report. They do not prove better picture quality.</p>
  </section>`;
}

function cleanupComparisonHtml(comparison) {
  const methodLabel = comparison.method === 'ffmpeg_median' ? 'FFmpeg Median' : comparison.method === 'ffmpeg_am' ? 'FFmpeg Arithmetic Mean' : ['localized_research', 'localized_stream'].includes(comparison.method) ? 'Localized · experimental' : comparison.method === 'arp' ? 'ARP Conservative' : 'Clean Up result';
  const before = comparison.source || '';
  const after = comparison.exists === 'true' ? comparison.output : '';
  if (!before || comparison.source_exists !== 'true') {
    return '<p class="shot-empty">Choose source material on the Overview page, then run Clean Up.</p>';
  }
  if (!after) {
    return `
      <section class="cleanup-unrendered-view">
        <div class="cleanup-side-heading"><strong>ORIGINAL</strong><span>Unchanged · no result yet</span></div>
        <video class="cleanup-source-video" src="${media(before)}" controls preload="metadata"></video>
        ${cleanupSourceInspectorHtml()}
      </section>
    `;
  }
  return `
    <div class="comparison-player" data-deflicker-method="${esc(comparison.method || 'off')}">
      <video class="compare-before" src="${media(before)}" controls preload="metadata"></video>
      <video class="compare-after" src="${media(after)}" muted preload="metadata"></video>
      <div class="compare-after-mask" style="width:50%"></div>
      <div class="compare-handle" style="left:50%"></div>
    </div>
    <input id="cleanupCompareSlider" class="compare-slider" type="range" min="0" max="100" value="50" aria-label="Clean Up before after split">
    ${frameInspectorHtml('cleanup')}
    <details class="cleanup-media-fold">
      <summary>Show source files and output</summary>
      <div class="source-info">
        <div><span>Original</span><strong>${esc(before)}</strong></div>
        <div><span>${esc(methodLabel)}</span><strong>${esc(after)}</strong></div>
      </div>
    </details>
  `;
}

function audioStemLinksHtml() {
  const stems = state.audio_stems || [];
  if (!stems.length) return '';
  return `
    <h3>Audio Stems</h3>
    <div class="audio-stems">
      ${stems.map(audioStemItem).join('')}
    </div>
  `;
}

function audioStemItem(stem) {
  const exists = Boolean(stem.exists);
  const path = stem.path || '';
  const size = Number(stem.size || 0);
  const sizeLabel = size ? ` (${formatBytes(size)})` : '';
  const controls = exists ? `
    <audio controls preload="none" src="${media(path)}"></audio>
    <div class="audio-stem-actions">
      <a class="button-like" href="${media(path)}" download>Download WAV</a>
      <button class="icon-button inline" type="button" title="Save this stem as..." onclick="exportMedia(${jsArg(path)})">${ICON_SAVE}</button>
    </div>
  ` : '<p>Not generated yet.</p>';
  return `
    <div class="layer-item audio-stem-item">
      <span>${esc(stem.label || 'Audio stem')}${esc(sizeLabel)}</span>
      <strong>${esc(path)}</strong>
      ${controls}
    </div>
  `;
}

function formatBytes(bytes) {
  if (!Number.isFinite(bytes) || bytes <= 0) return '';
  const units = ['B', 'KB', 'MB', 'GB'];
  let value = bytes;
  let index = 0;
  while (value >= 1024 && index < units.length - 1) {
    value /= 1024;
    index += 1;
  }
  return `${value >= 10 || index === 0 ? value.toFixed(0) : value.toFixed(1)} ${units[index]}`;
}

// Settings and tools that most films never need. The choice holds for all pages.
const ESSENTIAL_FIELDS = {
  shots: ['threshold'],
  references: ['method', 'prompt'],
  colour: ['method', 'osi_anchor_strength'],
  recomp: ['saturation', 'temperature', 'color_opacity'],
  upscale: ['method', 'auto_target_size', 'target_width', 'target_height', 'blend_strength'],
};

function advancedShown() {
  try { return localStorage.getItem('arp-advanced') === 'true'; } catch { return false; }
}

function showAdvanced(on) {
  try { localStorage.setItem('arp-advanced', String(on)); } catch { /* private window: holds until reload */ }
  document.body.classList.toggle('show-advanced', on);
}

function advancedHtml(body) {
  return `<details class="stage-advanced" ${advancedShown() ? 'open' : ''} ontoggle="showAdvanced(this.open)"><summary>Advanced settings</summary>${body}</details>`;
}

function isEssentialField(stageKey, field) {
  return !ESSENTIAL_FIELDS[stageKey] || ESSENTIAL_FIELDS[stageKey].includes(field[0]);
}

/* A step cannot begin while another one runs, nor before there is a film. The line at the top says which. */
function notNow() {
  return state.running || state.queue_running || !state.settings?.global?.source ? 'disabled' : '';
}

function stageActionsHtml(key, label, extra = '') {
  return `
    <div class="actions">
      <button class="primary" onclick="runStage('${key}')" ${notNow()}>${label}</button>
      ${extra}
      <button class="warn" onclick="stopRun()" ${state.running ? '' : 'disabled'}>Stop</button>
    </div>
  `;
}

function stageCheckboxes(s) {
  return `
    <div class="checks">
      <label><input data-field="force" type="checkbox" ${s.force === 'true' ? 'checked' : ''}>Regenerate</label>
      <label><input data-field="dry_run" type="checkbox" ${s.dry_run === 'true' ? 'checked' : ''}>Dry run</label>
    </div>
  `;
}

function bindStageFields(key) {
  document.querySelectorAll('[data-field]').forEach(el => {
    el.addEventListener('change', () => saveStage(key, true));
  });
}

function stageProgress(key) {
  return ((state.phase_progress && state.phase_progress.stages) || []).find(p => p.key === key)
    || { percent: 0, label: 'Waiting' };
}

function stageProgressByTitle(title) {
  return ((state.phase_progress && state.phase_progress.stages) || []).find(p => p.stage === title)
    || { percent: 0, label: 'Waiting' };
}

function progressHtml(percent, label) {
  const p = Math.max(0, Math.min(100, Number(percent) || 0));
  return `
    <div class="phase-progress">
      <div><span data-progress-label>${esc(label || 'Waiting')}</span><span data-progress-percent>${p}%</span></div>
      <progress value="${p}" max="100"></progress>
    </div>
  `;
}

function scrollableElements() {
  return [...document.querySelectorAll('.files, pre.log')];
}

function scrollElementKey(el, index) {
  if (el.id) return '#' + el.id;
  if (el.classList.contains('files')) return 'files:' + index;
  if (el.classList.contains('log')) return 'log:' + index;
  return 'scroll:' + index;
}

function captureScrollState() {
  const entries = scrollableElements().map((el, index) => ({
    key: scrollElementKey(el, index),
    top: el.scrollTop,
    left: el.scrollLeft,
    atBottom: el.classList.contains('log') && el.scrollHeight - el.clientHeight - el.scrollTop < 28,
  }));

  return { windowX: window.scrollX, windowY: window.scrollY, entries };
}

function restoreScrollState(snap) {
  if (!snap) return;

  const apply = () => {
    const byKey = new Map(snap.entries.map(item => [item.key, item]));
    scrollableElements().forEach((el, index) => {
      const saved = byKey.get(scrollElementKey(el, index));
      if (!saved) return;
      el.scrollTop = saved.atBottom ? el.scrollHeight : saved.top;
      el.scrollLeft = saved.left;
    });
    window.scrollTo(snap.windowX || 0, snap.windowY || 0);
  };

  apply();
  setTimeout(apply, 80);
}

function isEditingField() {
  const el = document.activeElement;
  return !!(el && ['INPUT', 'TEXTAREA', 'SELECT'].includes(el.tagName));
}

function logHtml(text) {
  return String(text || '')
    .split('\n')
    .map(line => `<span class="${logClass(line)}">${esc(line)}</span>`)
    .join('\n');
}

function logClass(line) {
  const lower = String(line).toLowerCase();
  if (lower.includes('polling temporarily failed')) return 'log-warn';
  // Lines explicitly labelled "Warning:"/"Notice:" stay yellow even if they contain words
  // like "failed" — check this before the error pattern below.
  if (/^\s*(warning|notice):/.test(lower)) return 'log-warn';
  if (/traceback|runtimeerror|exception|error|failed|refused|exit code [1-9]|filenotfound|permissionerror/.test(lower)) return 'log-error';
  if (/warning|skipping|timed out/.test(lower)) return 'log-warn';
  if (/ready|reuse|wrote|finished with exit code 0|started/.test(lower)) return 'log-ok';
  return '';
}

async function copyRunLog(text = state.log || '') {
  try {
    await navigator.clipboard.writeText(text);
  } catch {
    const area = document.createElement('textarea');
    area.value = text;
    document.body.appendChild(area);
    area.select();
    document.execCommand('copy');
    area.remove();
  }
}

function preview(path) {
  if (!path) return '<p>Select an image, video, manifest, workflow, or log file.</p>';

  const ext = path.split('.').pop().toLowerCase();
  if (['png', 'jpg', 'jpeg', 'webp', 'tif', 'tiff'].includes(ext)) return `<img src="${media(path)}">`;
  if (['mp4', 'mov', 'mkv', 'avi', 'webm', 'm4v'].includes(ext)) return `<video src="${media(path)}" controls></video>`;

  return `
    <pre id="textPreview">Text preview opens via the browser media endpoint.</pre>
    <p><a href="${media(path)}" target="_blank">Open file</a></p>
  `;
}
