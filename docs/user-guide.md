# ARP user guide

The full reference for installing, running and tuning each stage. For the short version, see the [README](../README.md).

## What It Does

- Outpaints 4:3 or similar archive footage into common target aspect ratios such as `16:9`, `9:16`, `4:3`, `3:4`, `1:1`, `21:9`, `2.39:1`, and `1.85:1`.
- Splits video into shots and lets you review, merge, enable, disable, and adjust shot boundaries.
- Generates per-shot reference frames and colorizes them with Qwen Image Edit.
- Optionally reconstructs vertical scratches with masked ProPainter inpainting, corrects light/dark vignettes, then restores archive footage with the LTX 2.3 Dearchive LoRA at a selectable model-safe output resolution (720p by default).
- Uses reference-guided video colorization for the outpainted footage.
- Recombines the original, outpainted, and colorized layers into a final output.
- Keeps intermediate files deterministic and resumable, so reruns can reuse valid existing work.

## Install

### Requirements

- Windows with an NVIDIA GPU is the currently supported installer path. The installer defaults to CUDA 13.0 PyTorch wheels.
- Python 3.13 is required. On Windows, install it from [python.org](https://www.python.org/downloads/) with the Python Launcher option enabled, or make sure `python.exe` is on `PATH`.
- Git is required so the installer can clone and update ARP's managed ComfyUI runtime and required custom nodes.
- Internet access is required during installation for Python packages, ComfyUI, FFmpeg, and optional model downloads.
- ComfyUI is required as the AI backend. The installer can clone it for you, or you can point ARP at an existing ComfyUI checkout.

#### Hardware And Storage Planning

ARP is a large, compute-intensive workflow. These are planning figures rather than hard limits because memory use and render time depend heavily on the enabled stages, working resolution, chunk length, and model settings:

- **GPU:** 16 GB of NVIDIA VRAM is a practical floor for conservative settings and lower working resolutions. **24 GB is recommended** and is the basis for defaults such as 720p AI DeScratch. 48 GB or more gives useful headroom for higher resolutions, longer chunks, and less aggressive tiling.
- **System RAM:** 32 GB is a practical minimum; **64 GB is recommended**, particularly when large model components are offloaded from the GPU.
- **Installation and models:** allow roughly 15 GB for the Python/ComfyUI runtime before models, and about **85-100 GB** for the main video, image, and LoRA model set. Models are downloaded only when a stage needs them, so a partial workflow uses less.
- **Free disk space:** start with at least **150 GB free** for installation and the main models. **250 GB or more is recommended** when running complete projects. The Hugging Face download cache can temporarily retain another copy of large model files, and intermediate videos can consume tens or hundreds of gigabytes depending on source length, resolution, and enabled stages.

AI processing is normally much slower than the source running time, and resolution alone is not enough to predict it reliably. Benchmark the intended settings on a representative 10-30 second section, multiply that stage's elapsed time by the ratio of full duration to test duration, then allow additional time for review and regenerated chunks. Short tests may take minutes to hours; a feature-length, multi-stage restoration can take days to months. Moving from 720p to 1080p can increase both time and memory use substantially.

### Windows

Run:

```bat
install_windows.bat
```

The installer creates this repo's `.venv`, installs FFmpeg locally, and uses an ARP-managed ComfyUI checkout at `tools\comfyui`.

That managed checkout is the recommended path. Re-running `install_windows.bat` refreshes ComfyUI and the required custom nodes with fast-forward Git updates, while preserving downloaded models and generated outputs.

If the installer cannot find Python 3.13, it will prompt you to install it and retry detection.

If Python 3.13 is installed somewhere custom, point the installer at the actual executable. Common python.org install paths are:

```bat
install_windows.bat -PythonLauncher "%LocalAppData%\Programs\Python\Python313\python.exe"
install_windows.bat -PythonLauncher "C:\Program Files\Python313\python.exe"
```

If you intentionally want to use an existing ComfyUI checkout instead:

```bat
install_windows.bat -ComfyDir D:\path\to\ComfyUI
```

When you pass `-ComfyDir`, ARP treats that checkout as external: it can install/update required custom nodes there, but it will not update ComfyUI core itself. Keep external ComfyUI checkouts current yourself with `git pull` and `pip install -r requirements.txt`.

Python packages are installed into ARP's `.venv`, not into a separate ComfyUI virtual environment. The managed ComfyUI checkout is used as the AI backend.

Models and LoRAs are downloaded on demand when a stage first needs them. If a large Hugging Face download is interrupted, rerun the same stage and the download should resume. You can prefetch the main model set with:

```bat
install_windows.bat -DownloadModels
```

ARP respects Hugging Face's `HF_HOME` and `HF_HUB_CACHE` environment variables. You can also set
`ARP_HF_CACHE_DIR` for an ARP-specific cache override. For an existing ComfyUI installation, model
downloads also follow the default section of `extra_model_paths.yaml`, including its
`download_model_base` setting.

Useful installer options:

```bat
install_windows.bat -NonInteractive
install_windows.bat -SkipDeepExemplar
install_windows.bat -InstallCorrelationExtension
install_windows.bat -TorchIndexUrl https://download.pytorch.org/whl/cu130
```

ColorMNet and CMNET2 use a PyTorch correlation fallback by default with the same output quality. `-InstallCorrelationExtension` attempts the optional faster CUDA correlation extension for ColorMNet; it requires Visual Studio C++ Build Tools and a local CUDA Toolkit matching the installed PyTorch CUDA build. If the extension cannot build, installation continues in fallback mode. The installer also downloads CMNET2's checkpoint and DINOv2/ResNet support files into the ignored runtime directories under `vendor/cmnet2`.

See [docs/installer-model-sources.md](installer-model-sources.md) for the exact model and LoRA sources.

### macOS And Linux

The full installer is currently Windows-focused. On macOS or Linux, set up a Python virtual environment, install `requirements.txt`, configure an existing ComfyUI directory in `.ai_remaster_config.json`, and launch the GUI with `./launch_gui.sh` or `python -m ai_remaster_gui`.

Cross-platform packaging is planned, but not polished yet.

## Launch The GUI

On Windows:

```bat
launch_gui.bat
```

On macOS or Linux:

```sh
./launch_gui.sh
```

Or from an activated environment:

```sh
python -m ai_remaster_gui
```

The GUI opens as a local web app. It checks ComfyUI at `http://127.0.0.1:8188`; if ComfyUI is configured but not running, ARP can start it in its own console window so you can watch ComfyUI load and render in real time.

ComfyUI runs in that separate console window, where its startup, progress, and any import/custom-node errors are visible live. ARP also records the launch command to `output/logs/comfyui-startup.log` (viewable from Settings → Advanced settings → ComfyUI).

Set `AI_REMASTER_NO_COMFY_AUTOSTART=1` if you want to manage ComfyUI yourself.

The page is shown in German or English, following the language of the browser. The other one is chosen at the top of **Settings**; the choice is kept. Log messages, model names and prompts stay English. The German texts are in `ai_remaster_gui/static/js/german.js`; a text that is missing there appears in English.

### RunPod cloud compute

Every processing page has a **Compute** selector; only your own sound file is always put on the film on this computer, because that takes no graphics card. Choose **RunPod cloud worker** to execute that phase on a secure CUDA 13 Pod while keeping the same ARP script, stage settings, paths, resumability, and local result previews. In Settings, under **Advanced settings → Cloud Compute**, paste a RunPod API key; ARP creates a project-local SSH key, provisions a compatible worker, installs ComfyUI and the required nodes on its persistent workspace, uploads the stage inputs, downloads its outputs, and remembers the Pod ID for later phases. The default stops the Pod as soon as the phase completes to end GPU billing.

Portable network storage is the default. It is independent of a physical GPU host, so ARP can replace an unavailable Pod and mount the same models and results on another compatible worker. Leave the volume ID blank and ARP creates it once in the configured data centre, then records both the volume and replacement Pod IDs automatically. The default is 100 GB standard storage in `EU-RO-1`; the Settings page shows the recurring rate before use. Choose a host-tied Pod volume instead if lower short-term storage cost matters more than portability. A network volume is data-centre-specific, so the GPU pool should contain several compatible cards available in that region.

RunPod authentication uses an API key rather than the account's Google login or a RunPod username/password. ARP keeps its provider credentials in the machine-local `.ai_remaster_gui.json` settings and excludes all of them from `.arpp` project bundles and command logs. If `Desktop/Runpod_API_Key.txt` exists, ARP imports it on the next launch without displaying it.

The first cloud phase is intentionally slower because it builds the worker and downloads models. Later phases reuse both the saved Pod and its persistent model storage. ARP requests secure cloud, a public SSH endpoint, CUDA 13, and an availability-optimised GPU pool rather than waiting indefinitely for one exact card. The default image is `runpod/pytorch:1.0.3-cu1300-torch291-ubuntu2404`.

### Intermediate master formats

Settings controls video written inside the processing chain and the master produced by each complete phase:

- **Small files** uses 10-bit AV1 at CRF 30. Some fine detail is lost.
- **Medium** uses 10-bit AV1 at CRF 22.
- **High quality** uses 10-bit AV1 at CRF 12 and is the recommended restoration default.
- **Without any loss** uses preservation-oriented FFV1 v3. The files are very large.

ARP tries once whether FFmpeg writes AV1 and OpenCV reads it on this computer, and uses 10-bit VP9 (CRF 36, 27 and 18) where it does not. Files that were made in VP9 before stay valid. The pieces of film that a model in ComfyUI is given are always VP9 or FFV1.

The chosen profile is passed directly into local and RunPod producers, including temporary scaling, chunk normalization and stitching. This avoids a hidden H.264 generation in operations such as the 720p-to-704p LTX outpainting preparation, and avoids a redundant post-stage transcode. Processing masters use Matroska (`.mkv`); final delivery remains MP4/MOV, and lightweight H.264 browser previews remain separate and compact.

## Basic Workflow

The line **Next** at the top of every page says what to do now, and its button does it. It is the only light button. The line names the first step that is still open and what comes after it. If you start a step too early on its own page, ARP names the step that has to come first and offers to run it. Following the line is enough for a black-and-white film:

1. **Choose…** a film, a clip or a single scene. On Overview you can also mark the start and end of the part you want; only that part is processed.
2. **Prepare the film** finds the shots, makes a coloured still for each and looks for objects that need one colour throughout.
3. **Open Color Bible** and decide which colour each object has. You can skip this with **Finish without it**.
4. **Finish the film** makes the masks, carries the colours through the film, checks them, and puts picture, colour and sound together.
5. **Show the result.**

**Run only this step** does one stage at a time instead. On Overview you choose which stages a film needs. **Let ARP judge the film…** leads to [Single Scenes](#single-scenes), where ARP looks for noise, flicker, weave, dust and scratches and sets up the repairs for you. Turn Colorize off if you only want to restore the film.

A source is one video, or a numbered image sequence (PNG, BMP, JPG/JPEG, DPX, TIFF or WebP). Set **Image sequence FPS** before choosing the images, or change it afterwards. Image sequences are sorted by filename, converted to a 10-bit lossless FFV1 working master and given a preview automatically.

**Films from television, DVD or a phone.** Such files often hold half pictures (interlaced), film stretched to 30 pictures a second for NTSC, or pictures at an uneven pace. ARP checks this when you choose a film, says so on Overview and then works on a copy with whole pictures at an even pace. Film pictures come back without loss; from video cameras, the missing lines are calculated. Films from a DVD or from television are also often stored squeezed, and only the player stretches them; the copy has their true shape, so that nobody ends up too thin or too wide. Films from before about 1930 have 16 to 22 pictures a second, and their files show some of them twice to reach 24 or 30; the copy has each picture once, with the same length and sound, because dust and movement cannot be told from two equal pictures. Drawn films, which hold their drawings on purpose, keep all of theirs. Untick **Use the repaired copy** if you do not want that. The file you chose is never changed.

Working files go to `intermediate/`, shot lists to `manifests/` and finished films to `output/reassembled/`, or to `output/finished/` for a film that was only restored.

**Before a run begins,** ARP looks at the steps that are switched on and not finished, and says in one list what is missing for them: ComfyUI that is not installed or busy, AI models that have to be downloaded (with their size, if it is known), too little room on the disk, a key or a licence, or no NVIDIA graphics card. Each point says what helps. If a run can begin and only a later step lacks something, **Start all the same** does what is possible. ARP looks only at this computer for that, not at the internet. If several films are chosen, the list is about the film on screen; what stops another one is written beside it.

**Stopping and continuing.** You can stop at any time and start again later. Every stage remembers the settings and inputs it was made with, keeps what still fits and makes the rest again. **Force** on a stage makes everything of it again.

**Disk space.** ARP does not start a stage with less than 5 GB free, and stops a running one below 1 GB, before files are damaged. What was finished stays.

**Pipeline order:** Overview arrows and tab handles can now move all fourteen phases, including Outpainting, Shots, References, Colorization, Recomposition, Audio and Upscaling. The first complete reorder starts from your existing ordering and saves it per project. Shots/References/Recomposition have individual tab handles even though Overview groups some workflow choices. Missing predecessors or unmatched video/artifact bindings block processing rather than substituting old results or silently sorting phases back. Existing files are retained on reorder; explicit later rendering follows the backend's normal regeneration policy. See [pipeline order](video-pipeline-order.md) for valid examples, migration and validation limits.

### Commercial route

The **Commercial model guard** is on by default; in **Settings** it is the tick **Use only AI models that are allowed for commercial use**. It refuses to start a stage whose model is not cleared. The presets of a new film pass it. If you selected something else, the **Next** line says so and **Use permitted methods** switches back. These choices pass:

| Stage | Choose | Notes |
|---|---|---|
| Clean Up | DeVignette | AI DeScratch is non-commercial. Dearchive is an LTX model, see below. |
| Stabilization, Shot Detection, Recomposition | any setting | No AI model involved. |
| Outpainting | LTX, after the confirmations below | Blocked until then. Wan VACE and MiniMax H3 stay blocked. |
| Reference Generation | **Method: DDColor** (preset) | Qwen 2511 is blocked until you tick **Qwen Image Edit 2511 audited** in Settings, under **Advanced settings → Licences of single AI models**. |
| Color Bible | Florence-2 and SAM 2.1 (preset) | Both are optional; without them you paint objects by hand. |
| Colorization | **Method: OSI Masked LAB** (preset) | |
| Create Audio Track | Your own sound file | No AI model involved. The models that make music and sound effects stay blocked. |
| Upscaling | FlashVSR or SeedVR2 | Only the model files listed in the audit. The LTX 2.5 CQ Enhancer stays blocked: its LoRA has no licence. |

**LTX models** (outpainting, Dearchive, LTX Colorizer, LTX upscaling) are blocked until three boxes are ticked in Settings, under **Advanced settings → Licences of single AI models**: **Company revenue under $10M USD/yr**, **LTX IC-LoRA audited** and **Gemma encoder audited**. The boxes are your own statement; ARP does not verify them. Before you tick them:

- **Revenue:** the revenue of affiliated companies counts too.
- **LoRA:** the Dearchive LoRA links to a licence that does not exist. Ask its author first.
- **Gemma encoder:** LTX 2.3 (outpainting, Dearchive, LTX Colorizer) loads Gemma 3 under Google's Gemma terms. LTX 2.5 loads Gemma 4 under Apache 2.0; that file is also under the LTX-2.x licence.

With LTX, the finished film must also say that it contains machine generated content, for example in the credits: "This film contains machine generated content: a historical recording was restored, extended or colorized with artificial intelligence (EU AI Act Article 50(4))." In German: „Dieser Film enthält maschinell erzeugte Inhalte: Eine historische Aufnahme wurde mit künstlicher Intelligenz restauriert, erweitert oder koloriert (Art. 50 Abs. 4 KI-Verordnung).“ ARP writes the English sentence into `output/compliance_report.json`, not into the film.

Lightricks does not allow graphic violence or sex scenes and names no exception for old films. Leave such scenes out of the LTX steps.

The guard checks which model is selected, not the content of the file on disk, and it is no legal clearance of your film. Details: [Commercial model guard](commercial-model-guard.md) and [model licence audit](model-license-audit.md).

## Tabs

The five groups of pages stand along the bottom edge, the pages of the chosen group at the top: **Film** (Overview), **Repair the film** (Single Scenes, the repair steps that are switched on, Outpainting), **Colours** (Shot Detection to Recomposition), **Finished film** (Output, the soundtrack, Upscaling) and **Settings** (Settings, Cached Files, System & info). The second row shows the pages of the chosen group, on a phone as a menu; a group with one page has none. A yellow dot marks what is still to be done.

### Overview

From top to bottom: the film, the stages it needs, the list of your films, and the project file. **Work on a part of the film only** opens the marks for a start and an end. The size, codec and sound of the file stand there with the advanced settings.

While no repair stage is switched on and nothing has been made yet, the **Next** line offers **Let ARP judge the film…** first. **Go on without repairs** leaves that out.

**Films and scenes.** ARP can hold several films, clips and scenes at once. **Add films or clips…** adds files, **Add another scene of this film** adds a second part of the open one. Click a name to open it; each keeps its own settings and shot list. Tick the ones you want, then use **Prepare selected**, decide on the colours of each film, and use **Finish selected**. A film that fails does not stop the others. **Remove** takes a film out of the list and deletes no file. Results are stored under the name of the film file, so two different films must not have the same file name.

![Overview tab](../assets/screenshots/walkthrough/arp-walkthrough-overview.jpg)

### The result of a repair step

**Remove Noise**, **Light Deflicker**, **Detail Enhancement** and **Stabilization** open with what they made: **Before** and **After** at nine places of the film, as pictures, or as short pieces of the film where a still would show nothing. **Looks good** leads back to Overview. **Try another method** opens the comparison desk that the next sections describe; **Back to the result** closes it. A step that has not run yet, or whose settings have changed since, says so and offers to run it.

### Remove Noise

Enable **Remove Noise** on Overview, then open its tab and press **Try another method**. The recommended method, **Along the motion**, compares every picture with its neighbours, measures the noise by itself and needs only a strength. **Run Remove Noise** renders one selected method/preset. **Render all 9 variants** instead runs all three methods—Along the motion, HQDN3D and NLMeans—at Gentle, Balanced and Strong settings. The nine output videos are independent, preserve the source timing/geometry and are stored under `intermediate/denoised/`. Repeated batch runs reuse completed videos only when the source fingerprint, method, strength and intermediate master profile still match. This runs on the processor and, for long films or lossless profiles, can take substantial time and disk space. The selected single-method settings are not overwritten by the batch.

**Create frame grids as ZIP** creates a frame-index-aligned quality-review contact sheet from the completed variants for the *currently selected source*. Leave the frame input blank to choose about 10%, 50% and 90% of the clip automatically, or enter one to five different, 1-based frame numbers such as `1, 24, 72`. Click **Download ZIP** when rendering finishes. The ZIP is stored under `output/denoise_comparisons/` and contains `overview_all_frames.png` (all chosen frames side by side), a separate labelled method/preset grid per frame, uncompressed-resolution pixel-difference PNGs, `measurement.csv`, and a README. The grids themselves are downscaled so all nine rows remain readable. The individual difference PNGs retain the source dimensions, but their colors are deliberately amplified (32× + gamma) for visibility. The numerical measures are unamplified; neither pixel differences nor those measures prove that noise was removed or fine film grain was preserved. Use the original-versus-result stills for that judgment.

A grid includes only finalized, provenance-matched variants. If only some methods have been rendered, it can export those; when all nine are ready it includes every method and strength. Invalid, stale or partially encoded files are excluded. A stopped export leaves no downloadable partial ZIP.

### Clean Up

Optional and off by default. Clean Up has three independent operations. **AI DeScratch** builds a visible scratch-only mask, reconstructs only those pixels across neighbouring frames with ProPainter, and composites them back over the untouched source; it is also off by default. DeVignette estimates stationary dark falloff or a pale additive edge veil while preserving black presentation bars. Dearchive applies the LTX 2.3 IC-LoRA at its full `1.0` strength and defaults on. It retains the fast distilled Q4 model and eight-step sigma schedule, with the model card's CFG `4.0` and restoration prompt. The resolution selector defaults to 720p (rounded to the nearest LTX-safe dimensions), and the finished Dearchive file stays at that model resolution rather than being enlarged back to the source dimensions.

The order is DeVignette, AI DeScratch, then Dearchive. AI DeScratch defaults to a 720p working copy and 41-frame windows on a 24 GB GPU, but always returns the source resolution and timing. Sensitivity controls how faint a vertical mark may be before it enters the mask; mask expansion includes damaged edges around each detected line. Enable the mask preview to write a companion `_scratch_mask.mp4`; white shows the detected base mask, before the selected expansion margin. ProPainter's model and upstream code use the NTU S-Lab License 1.0 and are restricted to non-commercial use.

DeVignette defaults to **Auto (prefer GPU)**. ARP uses its installed PyTorch CUDA stack directly and processes frames in adaptive batches when an NVIDIA GPU is available; otherwise it logs the reason and falls back to OpenCV/NumPy on the CPU. The log reports the selected processor, GPU name, batch size, sampled-frame analysis time, frames per second, elapsed time, and ETA.

When Dearchive is enabled it defaults to 4.04-second chunks (97 frames at 24 fps); the UI accepts 2 to 20 seconds and rounds the requested duration at the source frame rate to the nearest LTX-valid `8n + 1` frame count. Its default positive and negative prompts also match the model author's inference examples instead of instructing the model to preserve the archive look. **Source Fidelity** controls the strength of the complete input-video IC-LoRA guide. Its safe default of `1.0` preserves the source most exactly, while lower values let Dearchive repaint more damage at increasing risk of changes to faces, hands, motion, and fine period detail. Dearchive returns the selected model resolution, source frame rate, frame count, and audio. DeVignette and AI DeScratch alone retain the source dimensions.

### Stabilization

Optional and off by default. Stabilization measures the movement with FFmpeg's libvidstab filters and takes out the part that swings back and forth within **Weave length** frames, both translation and rotation. Pans and other camera moves stay as they are. ARP detects hard cuts and analyses each detected scene independently. Detection can fail; continuous-shot mode bypasses these resets. The GUI does not use colour-reference sections as camera cuts; the CLI accepts an explicitly authored cut-only manifest. Weave length, maximum translation/rotation, fixed additional zoom, and shot sensitivity are adjustable. The correction never moves the picture further than the zoom hides, so no black edges appear; at 0% zoom they do. A translation or rotation limit of **0 sets no further limit**, it does not disable the correction. Stabilized masters inherit the global Intermediate Stage Video profile from Settings. Stabilization runs after Clean Up and before Outpainting or Colorization.

The comparison workspace offers **0% additional zoom**, **3% additional zoom**, and **Current pipeline settings** (including existing custom zoom values). The fixed variants override only zoom; all motion settings are identical. Current settings may match either fixed variant, in which case the completed render is reused. Existing projects and the 3% default are unchanged.

Review inspects one result; Labor retains a separate multi-comparison selection. Inspection, reference changes and comparison selection never render or adopt automatically. Confirm missing-variant rendering explicitly, then choose **Use for pipeline** to adopt a finished result. Adoption rechecks its source, parameters, format and matching frame geometry/count. The default reference is the actual stage input, including enabled upstream processing and Clean Up. Original-source comparison is display-only and requires compatible geometry and an aligned source-section timeline. Playback is frame-locked but compressed; Exact still decodes master frames for Difference, Wipe and native 1:1 inspection.

**No additional zoom does not mean no image loss.** Translation and rotation can still move source content outside the output frame or expose black borders; bicubic interpolation changes pixels. A 3% zoom crops the field of view. Difference includes geometric changes, not proof of better restoration.

Below the videos, **Stabilization scene report** identifies scenes where correction was applied or the entire scene was re-encoded without stabilization after unreliable tracking. The fallback count remains visible when details are collapsed. This fallback does not mean the scene was successfully stabilized or copied bit-for-bit. Reports are bound to the completed output and its provenance; older cached results without a report say so rather than inventing success. Explicitly rerender the pipeline selection with Force enabled to record a report. Comparison subset batches run locally; choose This computer, or retain RunPod and use Render pipeline selection for the existing remote stage runner.

**Geometric footprint:** new renders also replay the recorded motion analysis on an artificial white canvas. No source brightness threshold is used. With playback paused, choose **Inspect footprint at current frame** to display a separate diagnostic mask: white marks source-supported output pixel centres, black marks coordinates outside the source. The read-only inspection does not render restoration or replay missing diagnostics. It reports valid and missing output percentages separately from estimated cropped source area. libvidstab's planar backward-map scale is `1 - zoom/100`, so a pure 3% fixed zoom with full output coverage retains approximately `0.97²` of the source area (5.91% cropped). Boundary quantization depends on resolution: this is a nearest-sampled raster estimate, **not** continuous polygon area, a source-pixel identity map, chroma coverage or bicubic interpolation-kernel support. It does not measure residual weave or grain/detail quality.

The `<master>.geometry/` folder retains each scene's local-motion analysis, raw global-motion debug file and lossless mask video. `<master>.mkv.geometry.json` records the replay filter, dimensions, scene ranges, per-frame pixel counts, FFmpeg version and provenance/fingerprints. A replay with different global fits is rejected rather than displayed as measured coverage. Safety-fallback scenes use an identity mask without zoom. Missing, stale or changed diagnostic files are unavailable; they never trigger automatic rerendering. Diagnostic replay adds processing and storage; historical long-sequence validation remains a separate task. A source-area estimate is numeric; a separate map of cropped source coordinates is not provided in this version.

### Dust & Scratches (experimental)

Optional and off by default, after Stabilization. Switched on, it needs nothing from you: when you use **Next**, run
everything or press **Repair the film now**, ARP goes through the film once, finds dust, blotches and running scratches
and fills them from the neighbouring frames. It keeps only the repaired film, so this also works for a whole film in
Full HD. Afterwards the page says how many frames had damage and shows the worst places of the film, **Before** and
**After**.

How it works: each frame is compared with its motion-aligned neighbours in the same shot. What is in one frame only and
does not move with the picture is damage, and the neighbours show what belongs there. A small network that was trained for
ARP tells the two apart; it is part of ARP, runs on the processor and may be used commercially ([details, measurements and
credit](dust-judge.md)). Large places beside a very fast movement stay as they are, because a missing hand would be worse
than a spot. Parts of things that race past, sparks and rain can still be taken for dust in single frames, so look at some of
the places.

**Check and change single places by hand** opens the workbench. There you can look at the mask of every frame, paint on
it, and try other detectors and repairs. As soon as you paint on the mask or choose a repair with **Use for pipeline**, the
film goes that way instead: step by step, with masks and copies of every frame. That takes much longer and needs a very
large disk, so it is meant for short pieces. **Use the automatic repair** at the top leads back.

#### The workbench

Under **Detection → Analysis input**, choose **Stage input** (default) or
**Original input · no restoration**. Original analysis bypasses restoration
stages but retains the selected source section. A prepared section may already
have been transcoded during import/trim; this is not a claim of scanner-raw pixels.
Changing the selector starts no processing and changes no pipeline settings.
Press **Calculate mask** explicitly. Saved original masks have a separate
catalogue and source label, with exact stills and mask playback. They are
analysis-only: switch back to Stage input for repair/adoption. Original masks
are never silently mapped onto stabilised, cropped or resized stage images.

To repair by hand, calculate the mask and inspect it, request the repair of the saved
mask, then choose **Use for pipeline**. The default detector,
**Recommended · Dust, blotches and scratches**, and the repair **Fill from
neighbouring frames** are the same ones that the automatic repair uses. Lines that may
belong to the scene (a post, a door frame) appear only in the **Unclassified** channel;
mark them by hand if they are scratches. Other CPU options
are the unchanged legacy scratch detector, temporal dust proposals and
experimental windowed Temporal Ridge; Telea is the classical repair control.
ProPainter uses the same frozen CPU mask. DART is an optional ARP-managed, pinned
research backend with its own soft masks/full-frame output; only a gated
composite is adoptable. Commercial model restrictions remain enforced.

The normal interactive `install_windows.bat` asks whether to also install DART.
Choose **Y** and explicitly acknowledge research-only use and unresolved rights
to include it. **N / Enter** skips DART and completes normal ARP setup. Declining
the research confirmation also skips DART, without cancelling the base setup.
The prompt warns about its separate environment and potentially multi-GB downloads.

**Install DART later** (after the base ARP environment is installed):

```bat
install_windows.bat -DartOnly
```

This asks for research-only acknowledgement and installs `tools\dart` with its
own Python 3.12.9, frozen dependencies and verified weights. It does not change
ComfyUI, ARP's Python packages or project settings. Leave both DART override
fields blank; ARP resolves its managed paths automatically. Existing paired
external overrides remain supported. `install_windows.bat -InstallDart` selects
DART explicitly instead of showing the optional-component question.

To copy already downloaded, hash-verified weights without changing their source:

```bat
install_windows.bat -DartOnly -DartWeightsFrom "I:\DART\pretrained_models\dart.safetensors"
```

Python and dependency downloads are still required for the new isolated runtime
and can total several GB; no external virtual environment is copied. For
non-interactive DART-only setup, add `-NonInteractive -AcceptDartResearch`.
For full non-interactive ARP setup including DART, use
`install_windows.bat -NonInteractive -InstallDart -AcceptDartResearch`.
Without explicit `-InstallDart` or `-DartOnly`, non-interactive setup never
prompts for or installs DART; acknowledgement alone does not select it.
`-SkipModelDownloads` skips missing DART weights, not Python/dependencies;
an explicit `-DartWeightsFrom` still permits a verified local copy. Processing
never installs DART on demand. Setup does not check the workflow's research or
licence confirmation boxes, enable Dust, start inference or adopt a result.

If Windows blocks publication after a mask calculation, ARP retains the new
completed analysis and reports its staging path. Release the file lock and retry
the same input/settings: a valid pending analysis is verified and published
without another detection/inference run. Incomplete or changed pending data is
blocked for inspection rather than overwritten. This does not recover files
already removed by an older failed run's cleanup routine.

The shared Review/Labor workbench compares saved repair candidates. In the left
inspector, choose Detection. **Calculate mask** creates
the proposal; **Mask ready / Saved** is a complete outcome without repair. At the
Stage input, choose **Input / Mask overlay / Mask only**. The magenta overlay has
display-only opacity. Play also works in Mask overlay and Mask only: saved input
and mask share one frame-indexed playback reel and the same clock as repair views.
Playback is compressed; choose Exact still to inspect authoritative mask boundaries.
Without repair the input fills the viewer. **Create repair…** reveals optional
repair settings; **Repair masked areas** explicitly creates the repair. Completed
repairs appear on the right, never tinted by the input overlay, with the shared
playback, wipe and difference views. No additional generic Render click
is needed. **Use for pipeline** remains a separate adoption decision. Changing
settings creates a draft and does not modify saved candidates. Technical mask
measurements and file links live under the analysis details.

To deliberately run detection again with the **same settings**, choose
**Recalculate mask…** in the inspector's action footer. Confirm to create a new
saved version, labelled with a short mask-version ID. Existing masks and repairs
remain intact, and the pipeline selection is unchanged. For DART the confirmation
explicitly warns that GPU inference regenerates both mask and full restoration.
Changing the repair method reuses that version's frozen mask rather than another
version's. Retrying a failed publication is different: use the normal calculation
action with the same version to publish verified pending data without inference.

Repair supports the existing 8-bit path
and selected 10-bit SDR planar formats with lossless native-plane composition;
model content remains BGR8. Inputs must have constant cadence and zero-origin
timestamps. DART is limited to short reviewed shots;
neither neural adapter has been GPU-quality-validated by this implementation.
See [workflow, constraints and unfinished work](dust-and-scratches-workspace.md).

### Single Scenes

On this page ARP judges the condition of the film, and you set single scenes differently from the rest, for example to repair one badly scratched scene more strongly, or to leave a clean one untouched.

1. **Find scenes** looks through the film once: where its cuts are, and how much noise, flicker, weave, dust and how many scratches every scene shows. Every four seconds of a scene ARP takes a closer look at some pictures.
2. **What the film needs** sums this up and says what ARP would do. **Set it up like this** switches the steps on, for the whole film where many scenes need them, otherwise only in the scenes that do. If there is a little dirt here and there all over the film, ARP suggests **Dust & Scratches** as well, although no scene stands out; a clean film with much quick movement can look the same to it, and then the step costs time but hardly changes the picture. It never switches off a step that you turned on, and what you chose for a scene yourself stays. You can change everything afterwards.
3. Click one or several scenes. For each restoration step choose **Like the film**, **Own settings** or **Leave out**. A step that is off for the film can be on for a single scene.
4. **Try this scene** restores only that scene. The buttons below the picture change between the film before, the film as it is and this scene with its own settings, at the same moment. A click on a scene shows it, the box on it takes several scenes together.
5. **Put changed scenes into the film** does so for every scene that differs. When you use **Next** or run everything, this happens by itself after the restoration.

Every picture outside the changed scenes stays exactly as it was. The shot list, your prompts and your coloured stills are kept, and Colorization colours only the shots in which a picture has changed. Outpainting, Recomposition and Upscaling still work through the whole film again.

**Show** above the pictures limits them to the scenes with one kind of damage, or to those that are set differently; **Select all of them** then sets them together. The judgement can be wrong: explosions can look like flicker, a shaky hand-held camera like weave, sparks or rain like dust, and a thin rope in front of a moving scene like a scratch. Look at a scene or two before a long run.

If a scene does not begin or end where it should, open **This is not one scene** to split it or join it with the one before. **Find scenes again** keeps the settings of every scene that begins and ends where it did.

Only the steps before Outpainting, Shot Detection and the later stages can differ, and only with methods that the commercial model guard permits. Corrections painted into the dust mask of the film do not apply to a scene with dust settings of its own. The settings are stored in `manifests/scenes/` and are part of a saved project.

### Outpainting

Set the target aspect ratio, output height, chunk length, overlap frames, and signed per-edge **Trim / Extend** values. Negative values trim source pixels; positive values reserve extra canvas for LTX on that edge. The selected target aspect ratio always remains the outer frame, so positive values can deliberately shrink and position the source inside it to outpaint above, below, left, and right at once. **Auto Trim** detects baked-in bars and writes negative values. The target preview shows the resulting canvas before LTX fills it.

**Create Mask** opens that preview as a paintable canvas. Paint additional source areas that LTX should replace on every frame, or erase strokes to refine the selection. This is intended for rounded film-frame corners, damaged edges, sprocket holes, and other fixed inpaint regions. The painted mask is additive to the automatic Trim / Extend mask. Because its coordinates belong to one exact canvas geometry, changing the target aspect, output size, Trim / Extend values, or black-region mode starts a fresh mask for the new geometry without deleting the old file. The active custom mask is saved with the project, sent to RunPod when cloud compute is selected, and also applied during Recomposition so the generated pixels are not covered again by the original-source layer.

Outpainting is chunked so longer movies can be processed without requiring a huge single ComfyUI job. ARP defaults to 8 overlap frames because LTX can return short chunks; lower values may still work, but the app warns you when the overlap is risky.

Clicking a guide frame opens the guide editor. **Edit with** chooses the model: **Qwen 2511 (local)** (Qwen-Image-Edit-2511), the default; **Qwen-Image-2.1 (local, non-commercial)**; or **OpenAI Cloud Editing**, which uses the OpenAI API key, image model and quality set for Reference Generation. The choice is remembered. Qwen-Image-2.1 is licensed for research and evaluation only (Qwen Research License), so the editor shows a warning when it is selected; do not use it for guides in a remaster you sell or monetise unless you have a commercial licence from Alibaba. Its weights (about 17 GB) download on first use. ARP runs Viggle's 6-step turbo distill of 2.1 (its equivalent of Qwen 2511's Lightning LoRA, about 5× faster than the 40-step base model, under the same research licence). It edits on a canvas of up to 2048×2048 (larger guides are scaled down for the edit), and its result is composited back through the mask in the same way as the OpenAI result described below. Paint a mask to say what to change; with no mask, the black regions at the guide's edges are masked automatically (only near-pure black counts, so faded or dark-grey edges need painting by hand). If there is no mask and no black edge region, ARP says so rather than editing the whole frame. The default instruction, "Repair the area under the mask. Fill black regions and fix discontinuities.", suits both bar filling and repairs. GPT Image treats a mask as a hint rather than a stencil and only accepts certain sizes, so ARP fits the frame onto a size the model accepts (padding rather than stretching), sends the image with a matching alpha mask, then crops the result back and composites it through the mask with a small inward feather. GPT Image also re-renders the whole frame and shifts brightness and contrast region by region (it tends to "clean up" hazy areas), so before compositing ARP measures that shift locally from the unmasked pixels around the mask and undoes it inside the mask; otherwise the edit would show as a brighter or crisper patch with a visible seam. Pixels outside the mask are the original's own, and the edit comes back at the guide's exact size. The unprocessed API result is kept next to the preview as `*_raw.png`.

The model selector offers the established official LTX 2.3 v0.9 graph, its legacy Oumoumad variant, and optional LTX 2.5 two-stage outpainting. LTX 2.5 uses a Q4_K_M distilled transformer, separately offloaded Q5 text encoder, convolutional VAE, and official latent upscaler to fit a 24 GB GPU with useful activation headroom. Its recommended 24 fps mode motion-interpolates lower-rate archival material without changing duration; source cadence remains available when interpolation is undesirable.

**Wan 2.1 VACE (14B), experimental,** is a separate model family behind the same controls. It uses a Q4_K_M GGUF transformer, the UMT5 text encoder, and the lightx2v step-distill LoRA (about 19 GB, none gated, fetched on first use). Wan compresses video far less than LTX, so a 20-second chunk is far too large for one Wan pass: with Wan selected, chunks are capped at 161 frames (about 6.7 seconds at 24 fps). That length fits in 24 GB at 720p and kept invented surroundings steadier than 81-frame chunks in side-by-side tests, for about 1.6 times the render time; larger canvases automatically get shorter chunks to stay within VRAM. Chunk seconds keeps its value, so switching back to an LTX model restores the full chunk length, and set it lower for shorter Wan chunks. When the previous-chunk start guide is on, a Wan chunk opens with the previous chunk's overlap frames, which VACE keeps and continues from, rather than a single guide frame; Wan chunks overlap by at least 13 frames for this. A chunk that contains a shot change is rendered as one pass per shot: ARP finds cuts with the Shot Detection settings, because VACE would otherwise carry the previous shot's surroundings into the new shot. Changing the chunk layout (Chunk seconds, a custom chunk length, or switching between LTX and Wan) moves each guide frame to whichever chunk now contains its frame, so guides stay on the same picture; prompt suffixes and offsets carry over to the chunks covering the same stretch of film. The masks, trim/extend geometry, custom mask, all-black-regions mode, seed guides, and Recomposition are shared with the LTX path. Guide frames fill the generated region of their frame, and their strength sets how firmly VACE keeps them. Wan's prompt should describe the scene (ARP drops LTX's `outpaint` trigger word, which Wan reads as a request to paint); at its CFG-free setting the negative prompt has no effect.

On the Berlin DPX test clip Wan framed the source with borders or panels at most chunk lengths, and without its step-distill LoRA it left the bars black, so treat it as experimental.

**MiniMax H3 (experimental, licence required)** uses H3's Fun ControlNet-Union inpainting on the same masks, context frames, guides and shot-cut handling as Wan. It renders on a canvas of at most 1344x768 pixels (768-pixel short edge), matching H3's training, and each chunk is one pass, capped at what fits in 24 GB: measured on an RTX 4090 as 124 frames at 1536x640, of which the previous chunk's 22 anchored context frames take their share, so chunks are 90 frames (about 3.75 seconds) there, longer on smaller canvases, never beyond H3's trained 362 frames. Longer passes spill weights into system RAM and slow to a crawl. Each chunk continues from the previous one's last 22 finished frames, anchored with H3's own guide mechanism so the model cannot change them. Chunk seconds chooses anything shorter, and chunks overlap by at least 22 frames. The default setup for a 24 GB card is about 38 GB: a Q5_K_M GGUF of the pruned FL2VA transformer, a Q4_K_M GGUF of the Qwen3-VL-32B text encoder, the video VAE and the Fun ControlNet-Union 2.0 patch; **H3 PDD 8-step** adds Alibaba PAI's official PDD distillation (1.4 GB, the same "PDD 8-Step" option Wan2GP offers), loaded by the ComfyUI-MiniMax-H3-PDD-Acc nodes that the installer adds. H3's open weights are released under the MiniMax H3 Community License, which does not cover the EU, the UK, South Korea or the USA. ARP will not download or run H3 until **I am licensed to use MiniMax H3** is ticked; tick it only if you are outside those regions or MiniMax has granted you a licence (apply at platform.minimax.io/h3-license). H3 samples without classifier-free guidance, so the negative prompt has no effect and a guide frame is kept as painted at strength 0.5 or more, ignored below. When the global prompt is only the `outpaint` trigger word, ARP gives H3 a plain scene-continuation prompt instead. On the Berlin DPX test clip H3 avoided Wan's borders and joined cleanly, but painted unrelated objects and people (a statue fragment, a group in crimson costumes, a poor copy of someone just out of shot), so for real work use LTX 2.3 with the Oumoumad LoRA, the default.

ARP derives a frame-aligned binary mask from the prepared canvas. **Generation mask overlap** expands only the mask seen by LTX beneath protected source pixels, preventing very thin requested bands from surviving as the green inpaint sentinel after spatial compression. The final Laplacian composite uses the exact requested crop mask and the untouched prepared source—not the green conditioning image—so the hidden overlap cannot leak into the result. Pure-white mask pixels are selected at full resolution after the pyramid boundary blend, ensuring even a very thin top or bottom strip is taken from the generated image. **Mask seam blend** adjusts only the surrounding boundary transition. The models are gated on Hugging Face: access must first be accepted in the browser for the same individual account used by ARP. Authenticate with `hf auth login --force` (or `HF_TOKEN`) if the saved token still receives a 403.

Outpainting is the slowest stage. On local GPUs, a 20 second 720p-ish LTX chunk can still take several minutes, and 10 minutes is not automatically a sign that something is broken. Very short chunk lengths multiply the number of ComfyUI jobs, so use the default 20 seconds unless you need a cut at a precise point.

1080p Outpainting renders at the nearest model-safe multiple-of-32 canvas (for 16:9, 1920×1088) and Recomposition returns it to the requested 1920×1080 delivery size. When RunPod compute is selected for a high-resolution outpaint, ARP excludes common 24/32 GB cards from that job and requests the configured 48 GB-or-larger choices instead.

If outpainting fails immediately with missing `LTXVInpaintPreprocess`, `LTXVLaplacianPyramidBlend`, or `LTXAddVideoICLoRAGuideAdvanced` nodes, fully close ComfyUI, re-run `install_windows.bat`, choose the same ComfyUI directory, then restart ARP/ComfyUI. These nodes come from [ComfyUI-LTXVideo](https://github.com/Lightricks/ComfyUI-LTXVideo), which should live in `ComfyUI\custom_nodes\ComfyUI-LTXVideo`. ARP also uses [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF), installed to `ComfyUI\custom_nodes\ComfyUI-GGUF`, for the lightweight GGUF models.

The installer also adds ARP's Gemma 4 compatibility adjustment to ComfyUI-GGUF for the quantized LTX 2.5 text encoder. If LTX 2.5 reports `Unexpected text model architecture type ... 'gemma4'`, fully close ComfyUI and rerun `install_windows.bat` against the same ComfyUI directory before restarting it.

ARP automatically uses PyTorch cross-attention instead of xFormers when it starts ComfyUI on newer GPUs that the pinned xFormers wheel cannot execute on. If you start ComfyUI yourself on such a GPU and see `No operator found for memory_efficient_attention_forward`, add ComfyUI's `--use-pytorch-cross-attention` launch option.

If you use ComfyUI portable, select either the inner folder that contains `main.py` or the portable parent folder; ARP will look for `ComfyUI\main.py` inside it.

### Shot Detection

Review the detected shots, inspect start/middle/end frames, merge shots that should share a reference, and nudge shot boundaries frame by frame. To split a shot, move the middle slider to the picture where the new shot begins, then press **Split at this picture**. Both halves get a new still from their middle, and Reference Generation counts as open until they are coloured.

If **Single Scenes** has found the scenes of this film already, Shot Detection takes them over instead of searching again, with every split and join you made there. A long scene can still get a second still where its picture has changed. A finished shot list stays as it is when you change the scenes later; the page then says so and offers **Divide the film like there**, which keeps the coloured still of every shot that begins and ends as before. With search settings of its own, or with **Regenerate**, Shot Detection searches for itself.

Flicker, flashes, dirt and black bars are not taken for cuts. Shots shorter than a quarter of a second are not found. See [How the cuts of a film are found](finding-shots.md).

![Shot Detection tab](../assets/screenshots/walkthrough/arp-walkthrough-shot-detection.jpg)

### Reference Generation

Pick the primary reference frame inside each shot, regenerate individual Qwen/OpenAI colour references, delete references you do not like, and add short per-shot prompt notes. For a long pan or another continuity shot, choose **Add Reference**, then scrub that reference's own frame slider to the exact source frame and select **Use Frame**. Additional reference frames remain part of the same shot rather than creating artificial cuts. OpenAI Reference Generation defaults to GPT Image 2.5 Sunburst at maximum quality and the largest supported source-aspect resolution (up to 4K); ARP keeps that high-resolution master rather than shrinking it back to the extracted frame size.

**Method** offers **Qwen 2511 (local)**, **Qwen-Image-2.1 (local, non-commercial)** and **OpenAI API (cloud)**. With OpenAI, **Also send N previous images as references** (N defaults to 3, up to 9) sends the nearest colour references already made, earlier shots first, with each still so the palette stays consistent from shot to shot. Qwen 2511 is always shown the shot's own colour references for its other frames (at most two), so a new reference frame keeps the same colours; **Also send N nearby shots' references** fills any free slot. The references go in vision-only, with each one's colours described in words by Qwen3-VL: given them as plain images, 2511 copies the reference instead of colouring the frame. Every reference has its own prompt and seed. Qwen-Image-2.1 has its own two options, both on by default. **Describe each still** has Qwen3-VL (2.1's own text encoder) write two or three sentences about each still (who is in frame, their poses, the framing, the background) into the prompt, which takes about 4 s per still. **Also send N previous images as references** (default 2, at most 2) then sends the nearest colour references at 448 px. References only go with descriptions: in testing, 2.1 given references without a description of its own frame reproduced the earlier shots (people, framing) instead of colouring the still, while described stills with two 448 px references kept all eleven test shots. Each still made with references is also checked against its grey source, and one whose composition has changed is coloured again without references. Qwen-Image-2.1 runs the same 6-step turbo distill, colourises on a canvas of up to 2048×2048, returns the reference at the still's own size, and runs locally only. It is licensed for research and evaluation only (Qwen Research License), so the tab shows a warning when it is selected; do not use it for a remaster you sell or monetise unless you have a commercial licence from Alibaba. Its weights (about 17 GB) download on first use.

**The same place keeps its colours.** An image model colours every still on its own, so a tree can be green in one still and orange in the next. After DDColor has run, ARP does two things about it. First, another model (DINOv2, 0.1 GB, fetched once) recognises like things, also when the camera stands somewhere else: a fence, a brick wall or a dress gets the colour that it has in most scenes. Small and very dark things can still differ afterwards; decide on those in the Color Bible. Then ARP finds the very same places and people in other stills and gives them the same colours. The still whose colours most of the others confirm leads, so one still that the model got wrong does not spoil the rest. To make one still the model for all others, press **Use these colours in matching shots** on it: every other still that shows the same place or person takes them over, and stills of other places stay as they are. Only colours change, not brightness. The changed stills carry the mark **Edited**; click one and press **Revert** to get it back as it was. This works for corrected and custom images too.

**How strong the colours are** is set with **Colour strength (DDColor, %)**. 100 is what the model makes by itself. Measured against a film with known colours that is about a third too strong, so the preset is 75. Very dark places and black borders stay almost without colour, and **text cards stay black and white**: ARP recognises light writing on a dark ground, and also a letter or a note that is shown on its own on black. It can miss a card with only one short word; remove the colour still of such a shot or replace it with a black and white picture.

**Shots in which the camera moves on** get more stills by themselves with DDColor: one as soon as a third of the picture is new, at most eight for each shot. A still can only colour what it shows. Stills you remove do not come back; switch the setting off under **More stills for shots with much movement**.

![Reference Generation tab](../assets/screenshots/walkthrough/arp-walkthrough-reference-generation.jpg)

### Color Bible

An image model can make the same jacket grey in one shot and brown in the next. In the Color Bible you decide once which colour it has, and it gets that colour in every shot. ARP looks for the objects, you decide; nothing is coloured before that.

1. **Find objects.** ARP looks at the still of every shot and notes what is in it, so every film gets proposals of its own: ships and a dog in one, aeroplanes in the next. It then looks for the up to 12 things that turn up most often, and for the clothes of every person. After the first search the page lists what ARP has seen and in how many shots; tick or untick there and press **Search again**. Under **Something is missing** you can add common things (with the advanced settings any English word). Tick only what the film really shows: asked for a piano that is not there, the model marks something else. This needs Florence-2; **Install the recognition** on the page does that once. With SAM 2.1 installed as well, Florence-2 only finds the places and SAM 2.1 draws the outlines, which is much faster and more exact; without it, a search for many things takes long. Without Florence-2, or for anything it misses, use **Paint an object**: paint over it in one shot, and ARP looks for it in the others.
2. **Decide on colours.** Each card shows one object, the shots it is in and the colours the stills gave it. Plants, grass, the sky and water also come with **the usual colour**; it is chosen already where the still has quite another one, because image models often make plants brown. Name the object, pick the right colour, untick shots where it is something else, then press **Use in … shots**. **Not useful** puts it aside. When the same thing returns from another side, ARP cannot tell that it is the same: under **The same as** it shows what you have decided so far, things of the same kind first, and one click joins the card to that entry and its colour.
3. **Make masks.** A mask tells ARP where the object is in every frame. SAM 2.1 follows it if installed; otherwise ARP follows the motion of the picture, which suits calm shots.
4. **Colourise.** Only the shots concerned are coloured again.

Look through the cards yourself: recognition misses objects, especially people who are small or in a crowd. A colour you choose here is a decision, not a historical fact.

**Advanced: all entries, and editing by hand** holds the entries themselves, with characters, appearance variants, locations and shot ranges. **Anchor chroma strength** on Colorization sets how far a colour is pulled: 1, the preset, gives the object the stored colour, less leaves more of what the still had. In shade the same colour is weaker and in sunlight stronger, as on a real cloth.

### Colorization

**OSI Masked LAB** is the preset and the only method the commercial guard allows without further confirmations. It carries the colours of the reference stills through the shot along the motion and leaves the brightness of the source unchanged. Colour gets less reliable the further a frame is from its reference, so add references where a pan or movement brings in new content.

**Check the colours** compares the coloured film with its stills and marks every shot **Colours fine**, **Worth a look** or **Colours wrong**, with the reason and the frame. It runs by itself after colouring. **Fix marked shots** adds a coloured still where each marked shot goes wrong and colours only these shots again. The check finds grey areas and colours that no still has; whether a colour is beautiful or historically right is for you to judge.

Review each shot's colour references alongside the corresponding colourized video segment. **LTX Colorizer** (LTX 2.3 Colorization IC-LoRA, Q4_K_M GGUF, fits 24 GB) uses every reference of a shot as a guide frame, plus optical-flow-warped colour-only guides every 32 frames so colour does not fade between references. Unlike the Lab-based models it can change a shade as well as a hue, so a near-white object can become dark red. Each shot can be rendered as one chunk (**LTX max chunk length**, default 15 s), and LoRA strength can be set per shot and guide strength per reference; only shots whose settings changed are rendered again. **CMNET2** preloads every reference frame for a shot into permanent memory and is the local multi-reference option. **OpenAI Cloud** also receives every reference. ColorMNet and Deep Exemplar deliberately use Reference 1 only.

Because Dearchive can introduce colour of its own, ARP converts extracted source stills and the video stream back to neutral grayscale before reference generation and before Deep Exemplar, ColorMNet, or CMNET2. The generated colour reference stays in colour and guides the selected model as usual. OpenAI Cloud is the exception: it may retain existing colour evidence when enhancing footage.

![Colorization tab](../assets/screenshots/walkthrough/arp-walkthrough-colorization.jpg)

### Recomposition

Preview and tune the final blend: outpainted video at the bottom, original source in the center with feathered edges, and the colorized layer contributing chroma on top.

**Reference luminance matching** compares each approved colour reference with its original black-and-white reference and derives a bounded tonal curve for that shot. The compositor applies one fixed curve across the entire shot before adding colour chroma, which brings the moving lighting and contrast closer to the reference without introducing frame-by-frame exposure flicker. It defaults to 70% strength so source shadow and highlight detail remain protected; disable it to retain the original monochrome luminance exactly.

![Recomposition tab](../assets/screenshots/walkthrough/arp-walkthrough-recomposition.jpg)

### Create Audio Track

Puts a sound on the film. Switch the step on in the Overview, open its page and choose **Your sound file**: WAV, FLAC, MP3, M4A, AAC, OGG or Opus. This needs no AI model, no ComfyUI and no download, and the commercial guard lets it pass. If you want to sell the film, you need the right to use the sound.

The page plays your sound and says how its length fits the film. The film itself is never made longer or shorter. Its picture is copied as it is, unless the film still has to be saved in the format you chose on the page **Output**. Only the choices that matter for your file are shown:

| Choice | Preset | What it does |
|---|---|---|
| **Sound that the film already has** | Replace it | Or keep it and mix your sound with it. |
| **If your sound is shorter than the film** | Quiet after it | Or repeat it until the film ends. |
| **Volume** | 0 dB | 0 leaves your sound as loud as it is in the file. |
| **Fade out at the end** | 3 seconds | Shown when the film cuts your sound off or your sound is repeated. |
| **Start of the sound** | 0 seconds | `5` begins five seconds after the first picture, `-5` leaves out the first five seconds of your sound. |

The finished film has stereo sound; a file with more channels is mixed down. If you change the file or a choice, this step runs again, and Upscaling after it to take the new sound along. Another film starts without a sound file.

Without a file, AI models can make music (Stable Audio Open) and sound effects (MMAudio) for a silent film. Their licences are not cleared for commercial use, so the guard refuses them, and they need ComfyUI and large downloads. See [the notes on these models](../workflows/audio/README.md).

### Output

Until every step that is switched on is done and up to date, the page says **Not finished yet**, names the steps that are missing, and shows the newest film as **Interim version**. When all of them are done, it shows the finished film under its own name:

- **Before** and **After** switch between the source film and the finished one at the same moment.
- **Open folder** opens the folder with the film, **Save as…** saves a copy where you want it. Both work on the computer that runs ARP. **Open folder** is there for films in `output/` only.
- With **Advanced settings** shown, the page also names the file.

**Format of the finished film** decides how the film is saved. All steps that write a finished film (Recomposition, the soundtrack, Upscaling) follow it, so choose it before they run: another format later makes them run again.

| Format | File | For |
|---|---|---|
| **H.264, plays everywhere** (as before) | `.mp4`, 8 bit | Watching on any device. |
| **HEVC, 10 bit** | `_10bit.mp4` | Soft gradients without stripes, on newer televisions and computers. |
| **ProRes 422 HQ, master file** | `.mov`, 10 bit, uncompressed sound | A distributor, a cinema or an editor. About 80 GB for one hour in Full HD. |

A film that was only restored stays a working file at first (**As ARP works with it**). Choose a format, and ARP saves it as a film file in one more step. A browser cannot play ProRes, and not every browser plays HEVC; the page says so then. HEVC and ProRes may need a licence of their own when you sell films or devices, see [the licence notes](model-license-audit.md).

**Subtitles** of the source film are taken over into the finished film, also for a part of the film, where they start at the right moment. Text subtitles fit into every format. Subtitles that are pictures, as on DVD and Blu-ray, do not fit into MP4 and MOV files: the page and the log name the ones that are left out. A film that was only restored and stays as ARP works with it is saved as `.mkv` and keeps them all.

![Output tab](../assets/screenshots/walkthrough/arp-walkthrough-output.jpg)

### Cached Files

Shows how much room the files take that ARP made on the way, one line for each step; **Show the files** names them. **Delete temporary files** deletes what ARP can make again, and never a finished film. Those stand in a group of their own, **Finished films**, with their own button.

### Upscaling and source motion

The Upscaling page offers four backends. **FlashVSR** remains the fast, established refiner. **SeedVR2** is a heavier one-step video restoration model; the practical default is its 3B FP8 model with five-frame batches for temporal consistency, VAE tiling, VRAM preservation, and balanced BlockSwap. SeedVR2 models download automatically on first use. **LTX 2.5 Pixel Spatial** uses Lightricks' official 2x IC-LoRA with the 2.5 distilled transformer; it synthesizes fine detail from a half-resolution reference and is therefore slower and more creative. Preview identity-critical archival shots before committing to either generative path. The LTX gated LoRA downloads on first use after Hugging Face access has been accepted for `Lightricks/LTX-2.5-22b-IC-LoRA-Pixel-Spatial-Upscaler`.

**LTX 2.5 CQ Enhancer** runs CQdesign's generative restoration LoRA before upscaling. The LoRA has no licence, so the commercial model guard blocks it. It restores detail at 720p rather than enlarging, so a second backend (FlashVSR, SeedVR2, LTX 2.5 Pixel Spatial or a plain Lanczos resize, chosen with **Then upscale with**) takes the restored video to the target size; **None** delivers CQ's render at its working size instead. The LoRA expects 30 fps; ARP converts each chunk to 30 fps and back, so every source frame comes back once at the source frame rate. By default it reuses the installed distilled transformer; the **Dev** base reproduces the author's recipe (dev transformer plus the distilled LoRA at 0.5) at the cost of about 25 GB of extra downloads. By default the CQ render's own colour is kept, which usually looks natural; it can colourise black-and-white film, though, so **CQ colour** can instead keep the source's colour and take only brightness detail from CQ, leaving colour to the Colorize stage. It is also strongly generative: faces can be redrawn, so preview identity-critical shots and use per-shot AI strength where needed. The restored 720p render is cached, so changing only the finishing backend does not rerun it.

AI video upscalers can make motion look unnaturally crisp when they reconstruct every frame without the source exposure blur. **Default AI upscale strength** controls a final blend between the full AI render and a conventional Lanczos resize of the same source. Lowering it restores source-derived motion blur and reduces the stop-motion quality without synthesizing new ghost trails.

Selecting Upscaling also enables Shot Detection. The Upscaling page exposes AI strength per shot: a hard cut switches strength on the cut, while a transition marked **Fading transition** in Shot Detection interpolates the strength across the configured crossfade duration. The full-strength AI render is cached separately, so changing only these blend decisions does not rerun the upscale.

### Settings

Settings begins with what everybody needs: the language, the protection of licences, and **What your film still needs**. That list names the programs, keys, models and disk space that are missing for the steps still open, with the button or the field that mends it. Everything else is under **Advanced settings**, in groups: programs and licences of single AI models, working files and memory, ComfyUI with its queue and log, cloud computing, Qwen, OpenAI and the defaults for outpainting. Every field is saved as soon as it is changed.

## ComfyUI And Models

ARP uses ComfyUI as the backend for the AI-heavy stages. The current intended stack includes:

- LTX 2.3 distilled GGUF Q4_K_M for lightweight outpainting.
- CUDA-accelerated automatic light/dark DeVignette correction for optional archive repair.
- Masked ProPainter video inpainting for optional AI DeScratch (non-commercial NTU S-Lab licence).
- LTX 2.3 Dearchive IC-LoRA for optional generative archive cleanup.
- LTX 2.3 distilled GGUF Q4_K_M and eight-step schedule for Dearchive and lightweight outpainting.
- Configurable 540p/720p/1080p/source Dearchive processing and delivery resolution.
- Official LTX 2.3 v0.9 in/outpainting IC-LoRA (full-resolution mask-conditioned pass).
- SeedVR2, LTX 2.5 Pixel Spatial Upscaler and the LTX 2.5 CQ Enhancer restoration LoRA as alternatives to FlashVSR.
- Qwen Image Edit 2511 GGUF Q4_K_M for still reference colorization.
- Qwen Image Edit Lightning LoRA.
- Deep Exemplar reference-guided video colorization.
- ColorMNet single-reference and CMNET2 multi-reference video colorization.
- Optional OpenAI Cloud per-frame colour enhancement with resumable caching.

The repo stores orchestration code, GUI code, workflows, wrappers, docs, and small assets. Runtime media, model caches, ComfyUI installs, and generated outputs are ignored by Git.

ARP bundles the ComfyUI workflow JSONs it needs to queue jobs:

- `workflows/cleanup_ltx/DeArchive.json` for LTX Dearchive cleanup.
- `workflows/outpaint_ltx/outpaint_LTX-IC.json` for LTX IC outpainting.
- `workflows/qwen_image_edit/Image Edit (Qwen 2511).json` for Qwen Image Edit reference frames and outpaint guide frames.

Deep Exemplar and ColorMNet video colourisation do not use saved workflow JSON files; ARP builds those ComfyUI API prompts directly from the selected source, manifest, and method. CMNET2 runs directly through its bundled Python runtime rather than ComfyUI. ComfyUI itself and model weights remain external dependencies. ARP bundles the required custom-node packages and CMNET2 runtime source where their licenses allow redistribution; see `vendor/comfyui_custom_nodes/README.md` and `vendor/cmnet2/README.md`.

## Folder Layout

```text
input/                                   Optional source clips
intermediate/cleaned/                    Clean Up outputs at the selected Dearchive resolution
intermediate/stabilized/                 Lossless, scene-aware stabilization outputs
intermediate/outpaint_prepared/          Expanded/lifted clips prepared for LTX
intermediate/outpainted/                 Widescreen/outpainted clips
intermediate/outpainted_references/      Per-shot black-and-white reference stills
intermediate/outpainted_references_color/ Qwen colorized reference stills
intermediate/outpainted_colorized/       Reference-guided colorized video
manifests/references/                    Shot/reference manifests
output/reassembled/                      Final composited masters
workflows/                               Bundled ComfyUI workflows used by ARP
vendor/comfyui_custom_nodes/             Bundled ComfyUI custom nodes used by ARP
wrappers/                                Batch/shell entry points
assets/branding/                         Logo, icons, and GitHub artwork
assets/screenshots/                      README screenshots
```

## Resume Behavior

ARP writes `.sig.json` sidecars beside generated outputs. If inputs and settings still match, a rerun can reuse existing work. If the source, prompt, workflow, crop, aspect ratio, or other relevant setting changes, the dependent output is regenerated.

The GUI is also designed around deterministic intermediate paths. When one stage completes, the next stage's input fields are populated automatically.

## Direct Script Use

The GUI is the recommended way to use ARP, but the backend scripts are still normal command-line tools. If you want to wire ARP into your own pipeline, look in `wrappers/` for entry points such as `cleanup_video.bat`, `stabilize_video.bat`, `outpaint_video.bat`, `generate_references.bat`, `qwen_colorize_references.bat`, `colorize_video.bat`, and `final_composite.bat`.

Those scripts are what the GUI calls internally, and the GUI shows the equivalent command before running a stage.

## Licensing Notes

Check the licenses for every model, workflow, and source film you use. This repo is orchestration software; it does not grant rights to source films, model weights, LoRAs, ComfyUI custom nodes, Qwen models, Deep Exemplar, or other third-party components.
