# Upscaling without the page

`scripts/upscale_job.py` upscales a film with SeedVR2 in ComfyUI and is meant for scripts and agents. It is safe on a
computer where a second ComfyUI does other work.

```bash
.venv/bin/python scripts/upscale_job.py start --input film.mp4 --comfy-url http://127.0.0.1:8189 --comfy-dir /path/to/ComfyUI
```

```bash
.venv/bin/python scripts/upscale_job.py status 1
```

```bash
.venv/bin/python scripts/upscale_job.py cancel 1
```

`start` returns at once with the number of the job. Every call prints one JSON object:

```json
{"ok": true, "job": 1, "state": "running", "percent": 40, "message": "", "comfy": ["http://127.0.0.1:8189"], "busy": [], "output": "...", "log": "..."}
```

- `state` is `starting`, `running`, `cancelling`, `done`, `failed` or `cancelled`. The last three are final.
- After a refusal, `ok` is `false`, `error` holds a fixed word, `message` explains it, and the exit code is 2.
- `comfy` lists the addresses in use, `busy` those that are doing other work right now. `message` says the same in words.
- `status` without a number shows the newest job. It reads only files and never asks ComfyUI.

| `error` | Meaning |
|---|---|
| `bad_arguments`, `bad_address` | Something is missing or misspelled. The address needs `http://` and a port. |
| `protected_port` | The only address is, or leads to, port 8188. |
| `comfy_unreachable` | No ComfyUI answers at the address. |
| `comfy_busy` | Every named ComfyUI is working on something else. |
| `job_running` | Another job of this command is still running. |
| `nodes_missing`, `model_missing` | ComfyUI lacks a node or a model file. |
| `comfy_folder` | `--comfy-dir` or `--comfy-output` does not fit that ComfyUI. |
| `input_missing`, `input_unreadable`, `output_exists` | About the film or the finished file. |
| `unknown_job` | There is no job with that number. |
| `internal` | Anything unexpected; see `message`. |

Further options of `start`: `--height` (720, 1080, 1440 or 2160; 1080 unless given), `--output` (a new `.mp4`),
`--batch-size` and `--batch-overlap` (how many frames SeedVR2 works on together, and how many two of these batches share) and
`--comfy-output` (only if ComfyUI does not say where it writes).

## Two ComfyUI at once

A second `--comfy-url` shares the sections of the film (about 6 seconds each) between two ComfyUI of the same
installation, for example one on each graphics card:

```bash
.venv/bin/python scripts/upscale_job.py start --input film.mp4 --comfy-url http://127.0.0.1:8189 --comfy-url http://127.0.0.1:8188 --comfy-dir /path/to/ComfyUI
```

To make this the normal case, put the addresses into `.ai_remaster_config.json` in the folder of the program, next to
`comfy_dir`. Then `start` needs only `--input`:

```json
{"comfy_dir": "/path/to/ComfyUI", "upscale_comfy_urls": "http://127.0.0.1:8189 http://127.0.0.1:8188"}
```

**Leave one out for a job:** add `--without 8188` (or the other port) to `start`. Nothing at all is sent to that ComfyUI.
Do this whenever a longer piece of work is going on there. The command only sees the queue, and between two items of
such work the queue is empty for a moment, so the ComfyUI looks free although it is not.

- If one ComfyUI is busy at the start, the job runs on the other alone and names the busy one. If both are, nothing starts.
- If other work arrives on the second address in use, no further section goes there and the first does the rest. On the
  first, or the only one, the job waits until the other work is done.
- A section that already runs is finished first, so other work can wait for that long.
- An error on the second address, such as too little memory, only ends its part. An error on the first ends the job.
- Port 8188 is possible only as one of two named addresses.
- A film of a single section uses the first address only.

## What it never does

- **Use port 8188 unasked.** There is no default address, and on its own that port is refused before anything is sent. While a job runs, its processes can open connections to the given addresses only (`scripts/comfy_guard.py`).
- **Stop the work of others.** It cancels its own prompts by their id. ComfyUI before 0.3.57 cannot stop one named
  prompt; there the section in progress finishes by itself and the job stays `cancelling` until then.
- **Unload models** (`/free`), **start ComfyUI**, or **download models**. It uses `seedvr2_ema_3b_fp16.safetensors` and
  refuses to start if that file or the VAE is missing, because the nodes would otherwise fetch them.

This holds for this command only. The page keeps using the ComfyUI in its settings, which is on port 8188 unless changed.

## A quick trial

Two seconds of film, 48 pictures (*Tears of Steel*, (CC) Blender Foundation, CC BY 3.0):

```bash
ffmpeg -ss 60 -i https://storage.googleapis.com/shaka-demo-assets/tos/video_480p_1M.mp4 -t 2 -an -vf "hue=s=0,noise=alls=12:allf=t" -c:v libx264 -crf 14 -pix_fmt yuv420p probe.mp4
```

Then `start` with `--input probe.mp4 --height 720`.
