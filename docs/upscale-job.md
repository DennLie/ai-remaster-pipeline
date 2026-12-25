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
{"ok": true, "job": 1, "state": "running", "percent": 40, "message": "", "output": "...", "log": "..."}
```

- `state` is `starting`, `running`, `cancelling`, `done`, `failed` or `cancelled`. The last three are final.
- After a refusal, `ok` is `false`, `error` holds a fixed word, `message` explains it, and the exit code is 2.
- `status` without a number shows the newest job. It reads only files and never asks ComfyUI.

| `error` | Meaning |
|---|---|
| `bad_arguments`, `bad_address` | Something is missing or misspelled. The address needs `http://` and a port. |
| `protected_port` | The address is, or leads to, port 8188. |
| `comfy_unreachable` | No ComfyUI answers at the address. |
| `comfy_busy` | That ComfyUI is working on something else. |
| `job_running` | Another job of this command is still running. |
| `nodes_missing`, `model_missing` | ComfyUI lacks a node or a model file. |
| `comfy_folder` | `--comfy-dir` or `--comfy-output` does not fit that ComfyUI. |
| `input_missing`, `input_unreadable`, `output_exists` | About the film or the finished file. |
| `unknown_job` | There is no job with that number. |
| `internal` | Anything unexpected; see `message`. |

Further options of `start`: `--height` (720, 1080, 1440 or 2160; 1080 unless given), `--output` (a new `.mp4`) and
`--comfy-output` (only if ComfyUI does not say where it writes).

## What it never does

- **Use port 8188.** The address has to be given each time, and 8188 is refused before anything is sent. While a job
  runs, its processes can open connections to the given address only (`scripts/comfy_guard.py`).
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
