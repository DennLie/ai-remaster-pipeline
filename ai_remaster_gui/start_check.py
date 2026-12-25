"""What is missing for the steps that are about to run, said in one list before the first of them begins.

Everything is looked up on this computer. Nothing here asks the internet, starts a program or changes a setting.
"""

from __future__ import annotations

import importlib.util
import sys
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from . import color_bible_autofill as autofill
from . import color_bible_autofill_api as autofill_api
from . import disk_space, film_output, lifecycle, own_sound
from .cloud import stage_uses_runpod
from .config import SCRIPTS, comfy_dir_for
from .image_segmenters import DEFAULT_IMAGE_SEGMENTER_REGISTRY
from .models import STAGES, generated_sounds
from .system_status import flashvsr_hardware_warning, system_status

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))
import deblur_models  # noqa: E402
import dependency_manager as dm  # noqa: E402
from model_paths import huggingface_cache_dir, resolve_comfy_model_path  # noqa: E402

Settings = Mapping[str, Mapping[str, str]]
Values = Mapping[str, str]
Item = dict[str, Any]
Download = tuple[list[Path], float, str]    # the files, gigabytes if they are known, and the names for experts

OBJECTS = "objects"         # the search for the Color Bible, with which the preparation of a film ends
TITLES = {**{stage.key: stage.title for stage in STAGES}, OBJECTS: autofill_api.FIND_LABEL}
FLORENCE = ("florence-community/Florence-2-large", "model.safetensors", 1.6)
DDCOLOR_SIZE = {"piddnad/ddcolor_modelscope": 0.9}
DINOV2_SIZE = 0.1


def _on(values: Values, key: str, default: str = "false") -> bool:
    return str(values.get(key, default)).lower() == "true"


def needs_comfy(stage_key: str, values: Values) -> bool:
    """Whether this step, as it is set up, has its work done by ComfyUI on this computer."""
    method = values.get("method", "")
    if stage_uses_runpod(stage_key, dict(values)):
        return False
    if stage_key == "colour":
        return (method or "osi_masked_lab") not in {"openai", "cmnet2", "osi_masked_lab"}
    if stage_key == "references":
        return (method or "qwen") not in {"openai", "ddcolor"} and values.get("reference_runner", "guided_only") != "ddcolor_only"
    if stage_key == "cleanup":
        return _on(values, "dearchive", "true")
    if stage_key == "audio":
        return bool(generated_sounds(values))
    return stage_key in {"outpaint", "upscale"}


# ── models ────────────────────────────────────────────────────────────────────


def hub_models(stage_key: str, values: Values) -> Iterator[tuple[list[dm.HfModel], float]]:
    """The models that a step fetches into the folders of ComfyUI, in groups whose size is known together (else 0)."""
    method = values.get("method", "")
    if stage_key == "outpaint":
        model = values.get("outpaint_model", "oumoumad")
        if model == "wanvace":
            yield dm.WAN_VACE_OUTPAINT_MODELS, 19
        elif model == "h3":
            yield dm.H3_OUTPAINT_MODELS, 38
            if _on(values, "h3_pdd"):
                yield [dm.H3_PDD_FILE], 1.4
        elif model == "ltx25":
            yield [*dm.LTX25_OUTPAINT_MODELS, dm.OUTPAINT_LORA_FILES[0]], 0
        else:
            yield [*dm.LTX_VIDEO_MODELS, dm.OUTPAINT_LORA_FILES[model == "oumoumad"]], 0
        if _on(values, "seed_qwen_guides"):
            yield dm.QWEN_IMAGE_EDIT_MODELS, 0
    elif stage_key == "cleanup" and needs_comfy(stage_key, values):
        yield dm.CLEANUP_MODELS, 0
    elif stage_key == "references" and needs_comfy(stage_key, values):
        if method == "qwen21":
            yield [dm.QWEN_IMAGE_21_TURBO_MODEL, *dm.QWEN_IMAGE_21_SHARED_MODELS], 17
        else:
            yield dm.QWEN_IMAGE_EDIT_MODELS, 0
    elif stage_key == "colour" and method == "ltx":
        yield [*dm.LTX_COLORIZE_MODELS, dm.QWEN_IMAGE_21_SHARED_MODELS[0]], 0
    elif stage_key == "audio":
        generated = generated_sounds(values)
        if "create_music" in generated:
            yield dm.MUSIC_MODELS, 0
        if "create_sfx" in generated:
            yield dm.SFX_MODELS, 0
    elif stage_key == "upscale":
        if method == "ltx25cq":
            dev = values.get("cq_base") == "dev"
            yield [*dm.LTX25_CORE_MODELS[dev:], dm.LTX25_CQ_ENHANCER_LORA_MODEL], 0
            if dev:
                yield dm.LTX25_DEV_BASE_MODELS, 25
        if (values.get("cq_finish") if method == "ltx25cq" else method) == "ltx25":
            yield dm.LTX25_PIXEL_UPSCALE_MODELS, 0


def _uses_ddcolor(values: Values) -> bool:
    return values.get("method") == "ddcolor" or values.get("method") != "openai" and values.get("reference_runner") in ("auto", "ddcolor_only")


def _in_cache(repo: str, name: str) -> bool:
    folder = huggingface_cache_dir(Path.home() / ".cache" / "huggingface" / "hub") / f"models--{repo.replace('/', '--')}" / "snapshots"
    return any(folder.glob(f"*/{name}"))


def _recognises(settings: Settings) -> bool:
    return DEFAULT_IMAGE_SEGMENTER_REGISTRY.availability_info("florence2", settings=settings)["available"]


def _downloads(stage_key: str, settings: Settings) -> Iterator[Download]:
    """What this step fetches before it can work."""
    values = settings.get(stage_key, {})
    if stage_key == OBJECTS:
        if _recognises(settings) and not _in_cache(*FLORENCE[:2]):
            yield [], FLORENCE[2], FLORENCE[0]
        return
    comfy = Path(comfy_dir_for())
    for group, size in hub_models(stage_key, values):
        gone = [model for model in group if not resolve_comfy_model_path(comfy, model.destination).exists()]
        if gone:
            yield [resolve_comfy_model_path(comfy, model.destination) for model in gone], size, ", ".join(Path(model.destination).name for model in gone)
    if stage_key == "references" and _uses_ddcolor(values) and not values.get("ddcolor_model_path"):
        repo, target = dm.resolve_ddcolor_target(values.get("ddcolor_model") or "piddnad/ddcolor_modelscope")
        if not target.is_file() and not _in_cache(repo, "pytorch_model.bin"):
            yield [target], DDCOLOR_SIZE.get(repo, 0), repo
    if stage_key == "references" and _uses_ddcolor(values) and not dm.DINOV2_TARGET.is_file() and not _in_cache(dm.DINOV2_REPO, "pytorch_model.bin"):
        yield [dm.DINOV2_TARGET], DINOV2_SIZE, dm.DINOV2_REPO
    if stage_key == "upscale":
        # The packages of ComfyUI fetch these themselves.
        method = values.get("cq_finish", "flashvsr") if values.get("method") == "ltx25cq" else values.get("method", "flashvsr")
        name = {"flashvsr": values.get("flashvsr_model") or "FlashVSR-v1.1", "seedvr2": values.get("seedvr2_model") or "seedvr2_ema_3b_fp8_e4m3fn.safetensors"}.get(method)
        path = comfy / "models" / ("SEEDVR2" if method == "seedvr2" else "") / (name or "")
        if name and not path.exists():
            yield [path], 0, name


# ── the list ──────────────────────────────────────────────────────────────────


def _item(what: str, do: str, steps: Iterable[str], *, page: str = "", stops: bool = True, sizes: Mapping[str, float] | None = None, names: str = "", **here: str) -> Item:
    """`here` is what the settings offer to mend it on the spot: the environment to install, or the setting to fill in (key)."""
    keys = list(dict.fromkeys(steps))
    return {
        "what": what, "do": do, "page": page, "stops": stops, "names": names, "keys": keys, **here,
        "steps": [{"step": TITLES.get(key, key), "size": (sizes or {}).get(key, 0)} for key in keys],
    }


def _programs(settings: Settings, steps: list[str]) -> Iterator[Item]:
    comfy = [key for key in steps if needs_comfy(key, settings.get(key, {}))]
    if comfy and (reason := lifecycle.comfy_missing()):
        yield _item(*reason, comfy)
    neural = [key for key in steps if key == "enhancement" and settings.get(key, {}).get("method") in deblur_models.MODELS]
    for key in neural:
        if not (deblur_models.MODEL_ROOT / "models" / deblur_models.MODELS[settings[key]["method"]][2]).is_file():
            yield _item("The model for the chosen method is not installed", "ARP does not fetch it by itself. Choose another method on the page of this step.", neural, page=key)
    if "references" in steps and _uses_ddcolor(settings.get("references", {})) and importlib.util.find_spec("torch") is None:
        yield _item("A part of ARP is missing (PyTorch)", "Run the installation of ARP again.", ["references"])
    if (comfy or neural) and system_status().get("cuda", {}).get("available") is False:
        yield _item("No NVIDIA graphics card was found", "These steps are made for one. Without it they fail or take very long. Switch them off, or choose other methods.", [*neural, *comfy], stops=False)
    if "upscale" in comfy and "flashvsr" in (settings["upscale"].get("method", "flashvsr"), settings["upscale"].get("cq_finish")) and (warning := flashvsr_hardware_warning()):
        yield _item("This graphics card is too old for the chosen method", warning, ["upscale"], page="upscale")
    if OBJECTS in steps and not _recognises(settings):
        yield _item("ARP cannot look for objects by itself yet", "The recognition of objects (Florence-2) is not installed. You can also draw the objects yourself on the page Color Bible.", [OBJECTS], page="settings", stops=False, install="transformers_seg")
    if "colour" in steps and settings.get("colour", {}).get("method") == "osi_masked_lab" and autofill_api.waiting(dict(settings))["masks"] and autofill.installed_tracker(settings) is None:
        yield _item("The colours of the Color Bible cannot be carried through the film yet", "The program that follows objects (SAM 2.1) is not installed.", ["colour"], page="settings", install="sam2_family")


def _permissions(app: Any, settings: Settings, steps: list[str]) -> Iterator[Item]:
    cloud = [key for key in steps if stage_uses_runpod(key, dict(settings.get(key, {})))]
    if cloud and not settings.get("cloud", {}).get("runpod_api_key", "").strip():
        yield _item("The key for RunPod is missing", "You get it from your account at RunPod. Or let these steps run on this computer.", cloud, page="settings", key="cloud.runpod_api_key")
    openai = [key for key in steps if key in ("references", "colour") and settings.get(key, {}).get("method") == "openai"]
    if openai and not settings.get("references", {}).get("openai_api_key", "").strip():
        yield _item("The key for OpenAI is missing", "You get it from your account at OpenAI. Or choose another method for these steps.", openai, page="settings", key="references.openai_api_key")
    if "outpaint" in steps and settings["outpaint"].get("outpaint_model") == "h3" and not _on(settings["outpaint"], "h3_license_confirmed"):
        yield _item("The chosen model needs a licence", dm.H3_LICENSE_REQUIRED, ["outpaint"], page="outpaint")
    asked = [key for key in steps if key not in cloud and app.waits_for_consent(key)]
    if asked:
        yield _item("The licence of a model has to be accepted first", "ARP opens the page for it when the step begins. Sign in there and accept the licence, then start again.", asked)
    if "audio" in steps and (problem := own_sound.problem(settings)):
        yield _item("There is no sound for the film yet", problem, ["audio"], page="audio")
    writers = [key for key in steps if key in film_output.WRITERS]
    if writers and (problem := film_output.problem(settings)):
        yield _item("The finished film cannot be saved in the chosen format", problem, writers, page="output")


def _room(settings: Settings, steps: list[str]) -> Iterator[Item]:
    if problem := disk_space.shortage(disk_space.TO_START):
        yield _item("There is not enough room on the disk", problem, steps, page="cache")
    sizes: dict[str, float] = {}
    names, needed, folder = [], 0.0, None
    for key in steps:
        if key != OBJECTS and stage_uses_runpod(key, dict(settings.get(key, {}))):
            continue
        found = list(_downloads(key, settings))
        if not found:
            continue
        # One size that is not known makes the sum of the step unknown.
        sizes[key] = sum(size for _, size, _ in found) if all(size for _, size, _ in found) else 0
        for files, size, name in found:
            needed += size
            names.append(name)
            folder = folder or next(iter(files), None)
    if not sizes:
        return
    if needed and folder and (left := disk_space.free(folder)) is not None and left < needed + disk_space.TO_CONTINUE:
        room = f"They have to be downloaded and need {needed:.0f} GB, and {left:.0f} GB are free where they are kept ({folder.parent}). Make room there first."
        yield _item("There is not enough room for the AI models", room, sizes, sizes=sizes, names=", ".join(names), page="cache")
        return
    yield _item(
        "AI models have to be downloaded", "ARP does this by itself, and only once. It needs the internet for it. Large ones can take hours.",
        sizes, sizes=sizes, names=", ".join(names), stops=False,
    )


def steps_of(app: Any, run: Mapping[str, Any]) -> list[str]:
    """The steps that this run would begin: one, all that are not finished, or those up to the coloured stills.
    The goal "all" is no run: it asks for everything that this film still needs, with the search for objects."""
    if stage_key := str(run.get("stage", "")):
        return [stage_key] if stage_key in TITLES else []
    rows = app.phase_progress()["stages"]
    order = [row["key"] for row in rows]
    prepare = run.get("goal") == "prepare"
    if prepare and "references" in order:
        rows = rows[: order.index("references") + 1]
    steps = [row["key"] for row in rows if row["percent"] < 100]
    colour = app.settings.get("colour", {})
    if (prepare or run.get("goal") == "all") and app.colorize_enabled() and colour.get("method") == "osi_masked_lab" and not autofill_api.waiting(app.settings)["searched"]:
        steps.append(OBJECTS)
    return steps


def missing(app: Any, run: Mapping[str, Any]) -> dict[str, Any]:
    """The list, what stops a step first, and whether the run can begin at all."""
    steps, settings = steps_of(app, run), app.settings
    if not steps:
        return {"missing": [], "begins": True}
    items = [*_programs(settings, steps), *_permissions(app, settings, steps), *_room(settings, steps)]
    items.sort(key=lambda item: not item["stops"])
    held = {key for item in items if item["stops"] for key in item["keys"]}
    return {"missing": items, "begins": steps[0] not in held}
