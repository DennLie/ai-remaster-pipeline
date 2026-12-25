"""Which Color Bible colour applies to which masked object in a shot.

Colouring and Color QC both ask this module, so a shot is judged against exactly
the colour it was rendered with. Only approved assignments and approved references
count; drafts, proposals and rejected entries never reach a picture.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .color_science import srgb_to_lab
from .rle_masks import MaskObjectMetadata

# How a mask can be linked to an entry, best first. A costume beats its character: two
# costumes of one character may appear in the same shot.
_LINK_VARIANT, _LINK_ENTITY, _LINK_NAME = 3, 2, 1


@dataclass(frozen=True)
class ShotTarget:
    """The approved colour of one entry in one shot."""

    entity_type: str
    entity_id: str
    variant_id: str
    name: str
    chroma: tuple[float, float]
    stats: dict[str, Any]

    @property
    def anchor(self) -> tuple[float, ...]:
        """a* and b* to reach, and the L* they were decided at if it is known."""
        for key in ("L", "median_L", "p50_L"):
            light = self.stats.get(key)
            if light:
                return *self.chroma, float(light[len(light) // 2] if isinstance(light, (list, tuple)) else light)
        return self.chroma


@dataclass
class ShotTargets:
    """Colours of a shot by mask object ID, plus what could not be linked."""

    by_object: dict[int, ShotTarget] = field(default_factory=dict)
    unlinked_masks: list[str] = field(default_factory=list)
    entries_without_mask: list[str] = field(default_factory=list)
    entries_without_colour: list[str] = field(default_factory=list)

    def anchors(self) -> dict[int, tuple[float, ...]]:
        return {obj_id: target.anchor for obj_id, target in self.by_object.items()}

    def signature(self) -> list[list[Any]]:
        """Changes exactly when the picture would: object and colour, not database IDs or dates."""
        return [[obj_id, *(round(value, 3) for value in target.anchor)] for obj_id, target in sorted(self.by_object.items())]

    def warnings(self) -> list[str]:
        messages = [f"mask '{name}' belongs to no Color Bible entry in this shot, its colour is left as it is" for name in self.unlinked_masks]
        messages += [f"'{name}' has no approved colour" for name in self.entries_without_colour]
        messages += [f"'{name}' has no mask in this shot" for name in self.entries_without_mask]
        return messages


def _normalized(text: Any) -> str:
    return " ".join(str(text or "").replace("_", " ").split()).casefold()


def chroma_from_lab_stats(stats: Any) -> tuple[float, float] | None:
    """Median a*, b* of stored statistics, in any of the spellings older databases use."""
    if not isinstance(stats, dict):
        return None
    for key_a, key_b in (("a", "b"), ("median_a", "median_b"), ("p50_a", "p50_b")):
        a_value, b_value = stats.get(key_a), stats.get(key_b)
        if a_value is None or b_value is None:
            continue
        try:
            if isinstance(a_value, (list, tuple)) and isinstance(b_value, (list, tuple)):
                if not a_value or not b_value:
                    continue
                a_value, b_value = a_value[len(a_value) // 2], b_value[len(b_value) // 2]
            return float(a_value), float(b_value)
        except (TypeError, ValueError):
            continue
    return None


def stats_from_palette(palette: Any) -> dict[str, Any] | None:
    """Statistics for a typed target palette: its first colour is the one to reach."""
    if isinstance(palette, str):
        try:
            palette = json.loads(palette)
        except ValueError:
            palette = [palette]
    for item in palette if isinstance(palette, (list, tuple)) else []:
        code = str(item.get("hex") if isinstance(item, dict) else item or "").strip().lstrip("#")
        if len(code) != 6:
            continue
        try:
            rgb = np.array([[[int(code[i : i + 2], 16) for i in (0, 2, 4)]]], dtype=np.uint8)
        except ValueError:
            continue
        lightness, a_value, b_value = (float(value) for value in srgb_to_lab(rgb).reshape(3))
        return {"L": [lightness] * 5, "a": [a_value] * 5, "b": [b_value] * 5}
    return None


def _reference_stats(service: Any, film_id: str, entity_type: str, entity_id: str, variant_id: str) -> dict[str, Any] | None:
    """Newest approved reference: of the costume first, else one that is not tied to another costume."""
    references = [
        ref for ref in service.list_references(film_id, entity_type=entity_type, entity_id=entity_id)
        if ref.approval_status == "approved"
    ]
    references.sort(key=lambda ref: (ref.version, ref.created_at, ref.ref_id), reverse=True)
    exact = [ref for ref in references if (ref.variant_id or "") == variant_id]
    general = [ref for ref in references if not ref.variant_id]
    for ref in (*exact, *general):
        try:
            stats = json.loads(ref.lab_stats_json)
        except ValueError:
            continue
        if chroma_from_lab_stats(stats) is not None:
            return stats
    return None


def shot_entries(service: Any, film_id: str, shot_index: int) -> tuple[list[ShotTarget], list[str]]:
    """Approved entries of a shot with their colour, and the names of those without one."""
    targets: list[ShotTarget] = []
    colourless: list[str] = []
    for item in service.get_shot_palette_assignments(film_id, shot_index):
        if (item.get("assignment") or {}).get("approval_status", "approved") != "approved":
            continue
        entity = item.get("entity") or {}
        entity_type, entity_id = str(item.get("entity_type") or ""), str(item.get("entity_id") or "")
        variant_id = str(item.get("variant_id") or "")
        name = str(entity.get("name") or entity.get("set_name") or entity_id)
        stats = _reference_stats(service, film_id, entity_type, entity_id, variant_id) or stats_from_palette(entity.get("palette_json"))
        chroma = chroma_from_lab_stats(stats)
        if stats is None or chroma is None:
            colourless.append(name)
            continue
        targets.append(ShotTarget(entity_type, entity_id, variant_id, name, chroma, stats))
    return targets, colourless


def _link_strength(mask: MaskObjectMetadata, target: ShotTarget) -> int:
    if mask.variant_id and target.variant_id:
        return _LINK_VARIANT if mask.variant_id == target.variant_id else 0
    if mask.entity_id:
        return _LINK_ENTITY if mask.entity_id == target.entity_id else 0
    return _LINK_NAME if _normalized(mask.name) and _normalized(mask.name) == _normalized(target.name) else 0


def resolve_shot_targets(service: Any, film_id: str, shot_index: int, mask_objects: Iterable[MaskObjectMetadata]) -> ShotTargets:
    """Link every masked object of a shot to its approved Color Bible colour."""
    entries, colourless = shot_entries(service, film_id, shot_index)
    result = ShotTargets(entries_without_colour=colourless)
    used: set[tuple[str, str]] = set()
    for mask in mask_objects:
        best = max(entries, key=lambda target: _link_strength(mask, target), default=None)
        if best is None or not _link_strength(mask, best):
            result.unlinked_masks.append(mask.name or str(mask.obj_id))
            continue
        result.by_object[int(mask.obj_id)] = best
        used.add((best.entity_id, best.variant_id))
    result.entries_without_mask = [target.name for target in entries if (target.entity_id, target.variant_id) not in used]
    return result
