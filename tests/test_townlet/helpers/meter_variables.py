"""Edit a meter's declaration in a copied pack.

A meter is a bounded agent variable: its initial value, bounds and normalization live on its
declaration in the pack's ``variables``, and its ``bars`` entry carries only dynamics and
lethal flags. A test that used to set ``initial`` or ``bounds.min``/``max`` on a bars entry
edits the declaration here instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from townlet.config.bars_v2_config import ResolvedMeter


def edit_meter_variable(pack: Path, name: str, **fields: Any) -> None:
    """Update the declaration of variable ``name`` in ``pack/variables.yaml`` with ``fields``."""
    path = pack / "variables.yaml"
    document = yaml.safe_load(path.read_text())
    declaration = next(d for d in document["variables"]["declarations"] if d["id"] == name)
    declaration.update(fields)
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def keep_pack_meters(pack: Path, payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` (a ``variables`` document) with the pack's meters ahead of its declarations.

    A test that replaces the pack's ``variables`` with its own roster keeps the meters the
    pack's ``bars`` drive: every bounded variable the pack declares that ``payload`` does not.
    """
    current = yaml.safe_load((pack / "variables.yaml").read_text())["variables"]["declarations"]
    root = payload["variables"]
    declared = {declaration["id"] for declaration in root["declarations"]}
    meters = [d for d in current if d.get("bounds") is not None and d["id"] not in declared]
    return {**payload, "variables": {**root, "declarations": [*meters, *root["declarations"]]}}


def keep_pack_meters_text(pack: Path, text: str) -> str:
    """``keep_pack_meters`` over a ``variables`` document written as YAML text."""
    return yaml.safe_dump(keep_pack_meters(pack, yaml.safe_load(text)), sort_keys=False)


def level_meters(level: Any) -> tuple[ResolvedMeter, ...]:
    """A compiled level's meters as the engine resolves them: its meter declarations' bounds,
    initial values and lethal flags, with the dynamics its ``bars`` declares."""
    bars = {meter.name: meter for meter in level.bars.meters}
    return tuple(
        ResolvedMeter(
            name=declaration.name,
            initial=declaration.initial,
            low=declaration.min,
            high=declaration.max,
            depletion=bars[declaration.name].depletion,
            recovery=bars[declaration.name].recovery,
            lethal_min=declaration.lethal_min,
            lethal_max=declaration.lethal_max,
        )
        for declaration in level.meter_declarations
    )
