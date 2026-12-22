"""Two simultaneously eligible offers, or two randomly placed targets."""

import shutil
from pathlib import Path

import yaml

from tests.test_townlet.helpers.movement import drop_movement

OFFER_LEVEL = "L1_two_rooms"


def offer_pack(tmp_path: Path, *, spatial: bool) -> Path:
    """Reuse a shipped pack. Job pays 10, Bed pays nothing and both are always available."""
    pack = shutil.copytree("configs/test/two_rooms", tmp_path / "offers", ignore=shutil.ignore_patterns(".compiled"))
    level = pack / "levels" / OFFER_LEVEL
    path = level / "affordances.yaml"
    data = yaml.safe_load(path.read_text())
    bed, job = data["affordances"]["affordances"]
    job["interactions"]["on_start"] = [{"modify": "money", "value": "money + 10.0"}]
    data["affordances"]["affordances"] = [job, bed]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    arena = level / "arena.yaml"
    if spatial:
        arena.write_text("""arena:
  axes: [{size: 5, boundary: clamp}, {size: 5, boundary: clamp}]
  blocked: []
  structure_disclosure: whole_region
  max_structure_regions: 0
  zones: {}
  placement:
    resample: every_episode
    affordances:
      Job: {type: random, zone: null}
      Bed: {type: random, zone: null}
  spawn: {type: random, zone: null, avoid_affordances: true}
""")
    else:
        arena.unlink()
        (pack / "stratum.yaml").write_text("stratum: {substrate: {type: aspatial, aspatial: {}}, temporal_support: disabled}\n")
        drop_movement(pack)
    return pack
