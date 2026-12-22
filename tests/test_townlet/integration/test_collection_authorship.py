"""Edit a shipped policy into a two-world printer solely through authored YAML."""

from pathlib import Path
from shutil import copytree, ignore_patterns

import torch
import yaml

from tests.test_townlet.helpers.execution_limits import declare_no_effects
from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler


def _printer_pack(pack: Path) -> None:
    copytree("configs/reference/lunchbox", pack, ignore=ignore_patterns(".compiled"))
    path = pack / "groups.yaml"
    data = yaml.safe_load(path.read_text())
    groups = data["groups"]["groups"]
    actor, printer = groups
    actor["members"] = [m for m in actor["members"] if m["id"] != "bag"]
    printer["name"] = "printer"
    printer["members"] = [{"id": "inbox", "type": "collection", "holds": ["stamp"], "capacity": 2}]
    groups.append({"name": "stamp", "kind": "item", "capacity": 2, "identity": "interchangeable", "members": []})
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    (pack / "meal.yaml").write_text("""items:
  version: '1.0'
  arena_capacity: 2
  max_items_in_world: 2
  projection: null
  actions:
  - name: PRINT
    source: {type: ground, at: here}
    where: count(item.inbox) < capacity(item.inbox)
    run: print
    description: Print a stamp if the printer's inbox has space
  - name: RELOCATE
    source: {type: ground, at: anywhere}
    where: 'true'
    run: move
    description: Move the printer to this cell
  item_types:
  - id: printer
    name: Printer
    icon: P
    duration: null
    cooldown: null
    programs:
      print:
      - spawn_item: stamp
        position: self
        quantity: 1
        do:
        - {insert: item, into: self.inbox, slot: null}
        - {attach: item, to: self}
        - {modify: energy, value: 'energy + 1.0'}
      move:
      - {place: item, position: target}
  - {id: stamp, name: Stamp, icon: S, duration: null, cooldown: null, programs: {}}
""")
    declare_no_effects(pack)
    path = pack / "levels/L0/level.yaml"
    level = yaml.safe_load(path.read_text())
    level["level"]["enabled_actions"]["custom"] = ["LEFT", "RIGHT", "WAIT", "PRINT", "RELOCATE"]
    level["items_appearance"]["items"][0]["item_type"] = "printer"
    path.write_text(yaml.safe_dump(level, sort_keys=False))


def test_spawn_binds_the_new_object_and_skips_the_body_if_the_arena_is_full(tmp_path: Path) -> None:
    pack = tmp_path / "printer"
    _printer_pack(pack)
    compiled = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    universe = CompiledUniverse.from_dict(compiled.to_dict())
    env, step = start_vector_action_episode(universe, level="L0", worlds=("east", "west"))
    assert {"GET", "USE_SLOT_0", "DROP_SLOT_0"}.isdisjoint(env.action_ids)
    manager = env.item_manager
    (east,) = manager.items_in_world(0)
    (west,) = manager.items_in_world(1)
    assert {spec.path for spec in manager.collections.specs} == {"item.inbox"}

    def act(left: str, right: str) -> torch.Tensor:
        actions = torch.tensor([env.action_ids[left], env.action_ids[right]])
        assert env.get_action_masks()[torch.arange(2), actions].all()
        return step(actions).observations

    act("PRINT", "WAIT")
    (stamp,) = manager.collections.items(0, "item.inbox", owner=east)
    assert stamp.item_type == "stamp"
    assert not manager.is_placed(stamp)
    assert manager.projected_slot(stamp) is None
    assert manager.collections.items(1, "item.inbox", owner=west) == ()
    assert env.vfs_registry.get("energy", reader="engine").tolist() == [1.0, 0.0]

    # Both printers accept input. Only west has arena capacity to create an object.
    act("PRINT", "PRINT")
    assert manager.collections.items(0, "item.inbox", owner=east) == (stamp,)
    (other,) = manager.collections.items(1, "item.inbox", owner=west)
    assert other is not stamp
    assert env.vfs_registry.get("energy", reader="engine").tolist() == [1.0, 1.0]

    act("RIGHT", "WAIT")
    assert manager.spatial_origin(stamp) == (0, 0)
    assert not env.get_action_masks()[0, env.action_ids["PRINT"]]
    observations = act("RELOCATE", "WAIT")
    assert manager.spatial_origin(stamp) == (1, 0)
    assert manager.spatial_origin(other) == (0, 0)
    layout = env.token_spec.compact_layout().get_type("item")
    row = observations[0, layout.start : layout.end].view(layout.capacity, layout.compact_row_width)[stamp.vfs_index]
    assert row[layout.dynamic_features.index("position_0")] == 1
    assert row[layout.dynamic_features.index("owner_slot_applicable")] == 0
