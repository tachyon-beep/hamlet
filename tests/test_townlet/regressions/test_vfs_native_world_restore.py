"""Native checkpoints keep persistent VFS values and references with their world."""

from pathlib import Path

import yaml

from tests.test_townlet.regressions.fixtures.episode_lanes import (
    LEVEL_NAME,
    build_compiled_parent,
    copy_authored_config,
    step_named_actions,
)
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.runner import _restore_training_boundary
from townlet.training.native_rng import NativeRNGState
from townlet.universe.compiler import UniverseCompiler


def test_native_checkpoint_rebinds_persistent_world_values_and_references(tmp_path: Path) -> None:
    roster = WorldRosterDeclaration(("alpha", "beta"))
    pack = copy_authored_config(tmp_path / "pack", lifespan=5, num_agents=2)
    path = pack / "variables.yaml"
    variables = yaml.safe_load(path.read_text())
    for name, kind, initial in (("balance", "scalar", 0.0), ("claimant", "agent_ref", None)):
        variables["variables"]["declarations"].append(
            dict(
                id=name,
                type=kind,
                scope="agent",
                lifetime="persistent",
                expression=None,
                semantic_type="custom",
                readable_by=["engine"],
                writable_by=["engine"],
                exposed_to=[],
                bounds=None,
                initial_value=initial,
            )
        )
    path.write_text(yaml.safe_dump(variables, sort_keys=False))
    path = pack / "actions.yaml"
    actions = yaml.safe_load(path.read_text())
    ending = next(action for action in actions["actions"]["custom_actions"] if action["name"] == "END_LANE")
    for name, expression in (("balance", "17.0"), ("claimant", "agent_id")):
        ending["writes"].append(
            dict(
                variable_id=name,
                expression=expression,
                condition=None,
                composition="overwrite",
                phase="after_completions",
                priority=0,
                clamp=None,
                telemetry_label=name,
            )
        )
    path.write_text(yaml.safe_dump(actions, sort_keys=False))
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    source = build_compiled_parent(compiled, roster.world_ids, world_roster=roster, level_name=LEVEL_NAME)
    source.enter()
    step_named_actions(source, ("END_LANE", "WAIT"))
    source.complete()
    original = source.completed_transport()

    def restore(snapshot, lanes):
        target = build_compiled_parent(compiled, lanes, world_roster=roster, level_name=LEVEL_NAME)
        target.bind()
        target.release = _restore_training_boundary(
            snapshot,
            population=target.population,
            boundary=target.boundary,
            boundary_owner=target,
            world_roster=roster,
            native_rng=NativeRNGState(cuda_devices=()),
        )
        persistent = target.env.vfs_registry.persistent_state()
        assert dict(zip(lanes, persistent["balance"].tolist(), strict=True)) == {"alpha": 17.0, "beta": 0.0}
        assert persistent["claimant"].tolist() == [lane if world == "alpha" else -1 for lane, world in enumerate(lanes)]
        return target

    restore(original, roster.world_ids)
    reversed_lanes = roster.world_ids[::-1]
    reversed_parent = restore(original, reversed_lanes)
    captured_again = reversed_parent.completed_transport()
    world = captured_again["native_boundary"]["world_state"]
    assert tuple(world["saved_lane_binding"]["world_ids"]) == roster.world_ids
    assert tuple(world["destination_lane_binding"]["world_ids"]) == reversed_lanes
    restore(captured_again, roster.world_ids)
    assert original["vfs_persistent_state"]["balance"].tolist() == [17.0, 0.0]
