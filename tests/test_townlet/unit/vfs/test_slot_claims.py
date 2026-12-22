"""A ``capacity_claim`` is proved against its target's slots before any action can run it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import msgpack
import pytest
import torch

from tests.test_townlet.helpers.manual_episode import start_vector_action_episode
from tests.test_townlet.helpers.source_bound_pack import (
    bound_action,
    bound_write,
    member,
    offer_row,
    reloaded,
    resume_from_file,
    source_bound_pack,
)
from tests.test_townlet.regressions.fixtures.episode_lanes import LEVEL_NAME, build_compiled_parent, step_named_actions
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError

TWO_SLOTS = member("slot_owner", "vecNf", [-1.0, -1.0], dims=2)
CLAIM: dict[str, Any] = {"composition": "capacity_claim", "clamp": [0.0, 2.0]}


def _pack(destination: Path, *, target: dict[str, Any] = TWO_SLOTS, enabled: bool = True, expression: str = "1", **claim: Any) -> Path:
    return source_bound_pack(
        destination,
        offer_members=[target],
        worker_members=[member("payload", "vecNf", [1.0, 2.0, 3.0], dims=3)],
        actions=[bound_action("CLAIM", "WORK", [bound_write("slot_owner", expression, **(CLAIM | claim))])],
        enabled=enabled,
    )


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def _claim_location(pack: Path) -> str:
    """The write's own entry: the line of its ``variable_id``."""
    path = pack / "actions.yaml"
    [line] = [number for number, text in enumerate(path.read_text().splitlines(), start=1) if "variable_id: slot_owner" in text]
    return f"{path}:{line}"


REFUSED = {
    "scalar_target": ({"target": member("slot_owner", "scalar", -1.0)}, ["a scalar with no slot axis", "claim_if_free"]),
    "reference_target": (
        {"target": member("slot_owner", "agent_ref", None)},
        ["agent_ref 'slot_owner', a single reference with no slot axis", "claim_if_free"],
    ),
    # A claimed payload is one number. Three elements fit neither one slot nor the two-slot target.
    "payload_wider_than_slots": ({"expression": "payload"}, ["assigns a vecNf expression 'payload' to 'slot_owner'"]),
    "varying_payload_over_slot_elements": (
        {"target": member("slot_owner", "tensor2d", [[-1.0] * 3, [-1.0] * 3], shape=[2, 3]), "expression": "gather(payload, 0)"},
        ["payload shape (3,)", "Only a constant"],
    ),
    "missing_count": ({"clamp": None}, ["without a slot count", "from 0 through 2"]),
    "fractional_count": ({"clamp": [0.0, 1.5]}, ["count 1.5", "slot width 2"]),
    "negative_count": ({"clamp": [-2.0, -1.0]}, ["count -1.0", "slot width 2"]),
    "count_beyond_width": ({"clamp": [0.0, 3.0]}, ["count 3.0", "slot width 2"]),
}


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "enabled_by_no_level"])
@pytest.mark.parametrize(("declared", "needles"), REFUSED.values(), ids=REFUSED)
def test_a_claim_that_cannot_fit_is_refused_at_its_own_entry(
    tmp_path: Path, declared: dict[str, Any], needles: list[str], enabled: bool
) -> None:
    pack = _pack(tmp_path / "pack", enabled=enabled, **declared)
    with pytest.raises(CompilationError) as refusal:
        _compile(pack)
    [issue] = refusal.value.issues
    assert issue.code == ErrorCode.VTC_WRITE_TYPE
    assert issue.location == _claim_location(pack)
    for needle in ("Action 'CLAIM' write 'write_slot_owner'", *needles):
        assert needle in issue.message


@pytest.mark.parametrize("target", [TWO_SLOTS, member("slot_owner", "vecNi", [-1, -1], dims=2)], ids=["vecNf", "vecNi"])
@pytest.mark.parametrize(
    ("count", "after_each_claim"),
    [(0, [[-1, -1]] * 3), (1, [[7, -1]] * 3), (2, [[7, -1], [7, 7], [7, 7]])],
)
def test_claims_fill_only_the_counted_slots_of_the_bound_offer(
    tmp_path: Path, target: dict[str, Any], count: int, after_each_claim: list[list[int]]
) -> None:
    """The count limits the slots, never the stored number: 7 exceeds every count here."""
    compiled = _compile(_pack(tmp_path / "pack", target=target, expression="7", clamp=[0.0, float(count)]))
    for universe in (compiled, reloaded(compiled, tmp_path / "universe.msgpack")):
        env, step = start_vector_action_episode(universe, level=LEVEL_NAME, worlds=("idle", "claimant"))
        expected = env.vfs_registry.get("slot_owner", reader="engine").clone()
        assert bool((expected == -1).all())
        for slots in after_each_claim:
            step(torch.tensor([env.action_ids["WAIT"], env.action_ids["CLAIM"]]))
            expected[1, offer_row(universe, "WORK")] = torch.tensor(slots, dtype=expected.dtype)
            assert torch.equal(env.vfs_registry.get("slot_owner", reader="engine"), expected)


def _set_claim_counts(node: Any, count: float) -> int:
    """Edit every stored copy of the claim, so only the proof itself can refuse the artifact."""
    if isinstance(node, dict):
        if node.get("composition") == "capacity_claim":
            node["clamp"] = [0.0, count]
            return 1
        return sum(_set_claim_counts(value, count) for value in node.values())
    if isinstance(node, (list, tuple)):
        return sum(_set_claim_counts(value, count) for value in node)
    return 0


def test_loading_repeats_the_compilers_refusal_of_an_edited_count(tmp_path: Path) -> None:
    pack = _pack(tmp_path / "pack")
    artifact = _compile(pack).to_dict()
    # The declaration and the level's authored and runtime action records.
    assert _set_claim_counts(artifact, 3.0) == 3
    path = tmp_path / "edited.msgpack"
    path.write_bytes(msgpack.packb(artifact, use_bin_type=True))
    with pytest.raises(ValueError) as loading:
        CompiledUniverse.load_from_cache(path)

    actions = pack / "actions.yaml"
    authored = actions.read_text()
    assert authored.count("- 2.0\n") == 1
    actions.write_text(authored.replace("- 2.0\n", "- 3.0\n"))
    with pytest.raises(CompilationError) as compiling:
        _compile(pack)
    [issue] = compiling.value.issues
    assert "count 3.0" in issue.message and issue.location == _claim_location(pack)
    assert issue.format() in str(loading.value)


def test_permuted_worlds_keep_slot_numbers_while_typed_references_follow_their_agents(tmp_path: Path) -> None:
    claim = bound_action("CLAIM", "WORK", [bound_write("slot_owner", "7", **CLAIM), bound_write("holder", "agent_id")])
    pack = source_bound_pack(
        tmp_path / "pack", offer_members=[TWO_SLOTS, member("holder", "agent_ref", None)], worker_members=[], actions=[claim]
    )
    compiled = _compile(pack)
    work = offer_row(compiled, "WORK")
    roster = WorldRosterDeclaration(("alpha", "beta"))
    source = build_compiled_parent(compiled, roster.world_ids, world_roster=roster, level_name=LEVEL_NAME)
    source.enter()
    step_named_actions(source, ("WAIT", "CLAIM"))
    source.complete()
    saved = tmp_path / "boundary.pt"
    torch.save(source.completed_transport(), saved)

    for lanes in (("alpha", "beta"), ("beta", "alpha")):
        registry = resume_from_file(compiled, saved, lanes=lanes, roster=roster).env.vfs_registry
        alpha, beta = lanes.index("alpha"), lanes.index("beta")
        slots = registry.get("slot_owner", reader="engine")
        holders = registry.get("holder", reader="engine")
        # The author's number stays as written wherever beta lands. The reference names beta's current row.
        assert slots[beta, work].tolist() == [7.0, -1.0]
        assert holders[beta, work].item() == beta
        assert slots[alpha, work].tolist() == [-1.0, -1.0]
        assert bool((holders[alpha] == -1).all())
