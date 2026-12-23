"""A ``capacity_claim`` is proved against its target's slots before any action can run it."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from shutil import copytree, ignore_patterns
from typing import Any

import msgpack
import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import append_members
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
from townlet.universe.errors import CompilationError, CompilationMessage, compilation_advisories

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


SINGLE: dict[str, Any] = {"composition": "claim_if_free", "clamp": None}
ONE_SLOT = member("slot_owner", "scalar", -1.0)


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "enabled_by_no_level"])
def test_a_clamp_on_a_single_claim_is_refused_at_its_own_entry(tmp_path: Path, enabled: bool) -> None:
    pack = _pack(tmp_path / "pack", target=ONE_SLOT, enabled=enabled, expression="7", **SINGLE | {"clamp": [0.0, 5.0]})
    with pytest.raises(CompilationError) as refusal:
        _compile(pack)
    [issue] = refusal.value.issues
    assert (issue.code, issue.location) == (ErrorCode.VTC_WRITE_TYPE, _claim_location(pack))
    for needle in ("Action 'CLAIM' write 'write_slot_owner'", "claim_if_free", "[0.0, 5.0]", "clamp: null"):
        assert needle in issue.message


def test_a_single_claim_without_a_clamp_stores_the_value_as_written(tmp_path: Path) -> None:
    compiled = _compile(_pack(tmp_path / "pack", target=ONE_SLOT, expression="7", **SINGLE))
    env, step = start_vector_action_episode(compiled, level=LEVEL_NAME, worlds=("claimant",))
    step(torch.tensor([env.action_ids["CLAIM"]]))
    assert env.vfs_registry.get("slot_owner", reader="engine")[0, offer_row(compiled, "WORK")].item() == 7.0


def _never_empty(universe: CompiledUniverse) -> list[CompilationMessage]:
    return [issue for issue in compilation_advisories(universe, None) if issue.code == ErrorCode.CLAIM_NEVER_EMPTY]


def _slots(kind: str, initial: Any, **shape: Any) -> dict[str, Any]:
    return member("slot_owner", kind, initial, **shape)


def _made(mode: str, params: dict[str, float] | None) -> dict[str, Any]:
    """Two slots that a tensor initializer fills."""
    target = _slots("tensor1d", None, shape=[2]) | {"initial_value_mode": mode, "initial_value_params": params}
    del target["initial_value"]
    return target


def _bounded(initial: Any, low: float, high: float) -> dict[str, Any]:
    return _slots("scalar", initial) | {"bounds": [low, high]}


def _claims(
    destination: Path,
    target: dict[str, Any],
    claim: dict[str, Any],
    *,
    others: tuple[dict[str, Any], ...] = (),
    source: str = "WORK",
    rules: tuple[dict[str, Any], ...] = (),
    enabled: bool = True,
) -> Path:
    """CLAIM takes a slot at WORK. Each of ``others`` is a write to the same member by an action bound to ``source``."""
    actions = [bound_action("CLAIM", "WORK", [bound_write("slot_owner", **({"expression": "1"} | claim))])]
    actions += [bound_action(f"OTHER_{index}", source, [write]) for index, write in enumerate(others)]
    pack = source_bound_pack(destination, offer_members=[target], worker_members=[], actions=actions, enabled=enabled)
    if rules:
        path = pack / "levels" / LEVEL_NAME / "rules.yaml"
        document = yaml.safe_load(path.read_text())
        unset = {"phase": None, "priority": None, "telemetry_label": None, "variable_id": "slot_owner", "condition": None, "clamp": None}
        writes = [unset | write for write in rules]
        document["rules"]["rules"].append({"id": "sweep", "priority": None, "phase": "tick", "condition": None, "writes": writes})
        path.write_text(yaml.safe_dump(document, sort_keys=False))
    return pack


def _release(expression: str, **changes: Any) -> dict[str, Any]:
    return bound_write("slot_owner", expression, phase="after_access", **changes)


NEVER_EMPTY: dict[str, dict[str, Any]] = {
    "slots_at_zero": {"target": _slots("vecNf", [0.0, 0.0], dims=2)},
    "integer_slots_at_zero": {"target": _slots("vecNi", [0, 0], dims=2)},
    "a_single_place_at_zero": {"target": _slots("scalar", 0.0), "claim": SINGLE},
    "an_integer_place_at_zero": {"target": _slots("int", 0), "claim": SINGLE},
    "bounds_that_stop_at_zero": {"target": _bounded(0.0, 0.0, 3.0), "claim": SINGLE},
    "bounds_hold_a_release_in_another_phase": {
        "target": _bounded(0.0, 0.0, 3.0), "claim": SINGLE, "others": (_release("-1", composition="additive_delta"),)},
    "an_empty_slot_beyond_the_count": {"target": _slots("vecNf", [0.0, -1.0], dims=2), "claim": CLAIM | {"clamp": [0.0, 1.0]}},
    "a_payload_with_one_element_at_zero": {"target": _slots("tensor2d", [[-1.0, 0.0], [0.0, -1.0]], shape=[2, 2])},
    "slots_made_of_zeros": {"target": _made("zeros", None)},
    "released_by_writing_zero": {"others": (_release("0"),)},
    "a_release_held_at_zero_by_its_clamp": {"others": (_release("-1", composition="additive_delta", clamp=[0.0, 9.0]),)},
    "a_maximum_never_lowers": {"others": (_release("-1", composition="max"),)},
    "a_rule_that_writes_zero": {"rules": ({"expression": "0", "composition": "overwrite"},)},
    "a_release_at_another_offer": {"others": (_release("-1"),), "source": "EAT"},
    "another_claim_of_the_same_slots": {"others": (bound_write("slot_owner", "-1", **CLAIM),)},
}  # fmt: skip


@pytest.mark.parametrize("enabled", [True, False], ids=["enabled", "enabled_by_no_level"])
@pytest.mark.parametrize("case", NEVER_EMPTY.values(), ids=NEVER_EMPTY)
def test_a_claim_on_slots_that_can_never_be_empty_is_warned_about(tmp_path: Path, case: dict[str, Any], enabled: bool) -> None:
    pack = _claims(tmp_path / "pack", **({"target": _slots("vecNf", [0.0, 0.0], dims=2), "claim": CLAIM} | case), enabled=enabled)
    compiled = _compile(pack)
    for universe in (compiled, reloaded(compiled, tmp_path / "universe.msgpack")):
        warned = _never_empty(universe)
        first = warned[0]
        assert first.severity == "warning" and first.help_ref == "docs/compiler-diagnostics.md#occupancy-claims"
        assert first.location == _first_claim(pack)
        assert "Action 'CLAIM'" in first.message and "initial_value of -1" in first.message
        assert len(warned) == (2 if case is NEVER_EMPTY["another_claim_of_the_same_slots"] else 1)


def _first_claim(pack: Path) -> str:
    path = pack / "actions.yaml"
    lines = [number for number, text in enumerate(path.read_text().splitlines(), start=1) if "variable_id: slot_owner" in text]
    return f"{path}:{lines[0]}"


@pytest.mark.parametrize("name", ["slots_at_zero", "bounds_hold_a_release_in_another_phase", "released_by_writing_zero"])
def test_the_slots_that_are_warned_about_really_are_never_claimed(tmp_path: Path, name: str) -> None:
    case = {"target": _slots("vecNf", [0.0, 0.0], dims=2), "claim": CLAIM} | NEVER_EMPTY[name]
    compiled = _compile(_claims(tmp_path / "pack", **case))
    env, step = start_vector_action_episode(compiled, level=LEVEL_NAME, worlds=("claimant",))
    before = env.vfs_registry.get("slot_owner", reader="engine").clone()
    actions = [name for name in ("CLAIM", "OTHER_0", "CLAIM") if name in env.action_ids]
    for action in actions:
        step(torch.tensor([env.action_ids[action]]))
    assert torch.equal(env.vfs_registry.get("slot_owner", reader="engine"), before)


#: Each of these can be claimed at some time, or cannot be proved otherwise.
MAY_BE_EMPTY: dict[str, dict[str, Any]] = {
    "slots_below_zero": {"target": TWO_SLOTS},
    "one_slot_below_zero": {"target": _slots("vecNf", [0.0, -1.0], dims=2)},
    "a_single_place_below_zero": {"target": ONE_SLOT, "claim": SINGLE},
    "drawn_slots": {"target": _made("random_normal", {"mean": 0.0, "std": 1.0})},
    "a_release_below_zero": {"others": (_release("-1"),)},
    "a_release_a_fraction_below_zero": {"others": (_release("-0.5"),)},
    "a_release_by_subtraction": {"others": (_release("-1", composition="additive_delta"),)},
    "a_release_by_a_minimum": {"others": (_release("-1", composition="min"),)},
    "a_clamp_that_ends_below_zero": {"others": (_release("5", clamp=[-2.0, -1.0]),)},
    "a_value_nothing_proves": {
        "target": _slots("scalar", 0.0), "claim": SINGLE, "others": (_release("energy"),)},
    "a_rule_that_empties_every_slot": {"rules": ({"expression": "-1", "composition": "overwrite"},)},
    "bounds_do_not_apply_between_writes_of_one_phase": {
        "target": _bounded(0.0, 0.0, 3.0), "claim": SINGLE | {"priority": 1}, "others": (),
        "rules": ({"expression": "-1", "composition": "overwrite", "phase": "resolve_affordance_access_and_occupancy", "priority": 0},)},
    "a_claim_of_no_slots": {"claim": CLAIM | {"clamp": [0.0, 0.0]}},
    "a_reference": {"target": member("slot_owner", "agent_ref", None), "claim": SINGLE | {"expression": "agent_id"}},
}  # fmt: skip


@pytest.mark.parametrize("case", MAY_BE_EMPTY.values(), ids=MAY_BE_EMPTY)
def test_slots_that_may_be_empty_raise_no_warning(tmp_path: Path, case: dict[str, Any]) -> None:
    case = {"target": _slots("vecNf", [0.0, 0.0], dims=2), "claim": CLAIM} | case
    assert _never_empty(_compile(_claims(tmp_path / "pack", **case))) == []


def test_a_bounded_place_can_still_be_claimed_between_the_writes_of_one_phase(tmp_path: Path) -> None:
    """Why the case above stays silent: the claim composes on a value that its bounds have not reached yet."""
    case = MAY_BE_EMPTY["bounds_do_not_apply_between_writes_of_one_phase"]
    compiled = _compile(_claims(tmp_path / "pack", **case))
    env, step = start_vector_action_episode(compiled, level=LEVEL_NAME, worlds=("claimant",))
    step(torch.tensor([env.action_ids["CLAIM"]]))
    assert env.vfs_registry.get("slot_owner", reader="engine")[0, offer_row(compiled, "WORK")].item() == 1.0


EMPTY_IT = {"modify": "slot_owner", "value": "-1.0"}


def _in_function(functions: dict[str, Any]) -> None:
    body = {"parameters": {"move": "vector"}, "returns": "vector", "writes": ["slot_owner"]}
    functions["functions"][0].update(body, body=[EMPTY_IT, {"return": "move"}])


#: Every place besides rules and action writes that can write state: its file and how to add a write there.
OTHER_WRITERS: dict[str, tuple[str, str, Callable[[Any], None]]] = {
    "affordance": (
        "levels/L0_smoke/affordances.yaml", "affordances", lambda d: d["affordances"][0]["interactions"]["on_start"].append(EMPTY_IT)),
    "custom_action": ("actions.yaml", "actions", lambda d: d["custom_actions"][0]["commands"].append(EMPTY_IT)),
    "effect": ("effects.yaml", "effects", lambda d: d["effect_definitions"][0]["on_tick"].append(EMPTY_IT)),
    "item_program": ("items.yaml", "items", lambda d: d["item_types"][0]["programs"]["use"].append(EMPTY_IT)),
    "sample": (
        "actions.yaml", "actions", lambda d: d["custom_actions"][0]["commands"].append(
            {"sample": "uniform", "params": {"min": -1.0, "max": 0.0}, "store_in": "slot_owner"})),
    "movement_function": ("functions.yaml", "functions", _in_function),
}  # fmt: skip


@pytest.mark.parametrize("site", OTHER_WRITERS)
def test_only_rules_and_action_writes_can_empty_a_slot(tmp_path: Path, site: str) -> None:
    """The empty-slot warning looks at rules and action writes alone. That is sound while every other writer is refused."""
    source = Path(__file__).resolve().parents[4] / "configs/test/items_smoke"
    pack = copytree(source, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    append_members(pack, [{**ONE_SLOT, "scope": "affordance"}])
    _compile(pack)
    file, wrapper, add = OTHER_WRITERS[site]
    document = yaml.safe_load((pack / file).read_text())
    add(document[wrapper])
    (pack / file).write_text(yaml.safe_dump(document, sort_keys=False))
    with pytest.raises(CompilationError) as refusal:
        _compile(pack)
    assert any("'slot_owner'" in issue.message and "affordance" in issue.message for issue in refusal.value.issues), str(refusal.value)
