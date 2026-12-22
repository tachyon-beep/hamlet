"""Public reward, label, and vision contracts from the Strata CPU sweep."""

import math

import pytest
import torch
import yaml
from pydantic import ValidationError

from tests.test_townlet._fixtures.declaration_docs import yaml_document
from tests.test_townlet.regressions.test_strata_contracts import LEVEL, add_depth, continuous, cubic, grid, grid_nd, pack_at, session
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.config.stratum_config import StratumConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError


@pytest.fixture(autouse=True)
def isolate_cpu_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        yield


def walk_grid_axes(env, step, destinations):
    """Move both worlds to their test cells using each grid's issued axis actions."""
    moves = {tuple(action.delta): action.id for action in env.action_space.actions if action.type == "movement"}
    for axis in range(destinations.shape[1]):
        offsets = destinations[:, axis] - env.positions[:, axis]
        for tick in range(int(offsets.abs().max())):
            choices = []
            for offset in offsets.tolist():
                delta = [0] * destinations.shape[1]
                delta[axis] = 1 if offset > 0 else -1
                choices.append(moves[tuple(delta)] if tick < abs(offset) else env.action_ids["WAIT"])
            assert env.get_action_masks()[range(len(choices)), choices].all()
            assert not step(torch.tensor(choices)).dones.any()
    assert torch.equal(env.positions, destinations)


@pytest.mark.parametrize("rank", [2, 3, 4])
@pytest.mark.parametrize("metric", ["manhattan", "euclidean", "chebyshev"])
@pytest.mark.parametrize("boundary", ["wrap", "clamp"])
def test_approach_reward_uses_grid_metric_across_seams(tmp_path, rank, metric, boundary):
    sizes = [5, 6, 4, 3][:rank]
    spec = grid_nd(sizes, boundary) if rank == 4 else grid(boundary, width=5)
    spec[spec["type"]]["distance_metric"] = metric
    if rank <= 3:
        spec["arena"]["axes"][1]["size"] = 6
    if rank == 3:
        add_depth(spec, 4)
    pack = pack_at(tmp_path, spec, rank)
    with edit(pack / f"levels/{LEVEL}/drive.yaml") as doc:
        doc["drive"]["shaping"] = [
            {
                "weight": "1.0",
                "eligibility": "continuing",
                "id": "approach",
                "kind": "step",
                "when": "true",
                "value": 'clamp(1.0 * (1.0 - distance_to_affordance("energy_station") / 20.0), 0.0, 1.0)',
            }
        ]
    env, step = session(pack)
    station = env.affordance_layout["energy_station"][0]
    assert station.tolist() == [0] * rank
    far_side = [4, 4, 3, 2][:rank]
    near_side = [1, 2, 1, 1][:rank]
    walk_grid_axes(env, step, torch.tensor([far_side, near_side]))
    result = step(torch.full((2,), env.action_ids["WAIT"]))
    assert not result.dones.any()
    norm = {"manhattan": sum, "euclidean": lambda values: math.hypot(*values), "chebyshev": max}[metric]
    components = [near_side if boundary == "wrap" else far_side, near_side]
    distances = [norm(delta) for delta in components]
    assert result.info["reward_components"]["shaping"].tolist() == pytest.approx([1 - distance / 20 for distance in distances])
    assert env.substrate.compute_distance(env.positions, station).tolist() == pytest.approx(distances)


@pytest.mark.parametrize("family", ["grid", "continuous"])
@pytest.mark.parametrize(
    ("preset", "up", "down"),
    [
        ("gaming", "FORWARD", "BACKWARD"),
        ("cardinal", "ASCEND", "DESCEND"),
        ("6dof", "SURGE_FORWARD", "SURGE_BACKWARD"),
        ("math", "Z_NEG", "Z_POS"),
    ],
)
def test_vertical_labels_identify_the_issued_direction(tmp_path, family, preset, up, down):
    spec = cubic() if family == "grid" else continuous(3)
    if family == "grid":
        for axis in spec["arena"]["axes"]:
            axis["boundary"] = "wrap"
    else:
        spec["arena"]["boundary"] = "wrap"
    env, step = session(pack_at(tmp_path, spec, 3, preset=preset))
    labels = env.get_action_label_names()
    span = 3 if family == "grid" else 10
    stride = 1 if family == "grid" else 0.5
    for name, expected, sign in [("UP_Z", up, -1), ("DOWN_Z", down, 1)]:
        action = env.action_ids[name]
        assert labels[action] == expected
        before = env.positions.clone()
        assert env.get_action_masks()[0, action]
        assert not step(torch.tensor([action, env.action_ids["WAIT"]])).dones.any()
        assert env.positions[0, 2].item() == pytest.approx((before[0, 2].item() + sign * stride) % span, abs=1e-6)
        assert torch.equal(env.positions[0, :2], before[0, :2])
        assert torch.equal(env.positions[1], before[1])


@pytest.mark.parametrize(("rank", "name"), [(3, "FORWARD"), (3, "BACKWARD"), (4, "UP")])
def test_custom_passive_actions_keep_their_authored_names(tmp_path, rank, name):
    spec = cubic() if rank == 3 else grid_nd([3] * rank)
    pack = pack_at(tmp_path, spec, rank, preset="math")
    with edit(pack / "actions.yaml") as doc:
        doc["actions"]["custom_actions"].append(
            {"name": name, "description": "Read a page", "when": "true", "source_affordance": None, "writes": [], "commands": []}
        )
    with edit(pack / f"levels/{LEVEL}/level.yaml") as doc:
        doc["level"]["enabled_actions"]["custom"].append(name)
    env, step = session(pack)
    action = env.action_space.get_action_by_name(name)
    assert action.source == "custom" and action.type == "passive"
    assert env.get_action_label_names()[action.id] == name
    before = env.positions.clone()
    assert env.get_action_masks()[0, action.id]
    assert not step(torch.tensor([action.id, env.action_ids["WAIT"]])).dones.any()
    assert torch.equal(env.positions, before)


def test_explicit_vertical_label_takes_precedence(tmp_path):
    pack = pack_at(tmp_path, cubic(), 3, preset="cardinal")
    env, _ = session(pack)
    up = env.action_ids["UP_Z"]
    (pack / "action_labels.yaml").write_text(yaml.safe_dump({"action_labels": {"custom": {up: "CLIMB"}}}))
    relabeled, _ = session(pack)
    assert relabeled.get_action_label_names()[up] == "CLIMB"
    assert relabeled.get_action_label_names()[relabeled.action_ids["DOWN_Z"]] == "DESCEND"


def test_unknown_label_ids_report_each_offending_declaration(tmp_path):
    pack = pack_at(tmp_path, grid())
    labels = pack / "action_labels.yaml"
    labels.write_text("action_labels:\n  custom:\n    -1: NEGATIVE\n    9999: TOO_LARGE\n")
    with pytest.raises(CompilationError) as failure:
        UniverseCompiler().compile(pack, use_cache=False)
    issues = {issue.location: issue for issue in failure.value.issues}
    assert set(issues) == {f"{labels}:3", f"{labels}:4"}
    for line, key in [(3, -1), (4, 9999)]:
        issue = issues[f"{labels}:{line}"]
        assert issue.code == "ACTION-LABEL-UNKNOWN-ID"
        assert str(key) in issue.message


def test_removed_vision_support_field_is_refused_at_its_declaration(tmp_path):
    pack = pack_at(tmp_path, grid())
    stratum = pack / "stratum.yaml"
    with edit(stratum) as doc:
        doc["stratum"]["vision_support"] = "none"
    with pytest.raises(ValidationError) as failure:
        StratumConfig.model_validate(yaml_document(stratum))
    assert [error["loc"] for error in failure.value.errors()] == [("stratum", "vision_support")]
    with pytest.raises(CompilationError) as compile_failure:
        UniverseCompiler().compile(pack, use_cache=False)
    assert any(str(stratum) in (issue.location or "") and "vision_support" in issue.message for issue in compile_failure.value.issues)
