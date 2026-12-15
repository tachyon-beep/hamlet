"""Native auxiliary state is staged data, never self-issued restore authority."""

import shutil
from copy import deepcopy
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.regressions.bac.test_curriculum_events import assert_same, outcome
from tests.test_townlet.regressions.bac.test_curriculum_events import curriculum as completion_owner
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import IDS, make_parent
from tests.test_townlet.regressions.bac.test_parent_intrinsic_handoff import compiled as compiled
from townlet.curriculum.static import StaticCurriculum
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.registry import VariableRegistry


def curriculum():
    owner = StaticCurriculum()
    owner.initialize_population(1)
    return owner


def test_curriculum_refuses_foreign_parent_without_mutation():
    owner = curriculum()
    before = owner.checkpoint_state()
    with pytest.raises(ValueError):
        owner.prepare_native_state(before, parent_plan=object())
    assert owner.checkpoint_state() == before


def test_curriculum_refuses_fabricated_install_without_mutation():
    owner = curriculum()
    before = owner.checkpoint_state()
    with pytest.raises(ValueError):
        owner.install_native_state(prepared=object(), parent_plan=object(), attempt=object(), restored=object())
    assert owner.checkpoint_state() == before


def test_registry_refuses_foreign_parent_without_mutation():
    owner = VariableRegistry(variables=[], num_agents=1, device=torch.device("cpu"))
    with pytest.raises(ValueError):
        owner.prepare_native_persistent_state({}, env=object(), parent_plan=object(), producer_rows=(0,))
    assert owner.persistent_state() == {}


def test_registry_refuses_fabricated_install_without_mutation():
    owner = VariableRegistry(variables=[], num_agents=1, device=torch.device("cpu"))
    with pytest.raises(ValueError):
        owner.install_native_persistent_state(prepared=object(), env=object(), parent_plan=object(), attempt=object(), restored=object())
    assert owner.persistent_state() == {}


def native_pair(compiled, level_name="L0_test"):
    source, target = make_parent(compiled, level_name=level_name), make_parent(compiled, level_name=level_name)
    saved = source.population.get_checkpoint_state()
    target.bind()
    plan = target.population.prepare_native_checkpoint_data(saved, mode="initial")
    return source, target, plan


def test_real_curriculum_plan_stages_without_publication(compiled):
    source, target, plan = native_pair(compiled)
    owner = target.population.curriculum
    before = owner.checkpoint_state()
    prepared = owner.prepare_native_state(source.population.curriculum.checkpoint_state(), parent_plan=plan)
    assert prepared is not None
    assert owner.checkpoint_state() == before
    with pytest.raises(ValueError):
        owner.install_native_state(prepared=prepared, parent_plan=plan, attempt=object(), restored=object())
    assert owner.checkpoint_state() == before


def test_real_curriculum_plan_refuses_invalid_state_before_publication(compiled):
    source, target, plan = native_pair(compiled)
    owner = target.population.curriculum
    before = owner.checkpoint_state()
    malformed = source.population.curriculum.checkpoint_state()
    malformed["completion"]["generation"] = -1
    with pytest.raises(ValueError):
        owner.prepare_native_state(malformed, parent_plan=plan)
    assert owner.checkpoint_state() == before


def test_real_curriculum_plan_refuses_invalid_lane_clock(compiled):
    source, target = make_parent(compiled), make_parent(compiled)
    owner = completion_owner(lanes=len(IDS))
    target.population.curriculum = owner
    saved = source.population.get_checkpoint_state()
    target.bind()
    plan = target.population.prepare_native_checkpoint_data(saved, mode="initial")
    before = owner.checkpoint_state()
    producer = completion_owner(lanes=len(IDS))
    producer.commit_episode_outcomes((outcome(), outcome(batch=2, steps=1)))
    genuine = producer.checkpoint_state()
    prepared = owner.prepare_native_state(genuine, parent_plan=plan)
    damaged = deepcopy(genuine)
    damaged["completion"]["lanes"][0]["measure_total"] = float("nan")
    with pytest.raises(ValueError):
        owner.prepare_native_state(damaged, parent_plan=plan)
    assert_same(owner.checkpoint_state(), before)
    assert_same(owner._native_state_record(prepared, plan)["state"], genuine)


def test_real_curriculum_plan_refuses_out_of_range_stage(compiled):
    source, target = make_parent(compiled), make_parent(compiled)
    owner = completion_owner(lanes=len(IDS))
    target.population.curriculum = owner
    saved = source.population.get_checkpoint_state()
    target.bind()
    plan = target.population.prepare_native_checkpoint_data(saved, mode="initial")
    before = owner.checkpoint_state()
    producer = completion_owner(lanes=len(IDS))
    producer.commit_episode_outcomes((outcome(), outcome(batch=2, steps=1)))
    genuine = producer.checkpoint_state()
    damaged = deepcopy(genuine)
    damaged["completion"]["lanes"][0]["stage"] = 5
    prepared = owner.prepare_native_state(genuine, parent_plan=plan)
    with pytest.raises(ValueError):
        owner.prepare_native_state(damaged, parent_plan=plan)
    assert_same(owner.checkpoint_state(), before)
    assert_same(owner._native_state_record(prepared, plan)["state"], genuine)


@pytest.mark.parametrize("damage", ("stage_range", "final_payload", "emptied_group", "journal_v3"))
def test_native_curriculum_rejects_damaged_state_and_preserves_preparation(compiled, damage):
    source, target = make_parent(compiled), make_parent(compiled)
    owner = completion_owner(lanes=len(IDS))
    target.population.curriculum = owner
    saved = source.population.get_checkpoint_state()
    target.bind()
    plan = target.population.prepare_native_checkpoint_data(saved, mode="initial")

    producer = completion_owner(lanes=len(IDS))
    for batch, steps in ((1, 10), (2, 1)):
        producer.commit_episode_outcomes((outcome(batch=batch, steps=steps),))
    genuine = producer.checkpoint_state()
    before = owner.checkpoint_state()
    held = owner.prepare_native_state(genuine, parent_plan=plan)
    damaged = deepcopy(genuine)
    history = damaged["completion"]["last_commit"]
    assert [row["identity"] for row in history] == [(2, 0)]
    if damage == "stage_range":
        assert damaged["completion"]["lanes"][0]["stage"] == 0
        damaged["completion"]["lanes"][0]["stage"] = 5
    elif damage == "final_payload":
        history[-1]["payload"] = producer.prepare_episode_outcomes((outcome(batch=3, steps=1),)).outcomes[0].payload
    elif damage == "emptied_group":
        history.clear()
    else:
        damaged["version"] = 3
        damaged["completion"]["events"] = [dict(row, generation=2) for row in damaged["completion"].pop("last_commit")]
    with pytest.raises(ValueError):
        owner.prepare_native_state(damaged, parent_plan=plan)
    assert_same(owner.checkpoint_state(), before)
    assert_same(owner._native_state_record(held, plan)["state"], genuine)


def test_real_registry_plan_stages_without_publication(compiled):
    source, target, plan = native_pair(compiled)
    env = target.population.env
    owner = env.vfs_registry
    before = owner.persistent_state()
    prepared = owner.prepare_native_persistent_state(
        source.population.env.vfs_registry.persistent_state(), env=env, parent_plan=plan, producer_rows=tuple(range(env.num_agents))
    )
    assert prepared is not None
    after = owner.persistent_state()
    assert set(after) == set(before)
    assert all(torch.equal(after[key], before[key]) for key in before)

    with pytest.raises(ValueError):
        owner.install_native_persistent_state(prepared=prepared, env=env, parent_plan=plan, attempt=object(), restored=object())
    after = owner.persistent_state()
    assert all(torch.equal(after[key], before[key]) for key in before)


@pytest.fixture(scope="module")
def persistent_compiled(tmp_path_factory):
    source = Path(__file__).resolve().parents[4] / "configs/test/bac_remediation/feedforward"
    pack = tmp_path_factory.mktemp("native_aux_config") / "pack"
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "variables.yaml"
    declarations = yaml.safe_load(path.read_text())
    declarations["variables"]["declarations"].append(
        {
            "id": "native_persistent",
            "scope": "global",
            "type": "scalar",
            "lifetime": "persistent",
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
            "expression": None,
            "semantic_type": "custom",
            "exposed_to": [],
            "bounds": None,
            "initial_value": 1.0,
        }
    )
    declarations["variables"]["declarations"].append(
        {
            "id": "native_persistent_flag",
            "scope": "global",
            "type": "bool",
            "lifetime": "persistent",
            "readable_by": ["engine", "agent"],
            "writable_by": ["engine"],
            "expression": None,
            "semantic_type": "custom",
            "exposed_to": [],
            "bounds": None,
            "initial_value": False,
        }
    )
    path.write_text(yaml.safe_dump(declarations, sort_keys=False))
    return UniverseCompiler().compile(pack)


def test_native_persistent_stage_refuses_sparse_before_publication(persistent_compiled):
    _, target, plan = native_pair(persistent_compiled, "L0_0_minimal")
    env = target.population.env
    owner = env.vfs_registry
    before = owner.persistent_state()
    assert "native_persistent" in before
    payload = dict(before)
    payload["native_persistent"] = before["native_persistent"].to_sparse()
    with pytest.raises(ValueError, match="ordinary|layout|strided"):
        owner.prepare_native_persistent_state(payload, env=env, parent_plan=plan, producer_rows=tuple(range(env.num_agents)))
    assert torch.equal(owner.persistent_state()["native_persistent"], before["native_persistent"])


def test_native_persistent_stage_accepts_nonempty_ordinary_data_without_publication(persistent_compiled):
    _, target, plan = native_pair(persistent_compiled, "L0_0_minimal")
    env = target.population.env
    owner = env.vfs_registry
    before = owner.persistent_state()
    assert set(before) == {"native_persistent", "native_persistent_flag"}
    payload = {
        "native_persistent": torch.full_like(before["native_persistent"], 7.0),
        "native_persistent_flag": torch.ones_like(before["native_persistent_flag"]),
    }
    prepared = owner.prepare_native_persistent_state(payload, env=env, parent_plan=plan, producer_rows=tuple(range(env.num_agents)))
    assert prepared is not None
    after = owner.persistent_state()
    assert all(torch.equal(after[key], before[key]) for key in before)
    with pytest.raises(ValueError):
        owner.install_native_persistent_state(prepared=prepared, env=env, parent_plan=plan, attempt=object(), restored=object())
    after = owner.persistent_state()
    assert all(torch.equal(after[key], before[key]) for key in before)


def test_native_persistent_stage_rejects_key_overrides_without_callbacks(persistent_compiled):
    _, target, plan = native_pair(persistent_compiled, "L0_0_minimal")
    env = target.population.env
    owner = env.vfs_registry
    calls = []

    class Key(str):
        armed = False

        def __hash__(self):
            if self.armed:
                calls.append("hash")
                raise AssertionError("untrusted key hash executed")
            return str.__hash__(self)

        def __eq__(self, other):
            if self.armed:
                calls.append("eq")
                raise AssertionError("untrusted key equality executed")
            return str.__eq__(self, other)

    before = owner.persistent_state()
    payload = {Key(name): value for name, value in before.items()}
    calls.clear()
    Key.armed = True
    try:
        with pytest.raises(ValueError, match="ordinary|keys"):
            owner.prepare_native_persistent_state(payload, env=env, parent_plan=plan, producer_rows=tuple(range(env.num_agents)))
    finally:
        Key.armed = False
    assert calls == []
    assert torch.equal(owner.persistent_state()["native_persistent"], before["native_persistent"])
