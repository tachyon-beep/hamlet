"""T30 exercises the current trusted checkpoint producer and compiled transfer identities."""

import copy
import re
from dataclasses import replace
from pathlib import Path
from shutil import copyfile, copytree, ignore_patterns

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import set_transfer_curiosity
from tests.test_townlet.helpers.config_builder import mutate_level_documents
from tests.test_townlet.helpers.group_declarations import add_item, agent_members, group, simple_behavior
from tests.test_townlet.regressions.fixtures.replay_config import with_priority, with_sequences
from townlet.agent.networks import TokenSetEncoder
from townlet.config.reward_transform_config import ClipRewardConfig
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.training.reward_identity import learner_reward_parameters
from townlet.training.transfer import (
    TransferArtifact,
    TransferCompatibilityError,
    TransferIdentity,
    prepare_transfer,
    transfer_artifact,
)
from townlet.universe.compiler import UniverseCompiler

PACK = Path("configs/test/token_transfer_a")
LEVEL = "L0_transfer"
CLIPPED = ClipRewardConfig(type="clip", min=-0.01, max=0.01)


def _run(pack, output, *, ticks=1, episodes=1, level=LEVEL):
    runner = DemoRunner(
        pack,
        output / "run.db",
        output / "checkpoints",
        level_name=level,
        max_environment_steps=ticks,
        max_episodes=episodes,
    )
    runner.run()
    return runner


@pytest.fixture(scope="module")
def donor(tmp_path_factory):
    work = tmp_path_factory.mktemp("transfer-donor")
    runner = _run(copytree(PACK, work / "pack", ignore=ignore_patterns(".compiled")), work)
    (path,) = (work / "checkpoints").rglob("*.pt")
    run_id = read_training_run(runner.db_path).run_id
    return runner, path, run_id


def _artifact(donor):
    runner, path, run_id = donor
    return TransferArtifact(
        path, source_db=runner.db_path, source_run_id=run_id, source_universe=runner.compiled, source_level=runner.level_name
    )


def _change_yaml(path, edit):
    data = yaml.safe_load(path.read_text())
    edit(data)
    path.write_text(yaml.safe_dump(data))


def test_item_programs_timing_progress_and_effect_disclosure_are_visible_with_matched_heads(tmp_path):
    level = "L0_smoke"
    donor = copytree("configs/test/items_smoke", tmp_path / "donor", ignore=ignore_patterns(".compiled"))
    copyfile("configs/test/item_profile_rows/brain.yaml", donor / "brain.yaml")
    measure = {
        "source": {"variable": "energy", "stat": "final"},
        "aggregate": {"over": "worlds", "by": "mean"},
        "select": "true",
        "perspective": "actor",
        "better": "higher",
        "empty": None,
    }
    (donor / "measures.yaml").write_text(yaml.safe_dump({"measures": {"reading": measure}}))
    _change_yaml(donor / "levels" / level / "level.yaml", lambda d: d["level"].update(progress_measure="reading"))
    source = _run(donor, tmp_path, level=level, ticks=4)
    artifact = _artifact((source, Path(source.result.checkpoint["path"]), read_training_run(source.db_path).run_id))
    recipient = copytree(donor, tmp_path / "recipient", ignore=ignore_patterns(".compiled"))

    def change_items(doc):
        apple, medicine, _ = doc["items"]["item_types"]
        apple["programs"]["use"][0]["value"] = "energy + 0.5"
        medicine["cooldown"] = 40

    _change_yaml(recipient / "items.yaml", change_items)
    _change_yaml(recipient / "levels" / level / "items.yaml", lambda d: d["items_appearance"]["items"][0]["schedule"].update(period=60))
    _change_yaml(recipient / "effects.yaml", lambda d: d["effects"]["effect_definitions"][0].update(subject_disclosure="hidden"))
    _change_yaml(recipient / "measures.yaml", lambda d: d["measures"]["reading"].update(better="lower"))
    compiled = UniverseCompiler().compile(recipient, use_cache=False, write_cache=False)
    stage = prepare_transfer(artifact, compiled, level, source.population.q_network, parameter_policy="strict_complete")
    assert {head.disposition for head in stage.heads} == {"matched"}
    assert {delta.field: (delta.before, delta.after) for delta in stage.meaning_changes} == {
        "items.item_types.apple.programs.use.0.value": ("energy + 0.3", "energy + 0.5"),
        "items.item_types.medkit.cooldown": (50, 40),
        "items_appearance.items.0.schedule.period": (100, 60),
        "effects.effect_definitions.0.subject_disclosure": ("visible", "hidden"),
        "progress.reading.better": ("higher", "lower"),
    }


@pytest.mark.parametrize(("changed_field", "meaning"), [("action", "action"), ("reward", "reward"), ("transform", "reward")])
def test_same_shape_schema_mismatch_refuses(donor, tmp_path, changed_field, meaning):
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    if changed_field == "action":
        _change_yaml(pack / "actions.yaml", lambda d: d["actions"]["custom_actions"][0].update(name="PAUSE"))
        _change_yaml(pack / "levels" / LEVEL / "level.yaml", lambda d: d["level"]["enabled_actions"].update(custom=["PAUSE"]))
        _change_yaml(pack / "levels" / LEVEL / "evaluation.yaml", lambda d: d["evaluation"]["baselines"]["wait"].update(action="PAUSE"))
    elif changed_field == "transform":
        _change_yaml(
            pack / "levels" / LEVEL / "learner.yaml", lambda d: d["learner"].update(reward_transform=dict(type="clip", min=-1, max=1))
        )
    else:
        _change_yaml(pack / "levels" / LEVEL / "drive.yaml", lambda d: d["drive"]["extrinsic"][0].update(value="0.02"))
    target = _occupied_target(tmp_path / "occupied", pack_source=pack)
    net = target.population.q_network
    before = {k: v.clone() for k, v in net.named_parameters()}
    assert {k: v.shape for k, v in before.items()} == {k: v.shape for k, v in donor[0].population.q_network.named_parameters()}
    with pytest.raises(TransferCompatibilityError, match=meaning) as refusal:
        prepare_transfer(_artifact(donor), target.compiled, target.level_name, net, parameter_policy="strict_complete")
    receiver = _snapshot(target.population)
    with pytest.raises(TransferCompatibilityError, match=meaning) as live:
        transfer_artifact(target.population, _artifact(donor), parameter_policy="strict_complete", state_policy="fresh_target")
    assert live.value.heads == refusal.value.heads
    assert target.population._same_replay_state(receiver, _snapshot(target.population))
    changed = {h.index for h in refusal.value.heads if h.disposition == f"{meaning}_mismatch"}
    assert changed == ({len(refusal.value.heads) - 1} if meaning == "action" else set(range(len(refusal.value.heads))))
    assert all(torch.equal(before[k], v) for k, v in net.named_parameters())


def test_action_heads_bind_checked_operands_and_command_targets_by_name(tmp_path):
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "actions.yaml"
    document = yaml.safe_load(path.read_text())
    actions = document["actions"]["custom_actions"]
    # An action's name may contain a colon.
    # WAIT must not inherit WAIT:more's operands or lose any of its own.
    params = {"min": "0.0", "max": "1.0"}
    actions[0]["commands"] = [{"sample": "uniform", "params": params, "store_in": "health"}]
    action = dict(actions[0], name="WAIT:more", when="energy > 0.0")
    actions.append(action)
    _change_yaml(pack / "levels" / LEVEL / "level.yaml", lambda d: d["level"]["enabled_actions"]["custom"].append(action["name"]))
    write = dict(
        variable_id="energy",
        expression="0.25",
        condition="true",
        composition="overwrite",
        phase="after_interactions",
        priority=0,
        clamp=None,
        telemetry_label="wait",
    )
    command = {"modify": "health", "value": "0.5"}
    action.update(writes=[write], commands=[{"if": "true", "then": [command], "else": []}])

    def heads():
        path.write_text(yaml.safe_dump(document))
        compiled = UniverseCompiler().compile(pack, use_cache=False)
        return {h.action: h.action_identity for h in TransferIdentity.from_universe(compiled, LEVEL).heads}

    original = heads()
    params["max"] = "(1.0)"
    action.update(description="Wait a little longer", when="(energy > 0.0)")
    write.update(expression="(0.25)", condition="(true)", telemetry_label="rest")
    command.update(value="(0.5)")
    assert heads() == original
    for field, key, value in [
        (command, "modify", "energy"),
        (command, "value", "0.0"),
        (write, "expression", "0.0"),
        (write, "condition", "false"),
    ]:
        previous = field[key]
        field[key] = value
        changed = heads()
        assert {name for name in original if original[name] != changed[name]} == {"WAIT:more"}, key
        field[key] = previous


def test_object_action_transfer_binds_selection_and_program_name_but_allows_new_providers(tmp_path):
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    add_item(pack, "battery", ground=2, bag=2)
    groups = yaml.safe_load((pack / "groups.yaml").read_text())
    agent_members(groups).append(dict(id="reserve", type="collection", capacity=2, holds=["battery"]))
    (pack / "groups.yaml").write_text(yaml.safe_dump(groups))
    checkpoints = tmp_path / "checkpoints"
    with DemoRunner(pack, tmp_path / "run.db", checkpoints, level_name=LEVEL, max_environment_steps=1, max_episodes=1) as runner:
        runner.run()
        (path,) = checkpoints.rglob("*.pt")
        artifact = _artifact((runner, path, read_training_run(runner.db_path).run_id))
        network = runner.population.q_network

    # The same selection can reach different objects and run different implementations.
    groups["groups"]["groups"].append(group("cell", "item", [], capacity=1, identity="interchangeable"))
    (pack / "groups.yaml").write_text(yaml.safe_dump(groups))
    document = yaml.safe_load((pack / "items.yaml").read_text())
    items = document["items"]
    items["item_types"][0]["programs"]["use"] = [{"modify": "energy", "value": "0.5"}]
    items["item_types"].insert(0, dict(simple_behavior("cell"), programs={"take": []}))
    actions = {action["name"]: action for action in items["actions"]}
    actions["GET"].update(description="Choose an object", where=f"({actions['GET']['where']})")

    def compile_target():
        (pack / "items.yaml").write_text(yaml.safe_dump(document))
        return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)

    staged = prepare_transfer(artifact, compile_target(), LEVEL, network, parameter_policy="strict_complete")
    assert all(head.disposition == "matched" for head in staged.heads)
    use = actions["USE_SLOT_0"]
    for name, obj, field, value in [
        ("GET", actions["GET"]["source"], "at", "anywhere"),
        ("USE_SLOT_0", use["source"], "path", "reserve"),
        ("USE_SLOT_0", use["source"], "slot", 1),
        ("USE_SLOT_0", use, "where", "false"),
        ("USE_SLOT_0", use, "run", "release"),
    ]:
        previous = obj[field]
        obj[field] = value
        target = compile_target()
        for policy in ("partial", "strict_complete"):
            with pytest.raises(TransferCompatibilityError, match="action_mismatch") as refusal:
                prepare_transfer(artifact, target, LEVEL, network, parameter_policy=policy)
            assert [head.source.action for head in refusal.value.heads if head.disposition != "matched"] == [name]
        obj[field] = previous


def test_transfer_checks_the_next_episode_in_the_publication_name(donor, tmp_path):
    runner, path, run_id = donor
    copied = tmp_path / path.parent.name / "checkpoint_save00001_next00014.pt"
    copied.parent.mkdir()
    copied.write_bytes(path.read_bytes())
    copied.with_suffix(".pt.sha256").write_bytes(path.with_suffix(".pt.sha256").read_bytes())
    with pytest.raises(ValueError, match="filename.*episode"):
        _artifact((runner, copied, run_id))


def test_clean_transfer_stages_only_learned_state(donor):
    runner, _, _ = donor
    net = runner.population.q_network
    artifact = _artifact(donor)
    desired = {k: v.clone() for k, v in net.named_parameters()}
    target = copy.deepcopy(net)
    with torch.no_grad():
        for p in target.parameters():
            p.add_(5)
    before = {k: v.clone() for k, v in target.named_buffers()}
    assert set(before) - set(target.state_dict())
    stage = prepare_transfer(artifact, runner.compiled, runner.level_name, target, parameter_policy="strict_complete")
    assert stage.parameters.is_clean
    assert set(stage.parameters.loaded_parameters) == set(desired)
    assert all(torch.equal(p, desired[k]) for k, p in stage.online.named_parameters())
    assert all(not torch.equal(p, desired[k]) for k, p in target.named_parameters())
    assert before and all(torch.equal(x, dict(stage.online.named_buffers())[k]) for k, x in before.items())


def test_unproven_source_and_unknown_policies_refuse(donor):
    runner, path, _ = donor
    with pytest.raises(ValueError, match="source run"):
        TransferArtifact(
            path, source_db=runner.db_path, source_run_id="0" * 32, source_universe=runner.compiled, source_level=runner.level_name
        )
    artifact = _artifact(donor)
    for parameter, state in (("bad", "fresh_target"), ("partial", "bad")):
        with pytest.raises(ValueError, match="policy"):
            transfer_artifact(runner.population, artifact, parameter_policy=parameter, state_policy=state)
    with pytest.raises(TypeError):
        transfer_artifact(runner.population, artifact, parameter_policy="partial")


@pytest.mark.parametrize("reverse", [False, True])
def test_compatible_roster_change(donor, tmp_path, reverse):
    other = _run(copytree(PACK.with_name("token_transfer_c"), tmp_path / "other", ignore=ignore_patterns(".compiled")), tmp_path)
    (path,) = (tmp_path / "checkpoints").rglob("*.pt")
    peer = (other, path, read_training_run(other.db_path).run_id)
    source, receiver = (peer, donor[0]) if reverse else (donor, other)
    net = receiver.population.q_network
    artifact = _artifact(source)
    with pytest.raises(ValueError, match=r"complete parameter match.*encoders\.structure\."):
        prepare_transfer(artifact, receiver.compiled, receiver.level_name, net, parameter_policy="strict_complete")
    stage = prepare_transfer(artifact, receiver.compiled, receiver.level_name, net, parameter_policy="partial")
    assert not stage.parameters.is_clean
    assert (stage.parameters.cold_started_types if reverse else stage.parameters.dropped_types) == ("structure",)
    assert all(h.disposition == "matched" for h in stage.heads)
    assert stage.target.execution != artifact.identity.execution or stage.target.roster != artifact.identity.roster
    chosen = dict(stage.online.named_parameters())
    assert all(torch.equal(chosen[k], dict(net.named_parameters())[k]) for k in stage.parameters.cold_started_parameters)
    assert all(
        torch.equal(chosen[k], dict(source[0].population.q_network.named_parameters())[k]) for k in stage.parameters.loaded_parameters
    )


@pytest.mark.parametrize("reverse", [False, True])
def test_live_partial_roster_and_target_context(donor, tmp_path, reverse):
    other_pack = PACK.with_name("token_transfer_c")
    if reverse:
        other = _run(copytree(other_pack, tmp_path / "donor-pack", ignore=ignore_patterns(".compiled")), tmp_path / "donor")
        (path,) = (tmp_path / "donor" / "checkpoints").rglob("*.pt")
        donor = other, path, read_training_run(other.db_path).run_id
    runner = _occupied_target(tmp_path / "target", pack_source=PACK if reverse else other_pack)
    pop = runner.population
    before = _snapshot(pop)
    artifact = _artifact(donor)
    with pytest.raises(ValueError, match=r"complete parameter match.*encoders\.structure\."):
        transfer_artifact(pop, artifact, parameter_policy="strict_complete", state_policy="fresh_target")
    assert pop._same_replay_state(before, _snapshot(pop))
    report = transfer_artifact(pop, artifact, parameter_policy="partial", state_policy="retain_compatible")
    assert not report.parameters.is_clean
    assert (report.parameters.cold_started_types if reverse else report.parameters.dropped_types) == ("structure",)
    donor_parameters = dict(donor[0].population.q_network.named_parameters())
    donor_keys, target_keys = dict(report.source.identity_keys), dict(report.target.identity_keys)
    assert report.parameters.keyed_parameters
    for name, value in pop.q_network.named_parameters():
        if name in report.parameters.keyed_parameters:
            # A learned slot table written by key: each row is the donor's row of the same
            # declaration, or the receiver's own row where the donor declares none.
            type_name = name.removeprefix("encoder.slot_embeddings.")
            own = before["checkpoint"]["q_network"][name]
            rows = [
                donor_parameters[name][donor_keys[type_name].index(key)] if key in donor_keys[type_name] else own[row]
                for row, key in enumerate(target_keys[type_name])
            ]
            assert torch.equal(value, torch.stack(rows))
        else:
            expected = donor_parameters if name in report.parameters.loaded_parameters else before["checkpoint"]["q_network"]
            assert torch.equal(value, expected[name])
        assert torch.equal(value, dict(pop.target_network.named_parameters())[name])
    for key, network in (("online_buffers", pop.q_network), ("target_buffers", pop.target_network)):
        assert pop._same_replay_state(before[key], dict(network.named_buffers()))
    _next_receiving_step(runner)


def test_transfer_refuses_donor_policy_inconsistent_with_compiled_identity(tmp_path, monkeypatch):
    from townlet.population.vectorized import VectorizedPopulation

    original = VectorizedPopulation.capture_native_checkpoint_data

    def inconsistent(population, *, mode, defer_rows):
        capture = original(population, mode=mode, defer_rows=defer_rows)
        capture["reward_transform"]["policy"] = CLIPPED.model_dump()
        return capture

    with monkeypatch.context() as producer:
        producer.setattr(VectorizedPopulation, "capture_native_checkpoint_data", inconsistent)
        runner = _run(copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled")), tmp_path)
    (path,) = (tmp_path / "checkpoints").rglob("*.pt")
    with pytest.raises(ValueError, match="reward_transform"):
        _artifact((runner, path, read_training_run(runner.db_path).run_id))


def test_late_missing_parameters_report_target_retained_values(tmp_path, monkeypatch):
    from townlet.population.vectorized import VectorizedPopulation

    missing = ("encoder.encoders.variable_element.2.bias", "q_head.3.bias")
    original = VectorizedPopulation.capture_native_checkpoint_data

    def omit(population, *, mode, defer_rows):
        capture = original(population, mode=mode, defer_rows=defer_rows)
        weights = capture["q_network"]
        for key in missing:
            assert key in weights
            del weights[key]
        return capture

    with monkeypatch.context() as producer:
        producer.setattr(VectorizedPopulation, "capture_native_checkpoint_data", omit)
        runner = _run(copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled")), tmp_path)
    (path,) = (tmp_path / "checkpoints").rglob("*.pt")
    artifact = _artifact((runner, path, read_training_run(runner.db_path).run_id))
    receiver = _occupied_target(tmp_path / "recipient")
    population = receiver.population
    before, source_before = _snapshot(population), _snapshot(runner.population)
    for policy in ("retain_compatible", "fresh_target"):
        with pytest.raises(ValueError, match="complete parameter match"):
            transfer_artifact(population, artifact, parameter_policy="strict_complete", state_policy=policy)
        assert population._same_replay_state(source_before, _snapshot(runner.population))
        assert population.env.world_phase == "released-completed"
        assert population._same_replay_state(before, _snapshot(population))
    report = transfer_artifact(population, artifact, parameter_policy="partial", state_policy="retain_compatible")
    assert report.parameters.missing_parameters == missing
    for name, receiving in population.q_network.named_parameters():
        expected = before["checkpoint"]["q_network"] if name in missing else dict(runner.population.q_network.named_parameters())
        assert torch.equal(receiving, expected[name])
        assert torch.equal(receiving, dict(population.target_network.named_parameters())[name])
    weights = dict(runner.population.q_network.named_parameters())
    target = copy.deepcopy(runner.population.q_network)
    with torch.no_grad():
        for p in target.parameters():
            p.fill_(27)
    with pytest.raises(ValueError, match="complete parameter match"):
        prepare_transfer(artifact, runner.compiled, runner.level_name, target, parameter_policy="strict_complete")
    assert all(torch.all(p == 27) for p in target.parameters())
    stage = prepare_transfer(artifact, runner.compiled, runner.level_name, target, parameter_policy="partial")
    assert stage.parameters.partial_types == ("variable_element",)
    assert stage.parameters.missing_parameters == stage.parameters.cold_started_parameters == missing
    assert not stage.parameters.is_clean
    for k, p in stage.online.named_parameters():
        if k in missing:
            assert torch.all(p == 27)
        else:
            assert torch.equal(p, weights[k])


@pytest.mark.parametrize("family,mode", [("token_set", "interaction_mlp"), ("recurrent", "linear"), ("recurrent", "interaction_mlp")])
def test_selected_encoder_and_recurrent_family(donor, tmp_path, family, mode):
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))

    def configure(brain):
        brain["brain"]["encoder"]["row_encoder"] = {"mode": mode, **({"hidden_width": 12} if mode == "interaction_mlp" else {})}
        if mode == "linear":
            # A linear row encoder under mean reads a learned slot embedding only as presence, and
            # every slot here is always present: the compiler refuses `learned` as inert.
            brain["brain"]["encoder"]["slot_identity"] = "none"
        if family == "recurrent":
            brain["brain"]["memory"] = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}

    _change_yaml(pack / "brain.yaml", configure)
    if family == "recurrent":
        _change_yaml(
            pack / "levels" / LEVEL / "learner.yaml",
            lambda d: with_sequences(
                d["learner"], length=1, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean"
            ),
        )
    runner = _run(pack, tmp_path)
    (path,) = (tmp_path / "checkpoints").rglob("*.pt")
    artifact = _artifact((runner, path, read_training_run(runner.db_path).run_id))
    net = runner.population.q_network
    stage = prepare_transfer(artifact, runner.compiled, runner.level_name, net, parameter_policy="strict_complete")
    assert stage.parameters.is_clean
    assert set(stage.parameters.loaded_parameters) == set(dict(net.named_parameters()))
    assert all(torch.equal(v, dict(stage.online.named_buffers())[k]) for k, v in net.named_buffers())
    with pytest.raises(TransferCompatibilityError, match="brain encoder, memory or head"):
        prepare_transfer(_artifact(donor), runner.compiled, runner.level_name, net, parameter_policy="partial")


def test_same_geometry_payload_vocabulary_change(donor, tmp_path, monkeypatch):
    from types import MappingProxyType

    from townlet.universe.dto import token_spec

    original = token_spec.payload_schemas

    def revised(rank):
        schemas = original(rank)
        features = schemas["effect"]
        return MappingProxyType({**schemas, "effect": (*features[:-2], features[-1], features[-2])})

    # Compile and validate a source fixture with an equal-width revision of the engine schema.
    # Both universes pass the compiler's normal coherence checks under their respective vocabularies.
    with monkeypatch.context() as different_engine:
        different_engine.setattr(token_spec, "payload_schemas", revised)
        different_engine.setattr(token_spec, "PAYLOAD_SCHEMAS", revised(token_spec.BASE_POSITION_WIDTH))
        pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
        runner = _run(pack, tmp_path)
        (path,) = (tmp_path / "checkpoints").rglob("*.pt")
        artifact = _artifact((runner, path, read_training_run(runner.db_path).run_id))
    net = donor[0].population.q_network
    assert {k: p.shape for k, p in runner.population.q_network.named_parameters()} == {k: p.shape for k, p in net.named_parameters()}
    with pytest.raises(TransferCompatibilityError, match="schema"):
        prepare_transfer(artifact, donor[0].compiled, donor[0].level_name, net, parameter_policy="strict_complete")


def test_flat_encoder_refuses(donor):
    from townlet.universe.compiler import UniverseCompiler

    target = UniverseCompiler().compile(Path("configs/simple"), use_cache=False)
    with pytest.raises(ValueError, match=r"brain\.encoder\.type"):
        prepare_transfer(_artifact(donor), target, "L0_simple", donor[0].population.q_network, parameter_policy="partial")


def test_changed_source_tensor_refuses_before_staging(donor, monkeypatch):
    from townlet.training import transfer

    artifact = _artifact(donor)
    net = donor[0].population.q_network
    before = {k: v.clone() for k, v in net.named_parameters()}
    loader = transfer.load_token_network_state_by_type_with_policy

    def change_original(*args, **kwargs):
        next(iter(artifact._parameters.values())).fill_(73)
        return loader(*args, **kwargs)

    monkeypatch.setattr(transfer, "load_token_network_state_by_type_with_policy", change_original)
    stage = prepare_transfer(artifact, donor[0].compiled, donor[0].level_name, net, parameter_policy="strict_complete")
    assert all(torch.equal(p, before[k]) for k, p in stage.online.named_parameters())
    with pytest.raises(ValueError, match="parameter digest"):
        prepare_transfer(artifact, donor[0].compiled, donor[0].level_name, net, parameter_policy="partial")
    assert all(torch.equal(p, before[k]) for k, p in net.named_parameters())


def test_publication_owner_authorizes_exact_bytes(donor, tmp_path, monkeypatch):
    from townlet.training.checkpoint_utils import persist_checkpoint_digest

    runner, path, run_id = donor
    unauthorized = tmp_path / path.name
    original = path.read_bytes()
    unauthorized.write_bytes(original)
    persist_checkpoint_digest(unauthorized)

    def must_not_load(*args, **kwargs):
        pytest.fail("deserialized before validating the publication origin and digest")

    monkeypatch.setattr(torch, "load", must_not_load)
    with pytest.raises(ValueError, match="canonical publication"):
        _artifact((runner, unauthorized, run_id))
    try:
        path.write_bytes(original + b"changed")
        with pytest.raises(ValueError, match="publication digest"):
            _artifact(donor)
    finally:
        path.write_bytes(original)
        persist_checkpoint_digest(path)


def test_replacement_during_verified_read_uses_original_bytes(donor, monkeypatch):
    runner, path, _ = donor
    original = path.read_bytes()
    load = torch.load

    def replace_and_load(snapshot, **kwargs):
        assert kwargs["weights_only"] is True
        path.write_bytes(b"replacement")
        return load(snapshot, **kwargs)

    monkeypatch.setattr(torch, "load", replace_and_load)
    try:
        artifact = _artifact(donor)
        stage = prepare_transfer(
            artifact, runner.compiled, runner.level_name, runner.population.q_network, parameter_policy="strict_complete"
        )
        assert stage.parameters.is_clean
    finally:
        path.write_bytes(original)


def _occupied_target(tmp_path, *, pack_source=PACK):
    pack = copytree(pack_source, tmp_path / "receiver", ignore=ignore_patterns(".compiled"))

    def train(data):
        data["run"]["identity"]["seed"] = 173
        learner = data["learner"]
        learner["replay"].update(batch_size=2, min_size=1)
        learner["update"]["train_frequency"] = 1
        learner["optimizer"]["schedule"] = {"type": "step_decay", "step_size": 1, "gamma": 0.8}
        if learner["replay"]["type"] == "sequential_uniform":
            learner["update"]["sequence_length"] = 1
            with_priority(learner, alpha=0.6, beta=0.4, annealing=True, sampling_mode="successive_without_replacement")

    mutate_level_documents(pack / "levels" / LEVEL, train)
    runner = _run(pack, tmp_path, ticks=3, episodes=2)
    population = runner.population
    assert population.total_steps > 1
    assert population.training_step_counter > 0
    assert population.optimizer.state and population.scheduler.last_epoch > 0
    assert population.replay_buffer.readiness(population._replay_request()).ready
    return runner


def _snapshot(population):
    return copy.deepcopy(
        {
            "checkpoint": population.get_checkpoint_state(),
            "online_buffers": dict(population.q_network.named_buffers()),
            "target_buffers": dict(population.target_network.named_buffers()),
            "hidden": population.rollout_hidden,
            "fragments": population.current_episodes,
            "selector": population.current_epsilons,
        }
    )


def _verify_install(population, donor, before, report):
    choices = {entry.owner: entry.disposition for entry in report.state}
    assert len(choices) == len(report.state)
    for owner in ("online_and_target_buffers", "world_and_lifetime_clocks", "epsilon_and_cadence", "process_rng", "replay_sampler"):
        assert choices[owner] == "retained"
    assert choices["target_network"] == "recopied" and choices["gradients"] == "reset"
    for owner in ("replay_and_readiness", "optimizer_and_scheduler", "local_learner_clock", "rollout_and_hidden"):
        assert choices[owner] == ("reset" if report.state_policy == "fresh_target" else "retained")
    assert report.parameters.is_clean and all(head.disposition == "matched" for head in report.heads)
    assert report.provenance.run_id == donor[2]
    assert report.provenance.path == donor[1]
    assert report.target.execution == population.env.universe.resume_hash_for_level(population.env.level_name)
    assert report.source.execution == donor[0].compiled.resume_hash_for_level(donor[0].level_name)
    source = dict(donor[0].population.q_network.named_parameters())
    assert any(not torch.equal(before["checkpoint"]["q_network"][key], value) for key, value in source.items())
    assert set(report.parameters.loaded_parameters) == source.keys()
    for net, buffers in ((population.q_network, "online_buffers"), (population.target_network, "target_buffers")):
        assert all(torch.equal(value, source[key]) for key, value in net.named_parameters())
        assert population._same_replay_state(before[buffers], dict(net.named_buffers()))
    assert population.total_steps == before["checkpoint"]["total_steps"]
    assert population.clock_ledger.optimizer_updates == before["checkpoint"]["clock_ledger"]["optimizer_updates"]


def _next_receiving_step(runner):
    pop = runner.population
    tick = pop.total_steps
    reserve = runner.env.prepare_episode(
        batch_episode=pop.clock_ledger.completed_batch_episodes, release=runner.boundary_release, practice_stage=0
    )
    pop.bind_episode_worlds(world_ids=reserve.world_ids, world_episode_seqs=reserve.world_episode_seqs)
    pop.begin_batch_episode(reserve.batch_episode, runner.compiled.get_level(LEVEL).settings.episode.time_limit)
    record, receipt = pop.reset(reservation=reserve, retired_world_ids=())
    curiosity = pop.exploration.begin_episode(accepted=record.accepted)
    runner.env.activate_episode(accepted=record.accepted, population_receipt=receipt, curiosity_receipt=curiosity)
    pop.step_population(runner.env)
    assert pop.total_steps == tick + 1


@pytest.mark.parametrize("stale_env", [False, True], ids=["learner", "learner-and-environment"])
def test_population_refuses_override_of_compiled_reward_transform(tmp_path, monkeypatch, stale_env):
    from townlet.population.vectorized import VectorizedPopulation

    original = VectorizedPopulation.for_training

    def mismatched(*, learner_config, **kwargs):
        learner = learner_config.model_copy(update={"reward_transform": CLIPPED})
        if stale_env:
            env = kwargs["env"]
            env.level = replace(env.level, family_values={**env.level.family_values, "learner": learner})
        original(learner_config=learner, **kwargs)
        pytest.fail("constructed a learner with a reward transform outside the compiled identity")

    monkeypatch.setattr(VectorizedPopulation, "for_training", staticmethod(mismatched))
    with pytest.raises(ValueError, match="reward_transform"):
        _occupied_target(tmp_path)


@pytest.mark.parametrize("owner", ["configuration", "learner", "after_staging"])
def test_transfer_refuses_live_reward_transform_drift(donor, tmp_path, monkeypatch, owner):
    from townlet.population import vectorized

    artifact = _artifact(donor)
    population = _occupied_target(tmp_path).population
    before = _snapshot(population)
    stage = vectorized.prepare_transfer

    def change_after_staging(*args, **kwargs):
        result = stage(*args, **kwargs)
        patch.setattr(population._learner, "reward_transform", CLIPPED)
        return result

    for policy in ("retain_compatible", "fresh_target"):
        with monkeypatch.context() as patch:
            if owner == "configuration":
                patch.setattr(population, "learner_config", population.learner_config.model_copy(update={"reward_transform": CLIPPED}))
            elif owner == "learner":
                patch.setattr(population._learner, "reward_transform", CLIPPED)
            else:
                patch.setattr(vectorized, "prepare_transfer", change_after_staging)
            with pytest.raises(ValueError, match="reward_transform"):
                transfer_artifact(population, artifact, parameter_policy="strict_complete", state_policy=policy)
        assert population._same_replay_state(before, _snapshot(population))


def test_raw_token_transfer_refuses_live_reward_transform_drift(tmp_path, monkeypatch):
    population = _occupied_target(tmp_path).population
    before = _snapshot(population)
    with monkeypatch.context() as patch:
        patch.setattr(population._learner, "reward_transform", CLIPPED)
        with pytest.raises(ValueError, match="reward_transform"):
            population.load_token_network_cross_universe(population.q_network.state_dict())
    assert population._same_replay_state(before, _snapshot(population))


@pytest.mark.parametrize("policy", ["fresh_target", "retain_compatible", "token_weights"])
def test_transfer_treats_reward_scale_as_receiver_learning_state(tmp_path, policy):
    pack = copytree(PACK, tmp_path / "scaled", ignore=ignore_patterns(".compiled"))

    def train_donor(data):
        learner = data["learner"]
        learner["reward_transform"] = {"type": "running_scale", "min_scale": 0.1}
        learner["replay"].update(batch_size=1, min_size=1)
        learner["update"]["train_frequency"] = 1

    _change_yaml(pack / "levels" / LEVEL / "learner.yaml", train_donor)
    runner = _occupied_target(tmp_path / "target", pack_source=pack)
    population = runner.population
    before = population.get_checkpoint_state()["reward_transform"]
    assert before["scale"]["count"] > 0 and before["scale"]["sum_squares"] > 0
    if policy == "token_weights":
        population.load_token_network_cross_universe(population.q_network.state_dict())
    else:
        donor = _run(pack, tmp_path / "donor")
        assert 0 < donor.population.get_checkpoint_state()["reward_transform"]["scale"]["count"] < before["scale"]["count"]
        (path,) = (tmp_path / "donor" / "checkpoints").rglob("*.pt")
        source = _artifact((donor, path, read_training_run(donor.db_path).run_id))
        report = transfer_artifact(population, source, parameter_policy="strict_complete", state_policy=policy)
        assert {s.owner: s.disposition for s in report.state}["reward_scale"] == ("reset" if policy == "fresh_target" else "retained")
    restored = population.get_checkpoint_state()
    expected = before["scale"] if policy == "retain_compatible" else {"count": 0, "sum_squares": 0.0, "origin_updates": 0}
    assert restored["reward_transform"] == {"policy": before["policy"], "scale": expected}
    population.validate_native_checkpoint_data(restored, mode="completed_boundary")


def test_fresh_target_transfer_has_no_history(donor, tmp_path):
    runner = _occupied_target(tmp_path)
    population = runner.population
    before, source = _snapshot(population), _snapshot(donor[0].population)
    report = transfer_artifact(population, _artifact(donor), parameter_policy="strict_complete", state_policy="fresh_target")
    _verify_install(population, donor, before, report)
    assert population._same_replay_state(source, _snapshot(donor[0].population))
    assert population.training_step_counter == 0 and not population.optimizer.state
    readiness = population.replay_buffer.readiness(population._replay_request())
    assert not readiness.ready and readiness.retained_transitions == 0
    assert population.scheduler.last_epoch == population._scheduler_initial_epoch
    assert not any(population._optimizer_parameter_updates)
    population.validate_native_checkpoint_data(population.get_checkpoint_state(), mode="completed_boundary")
    _next_receiving_step(runner)


def test_live_state_policy_is_explicit(donor, tmp_path):
    runner = _occupied_target(tmp_path)
    population = runner.population
    replay = population.replay_buffer
    before, source = _snapshot(population), _snapshot(donor[0].population)
    with pytest.raises(ValueError, match="policy"):
        population.env.transfer_artifact(population=population, source=_artifact(donor), parameter_policy="partial", state_policy="unknown")
    assert population._same_replay_state(before, _snapshot(population))
    report = transfer_artifact(population, _artifact(donor), parameter_policy="strict_complete", state_policy="retain_compatible")
    _verify_install(population, donor, before, report)
    assert population._same_replay_state(source, _snapshot(donor[0].population))
    assert population.replay_buffer is replay
    checkpoint = population.get_checkpoint_state()
    for key in ("replay_buffer", "training_step_counter", "clock_ledger", "optimizer", "scheduler", "exploration_state"):
        assert population._same_replay_state(checkpoint[key], before["checkpoint"][key])
    population.validate_native_checkpoint_data(checkpoint, mode="completed_boundary")
    _next_receiving_step(runner)


def _adaptive_target(tmp_path, scope):
    pack = copytree(PACK, tmp_path / "provider", ignore=ignore_patterns(".compiled"))
    level = pack / "levels" / LEVEL
    set_transfer_curiosity(level, scope)
    return pack


def _reward_identities(pack):
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    return [head.reward_identity for head in TransferIdentity.from_universe(compiled, LEVEL).heads]


def _evaluated_rewards(pack):
    return learner_reward_parameters(UniverseCompiler().compile(pack, use_cache=False), LEVEL)


def test_adaptive_progress_is_part_of_an_evaluated_reward_and_not_of_a_transferred_head(tmp_path):
    pack = _adaptive_target(tmp_path, "shared")
    level = pack / "levels" / LEVEL
    original, evaluated = _reward_identities(pack), _evaluated_rewards(pack)
    _change_yaml(level / "level.yaml", lambda data: data["level"].update(active_vision="partial", vision_range=0.5))
    assert _reward_identities(pack) == original and _evaluated_rewards(pack) == evaluated
    _change_yaml(level / "measures.yaml", lambda data: data["measures"]["duration"].update(better="lower"))
    assert _reward_identities(pack) == original and _evaluated_rewards(pack) != evaluated


def test_delivered_reward_parameters_exclude_the_training_transform(tmp_path):
    pack = _adaptive_target(tmp_path, "shared")
    level = pack / "levels" / LEVEL
    original = UniverseCompiler().compile(pack, use_cache=False)
    _change_yaml(level / "learner.yaml", lambda data: data["learner"].update(reward_transform=CLIPPED.model_dump()))
    clipped = UniverseCompiler().compile(pack, use_cache=False)
    assert learner_reward_parameters(original, LEVEL) == learner_reward_parameters(clipped, LEVEL)
    assert TransferIdentity.from_universe(original, LEVEL).heads != TransferIdentity.from_universe(clipped, LEVEL).heads


def test_transfer_reward_identity_only_uses_gamma_when_a_potential_pays_it(tmp_path):
    pack = _adaptive_target(tmp_path, "shared")
    level = pack / "levels" / LEVEL
    original = _reward_identities(pack)
    _change_yaml(level / "learner.yaml", lambda data: data["learner"]["algorithm"].update(gamma=0.1))
    assert _reward_identities(pack) == original
    potential = {"id": "potential_cost", "kind": "potential", "value": "energy"}
    _change_yaml(level / "drive.yaml", lambda data: data["drive"]["shaping"].append(potential))
    discounted = _reward_identities(pack)
    _change_yaml(level / "learner.yaml", lambda data: data["learner"]["algorithm"].update(gamma=0.99))
    assert _reward_identities(pack) != discounted


@pytest.mark.parametrize("origin", ["weight", "shaping"])
def test_an_evaluated_reward_only_uses_a_clock_read_by_the_reward_program(tmp_path, origin):
    pack = _adaptive_target(tmp_path, "shared")
    level = pack / "levels" / LEVEL
    _change_yaml(pack / "stratum.yaml", lambda data: data["stratum"].update(temporal_support="enabled"))
    _change_yaml(level / "level.yaml", lambda data: data["level"].update(active_temporal=True, day_length=24))
    original = _evaluated_rewards(pack)
    _change_yaml(level / "level.yaml", lambda data: data["level"].update(day_length=12))
    assert _evaluated_rewards(pack) == original
    expression = "where(time_in_window(tick, 9, 15), 1.0, 0.0)"
    if origin == "weight":
        _change_yaml(level / "learner.yaml", lambda data: data["learner"]["intrinsic"].update(weight=expression))
    else:
        _change_yaml(level / "drive.yaml", lambda data: data["drive"]["shaping"][0].update(value=expression))
    timed = _evaluated_rewards(pack)
    assert timed != original
    _change_yaml(level / "level.yaml", lambda data: data["level"].update(day_length=24))
    assert _evaluated_rewards(pack) != timed


@pytest.mark.parametrize("scope", ["shared", "per_world"])
@pytest.mark.parametrize("state", ["fresh_target", "retain_compatible"])
def test_live_recurrent_adaptive_provider_transfer(tmp_path, scope, state):
    pack = _adaptive_target(tmp_path, scope)
    level = pack / "levels" / LEVEL

    def configure(data):
        training = data["learner"]
        training["replay"]["batch_size"] = 2
        # A full window must fit inside an episode, or the declaration is refused at compile.
        data["level"]["episode"]["time_limit"] = 2
        with_sequences(training, length=2, sequence_mode="fixed_full", retention_mode="whole_episode", objective="window_mean")

    def recurrent(brain):
        brain["brain"]["memory"] = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}

    mutate_level_documents(level, configure)
    _change_yaml(pack / "brain.yaml", recurrent)
    donor = _run(pack, tmp_path / "donor", ticks=2)
    (path,) = (tmp_path / "donor" / "checkpoints").rglob("*.pt")
    origin = (donor, path, read_training_run(donor.db_path).run_id)
    receiver = _occupied_target(tmp_path / "target", pack_source=pack)
    pop = receiver.population

    def native(snapshot):
        bank = snapshot["checkpoint"]["exploration_state"]["bank"]
        assert bank["descriptor"]["scope"] == scope
        return bank["shared_backend"]["native"] if scope == "shared" else bank["worlds"][0]["backend"]["backend"]

    before, source = _snapshot(pop), _snapshot(donor.population)
    prior_replay = before["checkpoint"]["replay_buffer"]
    assert (
        pop.is_recurrent
        and pop.use_per
        and prior_replay["priority_state"]["completed_episodes"] == pop.clock_ledger.completed_batch_episodes
    )
    prior_provider = native(before)
    service = prior_provider["rnd_state"]["predictor_service"]
    pending = len(service["pending_observations"])
    assert pending > 0 and prior_provider["measure_history"]
    assert len(native(source)["rnd_state"]["predictor_service"]["pending_observations"]) != pending
    rng = torch.get_rng_state()
    expected_rng = rng
    if state == "fresh_target" and scope == "shared":
        reference = _occupied_target(tmp_path / "reference", pack_source=pack)
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(rng)
            reference.population.load_token_network_cross_universe(donor.population.q_network.state_dict())
            expected_rng = torch.get_rng_state()
        assert not torch.equal(expected_rng, rng)
        torch.set_rng_state(rng)
    report = transfer_artifact(pop, _artifact(origin), parameter_policy="strict_complete", state_policy=state)
    _verify_install(pop, origin, before, report)
    assert pop._same_replay_state(source, _snapshot(donor.population))
    assert torch.equal(torch.get_rng_state(), expected_rng)
    after = _snapshot(pop)
    replay = after["checkpoint"]["replay_buffer"]
    assert replay["priority_state"]["completed_episodes"] == pop.clock_ledger.completed_batch_episodes
    readiness = pop.replay_buffer.readiness(pop._replay_request())
    assert readiness.ready == (state == "retain_compatible")
    provider = native(after)
    decisions = {s.owner: s.disposition for s in report.state}
    if state == "fresh_target":
        assert decisions["provider_tails"] == decisions["provider_learning_and_annealing"] == "reset"
        assert readiness.retained_transitions == 0
        fresh_service = provider["rnd_state"]["predictor_service"]
        assert len(fresh_service["pending_observations"]) == 0
        assert fresh_service["admitted_rows"] == service["admitted_rows"]
        assert fresh_service["dropped_rows"] == service["dropped_rows"] + pending
        assert pop.clock_ledger.predictor_dropped_rows == before["checkpoint"]["clock_ledger"]["predictor_dropped_rows"] + pending
        assert not provider["measure_history"] and provider["current_intrinsic_weight"] == provider["initial_intrinsic_weight"]
        assert all(torch.count_nonzero(tensor) == 0 for tensor in pop.rollout_hidden)
        assert all(not episode["observations"] for episode in pop.current_episodes)
    else:
        assert decisions["provider_tails"] == decisions["provider_learning_and_annealing"] == "retained"
        assert pop._same_replay_state(after["checkpoint"]["exploration_state"], before["checkpoint"]["exploration_state"])
        assert pop._same_replay_state(replay, prior_replay)
        assert pop._same_replay_state(after["fragments"], before["fragments"])
        assert pop._same_replay_state(after["hidden"], before["hidden"])
    pop.validate_native_checkpoint_data(after["checkpoint"], mode="completed_boundary")
    _next_receiving_step(receiver)


def _random_identities(patch) -> None:
    """Build every token-set encoder with random slot tables and trait vectors (seeded by shape)."""
    original = TokenSetEncoder.__init__

    def build(self, *args, **kwargs):
        original(self, *args, **kwargs)
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if name.startswith(("slot_embeddings.", "trait_embeddings.")):
                    parameter.normal_(generator=torch.Generator().manual_seed(len(name) + parameter.numel()))

    patch.setattr(TokenSetEncoder, "__init__", build)


def test_learned_slot_embeddings_carry_by_declaration(donor, tmp_path, monkeypatch):
    def learned(brain):
        brain["brain"]["encoder"].update(slot_identity="learned", row_encoder={"mode": "interaction_mlp", "hidden_width": 12})

    packs = {}
    for name in ("token_transfer_a", "token_transfer_c"):
        packs[name] = copytree(PACK.with_name(name), tmp_path / name / "pack", ignore=ignore_patterns(".compiled"))
        _change_yaml(packs[name] / "brain.yaml", learned)
    # One tick trains nothing, so the source's tables would stay zero and every row would equal
    # every other: give the source run distinct rows, so a row landing on its key is observable.
    with monkeypatch.context() as patch:
        _random_identities(patch)
        source = _run(packs["token_transfer_a"], tmp_path / "token_transfer_a")
    (path,) = (tmp_path / "token_transfer_a" / "checkpoints").rglob("*.pt")
    artifact = _artifact((source, path, read_training_run(source.db_path).run_id))
    source_parameters = dict(source.population.q_network.named_parameters())
    assert any(key.startswith("encoder.slot_embeddings.") for key in source_parameters)

    # Another universe binds other slots: each row the receiver shares a declaration for is the
    # source's row of that declaration, and what only the source declares is dropped.
    receiver = _run(packs["token_transfer_c"], tmp_path / "token_transfer_c")
    net = receiver.population.q_network
    assert artifact.identity.layout_hash != TransferIdentity.from_universe(receiver.compiled, receiver.level_name).layout_hash
    with pytest.raises(
        ValueError, match=re.escape("different `variable_element` identities. Only in the source: ['threat_level']. Only in the target: []")
    ):
        prepare_transfer(artifact, receiver.compiled, receiver.level_name, net, parameter_policy="strict_complete")
    stage = prepare_transfer(artifact, receiver.compiled, receiver.level_name, net, parameter_policy="partial")
    assert stage.parameters.carried_keys["variable_element"] == ("energy", "health")
    assert stage.parameters.dropped_keys["variable_element"] == ("threat_level",)
    assert "encoder.slot_embeddings.structure" in stage.parameters.dropped_parameters
    staged = dict(stage.online.named_parameters())
    assert torch.count_nonzero(source_parameters["encoder.slot_embeddings.variable_element"]) > 0
    source_keys = dict(artifact.identity.identity_keys)["variable_element"]
    target_keys = dict(stage.target.identity_keys)["variable_element"]
    for row, key in enumerate(target_keys):
        source_row = source_parameters["encoder.slot_embeddings.variable_element"][source_keys.index(key)]
        assert torch.equal(staged["encoder.slot_embeddings.variable_element"][row], source_row), key.label
    assert "encoder.encoders.variable_element.0.weight" in stage.parameters.loaded_parameters
    source_slots = {key for key in source_parameters if key.startswith("encoder.slot_embeddings.")}

    # The same universe: every key is carried, so strict transfer accepts.
    target = copy.deepcopy(source.population.q_network)
    with torch.no_grad():
        for parameter in target.parameters():
            parameter.add_(5)
    stage = prepare_transfer(artifact, source.compiled, source.level_name, target, parameter_policy="strict_complete")
    assert stage.parameters.is_clean and source_slots <= set(stage.parameters.loaded_parameters)
    assert all(torch.equal(p, source_parameters[k]) for k, p in stage.online.named_parameters())

    # A `none` brain never receives a `learned` checkpoint.
    with pytest.raises(TransferCompatibilityError, match="brain encoder, memory or head"):
        prepare_transfer(artifact, donor[0].compiled, donor[0].level_name, donor[0].population.q_network, parameter_policy="partial")


def test_traits_and_the_effect_table_carry_through_prepare_transfer(tmp_path, monkeypatch):
    """A ship with fuel and hull to a ship with fuel, reserve_fuel and armor, all in the same two
    roles: fuel's row carries by id, every trait vector by name, and the effect table whole."""
    roles = Path("configs/test")
    source_pack = copytree(roles / "trait_roles_a", tmp_path / "a" / "pack", ignore=ignore_patterns(".compiled"))
    target_pack = copytree(roles / "trait_roles_b", tmp_path / "b" / "pack", ignore=ignore_patterns(".compiled"))
    with monkeypatch.context() as patch:
        _random_identities(patch)
        source = _run(source_pack, tmp_path / "a", level="L0_learned")
    (path,) = (tmp_path / "a" / "checkpoints").rglob("*.pt")
    artifact = _artifact((source, path, read_training_run(source.db_path).run_id))
    receiver = _run(target_pack, tmp_path / "b", level="L0_learned")
    net = receiver.population.q_network
    source_parameters = dict(source.population.q_network.named_parameters())

    with pytest.raises(
        ValueError,
        match=re.escape(
            "The source and target declare different `variable_element` identities. Only in the source: ['hull']. "
            "Only in the target: ['armor', 'reserve_fuel']. Traits only in the source: []. Only in the target: []. "
            "Learned identity is carried by declaration id and traits by name."
        ),
    ):
        prepare_transfer(artifact, receiver.compiled, receiver.level_name, net, parameter_policy="strict_complete")
    stage = prepare_transfer(artifact, receiver.compiled, receiver.level_name, net, parameter_policy="partial")

    report = stage.parameters
    assert {t: names for t, names in report.cold_keys.items() if names} == {"variable_element": ("armor", "reserve_fuel")}
    assert {t: names for t, names in report.dropped_keys.items() if names} == {"variable_element": ("hull",)}
    assert dict(report.carried_traits) == {
        "affordance": ("repairs",),
        "effect": ("protective",),
        "variable_element": ("burned_by_moving", "lost_to_hazards"),
    }
    assert not any(report.cold_traits.values()) and not any(report.dropped_traits.values())
    staged = dict(stage.online.named_parameters())
    for name, value in source_parameters.items():
        if name.startswith("encoder.trait_embeddings."):
            assert torch.count_nonzero(value) > 0 and torch.equal(staged[name], value), name
    assert torch.count_nonzero(source_parameters["encoder.slot_embeddings.effect"]) > 0
    assert "encoder.slot_embeddings.effect" in report.loaded_parameters
    assert torch.equal(staged["encoder.slot_embeddings.effect"], source_parameters["encoder.slot_embeddings.effect"])
    source_keys, target_keys = dict(artifact.identity.identity_keys), dict(stage.target.identity_keys)
    table = staged["encoder.slot_embeddings.variable_element"]
    for row, key in enumerate(target_keys["variable_element"]):
        if key.label == "fuel":
            source_row = source_keys["variable_element"].index(key)
            assert torch.equal(table[row], source_parameters["encoder.slot_embeddings.variable_element"][source_row])
        else:
            assert torch.count_nonzero(table[row]) == 0, key.label


def test_q_head_settings_gate_checkpoint_resume_and_partial_transfer(donor, tmp_path):
    from townlet.training.checkpoint_utils import assert_checkpoint_identity, load_checkpoint_for_mode

    runner, path, run_id = donor
    checkpoint = load_checkpoint_for_mode(path, source_run_id=run_id, requested_mode="learned_fresh_episode")
    assert assert_checkpoint_identity(checkpoint, runner.compiled, LEVEL)
    artifact = _artifact(donor)
    for field, value in (("activation", "tanh"), ("layer_norm", False), ("dropout", 0.25)):
        work = tmp_path / field
        pack = copytree(PACK, work / "pack", ignore=ignore_patterns(".compiled"))
        _change_yaml(pack / "brain.yaml", lambda d: d["brain"]["head"].update({field: value}))
        receiver = _run(pack, work)
        assert receiver.compiled.get_level(LEVEL).brain_hash != checkpoint["brain_hash"]
        with pytest.raises(ValueError, match="brain_hash mismatch"):
            assert_checkpoint_identity(checkpoint, receiver.compiled, LEVEL)
        with pytest.raises(TransferCompatibilityError, match="brain encoder, memory or head"):
            prepare_transfer(artifact, receiver.compiled, LEVEL, receiver.population.q_network, parameter_policy="partial")


@pytest.mark.parametrize(
    ("changed", "expected"),
    [
        ("same", {}),
        ("scale", {"observations.agent.energy.normalization.max": (1.0, 2.0)}),
        ("discount", {"learner.algorithm.gamma": (0.99, 0.0)}),
        ("cap", {"timing.episode.time_limit": (100, 120)}),
    ],
)
def test_prepared_transfer_compares_verified_meanings_before_installation(donor, tmp_path, changed, expected):
    pack = copytree(PACK, tmp_path / "target", ignore=ignore_patterns(".compiled"))
    if changed == "scale":
        _change_yaml(pack / "groups.yaml", lambda d: agent_members(d)[0]["normalization"].update(max=2.0))
    if changed == "discount":
        _change_yaml(pack / "levels" / LEVEL / "learner.yaml", lambda d: d["learner"]["algorithm"].update(gamma=0.0))
    if changed == "cap":
        _change_yaml(pack / "levels" / LEVEL / "level.yaml", lambda d: d["level"]["episode"].update(time_limit=120))
    recipient = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    source = _artifact(donor)
    network = donor[0].population.q_network
    before = copy.deepcopy(network.state_dict())
    stage = prepare_transfer(source, recipient, LEVEL, network, parameter_policy="strict_complete")
    assert {entry.field: (entry.before, entry.after) for entry in stage.meaning_changes} == expected
    assert all(head.disposition == "matched" for head in stage.heads)
    assert stage.parameters.is_clean and set(stage.parameters.loaded_parameters) == set(dict(network.named_parameters()))
    assert all(torch.equal(network.state_dict()[k], value) for k, value in before.items())


def test_changed_donor_interface_cannot_authorise_transfer(donor):
    source = _artifact(donor)
    latest = replace(source.identity, meanings=())
    object.__setattr__(source, "identity", latest)
    receiver = donor[0]
    net = receiver.population.q_network
    before = copy.deepcopy(net.state_dict())
    with pytest.raises(ValueError, match="source interface"):
        prepare_transfer(source, receiver.compiled, receiver.level_name, net, parameter_policy="strict_complete")
    assert all(torch.equal(net.state_dict()[k], value) for k, value in before.items())


def test_interaction_and_fifth_axis_movement_at_index_eight_never_match(tmp_path):
    base = Path("configs/test/gridnd_4d_pack")
    pack = copytree(base, tmp_path / "donor", ignore=ignore_patterns(".compiled"))
    (pack / "brain.yaml").write_bytes((PACK / "brain.yaml").read_bytes())
    runner = _run(pack, tmp_path, level="L0_test")
    (path,) = (tmp_path / "checkpoints").rglob("*.pt")
    source = _artifact((runner, path, read_training_run(runner.db_path).run_id))
    target = copytree(pack, tmp_path / "recipient", ignore=ignore_patterns(".compiled"))
    _change_yaml(target / "stratum.yaml", lambda d: d["stratum"]["substrate"]["gridnd"].update(rank=5))
    _change_yaml(target / "levels/L0_test/arena.yaml", lambda d: d["arena"]["axes"].append({"size": 5, "boundary": "clamp"}))
    _change_yaml(
        target / "groups.yaml",
        lambda d: next(m for m in agent_members(d) if m["id"] == "position").update(dims=5, initial_value=[0.0] * 5),
    )
    receiver = _run(target, tmp_path / "other", level="L0_test")
    before = _snapshot(receiver.population)
    for policy in ("strict_complete", "partial"):
        with pytest.raises(TransferCompatibilityError, match="8=action_mismatch") as error:
            transfer_artifact(receiver.population, source, parameter_policy=policy, state_policy="fresh_target")
        entry = error.value.heads[8]
        assert entry.source.action == "INTERACT" and entry.target.action == "DIM4_NEG"
        assert "INTERACT" in str(error.value) and "DIM4_NEG" in str(error.value)
        assert any(delta.field == "actions.8.name" for delta in error.value.meaning_changes)
        assert receiver.population._same_replay_state(before, _snapshot(receiver.population))
