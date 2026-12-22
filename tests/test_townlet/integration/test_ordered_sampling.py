"""One authored experiment across declaration order, saved VFS samples and command streams."""

from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode, walk_to_affordances
from tests.test_townlet.helpers.offer_pack import OFFER_LEVEL, offer_pack
from tests.test_townlet.regressions.test_uac_authored_world_rules import edit
from townlet.config.resolved_launch import resolve_launch
from townlet.environment.interaction import interaction_record
from townlet.universe.authoring import compile_result
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.inspection import execution_summary
from townlet.vfs.random_draws import DrawStream


def _split(path: Path, field: str, moving: list, fixed: list, *, position: int) -> Path:
    family = path.stem
    body = yaml.safe_load(path.read_text())[family]
    fragment = path.with_name(f"a-{family}.yaml")
    for target, entries, order in ((fragment, moving, position), (path, fixed, 20)):
        part = {**body, "fragment_order": {field: order}, field: entries}
        target.write_text(yaml.safe_dump({family: part}, sort_keys=False))
    return fragment


def _split_experiment(pack: Path) -> tuple[Path, Path]:
    path = pack / "groups.yaml"
    agent, *targets = yaml.safe_load(path.read_text())["groups"]["groups"]
    cash = next(member for member in agent["members"] if member["id"] == "money")
    cash["bounds"][1] = 100.0
    cash["normalization"]["max"] = 50.0  # Deliberately saturated above 50. Its warning follows the fragment.
    for name, expression in (
        ("rate", "uniform(0.0, 1.0)"),
        ("price", "fraction(money) * rate"),
        ("before", None),
        ("after", None),
        ("again", None),
        ("bonus", None),
    ):
        agent["members"].append(
            dict(
                id=name,
                type="scalar",
                lifetime="episode",
                expression=expression,
                initial_value=-1.0 if name == "before" else 0.0,
                bounds=None,
                readable_by=["engine", "agent"],
                writable_by=["engine"],
                exposed_to=[],
            )
        )
    # Put the moving agent third in the merged list. The local index in the file remains zero.
    group_path = _split(path, "groups", [agent], targets, position=30)
    path = pack / "levels" / OFFER_LEVEL / "affordances.yaml"
    job, bed = yaml.safe_load(path.read_text())["affordances"]["affordances"]
    job["interactions"]["on_start"] = [
        {"modify": "before", "value": "price"},
        *job["interactions"]["on_start"],
        {"sample": "uniform", "params": {"min": 0.0, "max": 1.0}, "store_in": "bonus"},
        {"modify": "after", "value": "price"},
        {"modify": "again", "value": "price"},
    ]
    return group_path, _split(path, "affordances", [job], [bed], position=10)


def _play(product: CompiledUniverse, job: Path, worlds: tuple[str, str], monkeypatch: pytest.MonkeyPatch, device: str):
    execution = execution_summary(product, OFFER_LEVEL)
    first, second = execution["affordance_order"]
    assert [first["name"], second["name"]] == ["Job", "Bed"]
    assert first["origin"]["location"].startswith(f"{job}:")
    assert first["origin"]["fragment_order"] == 10
    assert execution["run"]["seed"] == 42
    assert {"name": "rate", "site": "var:rate", "scope": "agent"} in execution["sampled_variables"]
    assert all(row["name"] != "price" for row in execution["sampled_variables"])
    level = product.get_level(OFFER_LEVEL)
    trace = []
    sample = DrawStream.uniform

    def record(stream, name, like):
        draw = sample(stream, name, like)
        trace.append((stream._site, stream._ordinal, dict(zip(worlds, draw.tolist(), strict=True))))
        return draw

    with monkeypatch.context() as patch:
        patch.setattr(DrawStream, "uniform", record)
        env = create_world_environment(product, level=OFFER_LEVEL, worlds=worlds, device=device)
        _, step = start_manual_episode(env)
        if level.arena is not None:
            walk_to_affordances(env, step, ("Job", "Job"))
        initial = env._get_observations().clone()

        def read(name):
            return env.vfs_registry.get(name, reader="engine").clone()

        rate = read("rate")
        assert torch.equal(read("before"), torch.full((2,), -1.0, device=device))
        assert torch.all(rate > 0) and rate[0] != rate[1]
        trace.clear()
        result = step(torch.full((2,), env.action_ids["INTERACT"], dtype=torch.long, device=device))
        assert torch.equal(read("money"), torch.full((2,), 10.0, device=device))
        assert torch.equal(read("before"), torch.zeros(2, device=device))
        assert torch.equal(read("after"), 0.1 * rate)
        assert torch.equal(read("again"), read("after"))
        assert len(trace) == 1  # Publish the successor rate once, never redraw in the command.
        assert trace[0][2] == dict(zip(worlds, read("rate").tolist(), strict=True))
        bonus = read("bonus")
        assert 0 < bonus[0] < 1 and 0 < bonus[1] < 1 and bonus[0] != bonus[1]
        lanes = {}
        for i, world in enumerate(worlds):
            counts = env.command_streams.cursors[i].counts
            assert list(counts.values()) == [1]
            record = interaction_record(result.info["interaction"], i)
            assert record == {"resolved": "Job", "completed": True, "interrupted": None, "elapsed_ticks": 1}
            lanes[world] = (dict(counts), rate[i].item(), bonus[i].item(), initial[i].tolist(), result.observations[i].tolist(), record)
        return (
            product.family_hashes,
            level.family_hashes,
            product.resume_hash_for_level(OFFER_LEVEL),
            level.layout_hash,
            level.vfs_hash,
            level.action_schema_hash,
            level.observation_schema_hash,
            env.action_ids,
            env.affordance_slots,
            trace,
            lanes,
        )


@pytest.mark.parametrize("spatial", [False, True])
@pytest.mark.parametrize(
    "device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]
)
def test_rename_preserves_draw_sites_live_formulas_and_the_observed_step(tmp_path, monkeypatch, spatial, device):
    pack = offer_pack(tmp_path, spatial=spatial)
    group, job = _split_experiment(pack)

    def run_products():
        fresh = compile_result(pack, cache="off")
        cached = compile_result(pack, cache="read_write")
        assert fresh.universe is not None and cached.universe is not None
        (clipped,) = [d for d in fresh.diagnostics if d.code == "OBSERVATION_CLIPPED"]
        assert clipped.location.startswith(f"{group}:")
        assert clipped.field_path == "groups:groups[0].members[2].normalization.max"
        assert cached.diagnostics == compile_result(pack, cache="read").diagnostics == fresh.diagnostics
        launch = resolve_launch(pack / "levels" / OFFER_LEVEL, level_name=None)
        saved = tmp_path / "detached.msgpack"
        cached.universe.save_to_cache(saved)
        loaded = CompiledUniverse.load_from_cache(saved)
        expected = _play(fresh.universe, job, ("w0", "w1"), monkeypatch, device)
        assert _play(launch.compiled, job, ("w0", "w1"), monkeypatch, device) == expected
        assert _play(loaded, job, ("w1", "w0"), monkeypatch, device) == expected
        return fresh.universe.metadata.config_hash, expected

    old_hash, before = run_products()
    group = group.rename(group.with_name("z-groups.yaml"))
    job = job.rename(job.with_name("z-job.yaml"))
    new_hash, after = run_products()
    assert old_hash != new_hash
    assert after == before


@pytest.mark.parametrize(
    "reverse, job_ok, bed_ok, subject, payout",
    [
        (False, "true", "true", "Job", 10.0),
        (True, "true", "true", "Bed", 3.0),
        (False, "false", "true", "Bed", 3.0),
        (False, "false", "false", None, 0.0),
    ],
)
def test_compiled_priority_controls_payment_and_authorised_record(tmp_path, reverse, job_ok, bed_ok, subject, payout):
    pack = offer_pack(tmp_path, spatial=False)
    path = pack / "levels" / OFFER_LEVEL / "affordances.yaml"
    with edit(path) as doc:
        job, bed = doc["affordances"]["affordances"]
        job["requires"], bed["requires"] = job_ok, bed_ok
        bed["interactions"]["on_start"] = [{"modify": "money", "value": "money + 3.0"}]
        if reverse:
            doc["affordances"]["affordances"].reverse()
    with edit(path.parent / "drive.yaml") as doc:
        doc["drive"]["extrinsic"][0]["value"] = 'where(completed("Job"), 10.0, where(completed("Bed"), 3.0, 0.0))'

    for declaration in (path, path.with_name("offers.yml")):
        if declaration != path:
            path.rename(declaration)
        fresh = UniverseCompiler().compile(pack, use_cache=False)
        product = CompiledUniverse.from_dict(fresh.to_dict())
        inspect = execution_summary(product, OFFER_LEVEL)
        assert [row["name"] for row in inspect["affordance_order"]] == (["Bed", "Job"] if reverse else ["Job", "Bed"])
        env = create_world_environment(product, level=OFFER_LEVEL, worlds=("active", "other"), device="cpu")
        _, step = start_manual_episode(env)
        assert env.positions.shape == (2, 0)
        interact = env.action_ids["INTERACT"]
        assert env.get_action_masks()[:, interact].all()
        result = step(torch.tensor([interact, env.action_ids["WAIT"]]))
        batch = result.info["interaction"]
        assert batch["entry_tick"] == 0 and batch["actor"] == 0
        assert batch["attempted_action"].tolist() == [interact, env.action_ids["WAIT"]]
        assert interaction_record(batch, 0) == {
            "resolved": subject,
            "completed": subject is not None,
            "elapsed_ticks": int(subject is not None),
            "interrupted": None,
        }
        assert interaction_record(batch, 1) == {"resolved": None, "completed": False, "elapsed_ticks": 0, "interrupted": None}
        assert env.vfs_registry.get("money", reader="engine").tolist() == [payout, 0.0]
        assert result.info["reward_components"]["extrinsic"].tolist() == [payout, 0.0]
        assert result.info["successful_interactions"] == ({0: subject} if subject else {})


def test_interrupted_slot_keeps_its_identity_when_another_offer_takes_over(tmp_path):
    pack = offer_pack(tmp_path, spatial=False)
    path = pack / "levels" / OFFER_LEVEL / "affordances.yaml"
    with edit(path) as doc:
        job, bed = doc["affordances"]["affordances"]
        job.update(interaction_type="multi_tick", duration_ticks=2, requires="tick != 1")
        job["interactions"]["on_completion"] = [{"modify": "money", "value": "money + 1.0"}]
        bed["interactions"]["on_start"] = [{"modify": "money", "value": "money + 3.0"}]
    with edit(path.parent / "drive.yaml") as doc:
        doc["drive"]["extrinsic"][0]["value"] = 'where(interrupted("Job") and completed("Bed"), 5.0, 0.0)'
    product = UniverseCompiler().compile(pack, use_cache=False)
    env = create_world_environment(product, level=OFFER_LEVEL, worlds=("worker",), device="cpu")
    _, step = start_manual_episode(env)
    history = []
    for tick, balance in enumerate((10, 13, 23, 24)):
        result = step(torch.tensor([env.action_ids["INTERACT"]]))
        history.append(result.info["interaction"])
        assert history[-1]["entry_tick"] == tick
        assert env.vfs_registry.get("money", reader="engine").item() == balance
        assert result.info["reward_components"]["extrinsic"].item() == (5.0 if tick == 1 else 0.0)
    # Materialise past decisions after the new job finishes. No lookup of today's offer is needed.
    assert [interaction_record(entry, 0) for entry in history] == [
        {"resolved": "Job", "completed": False, "elapsed_ticks": 1, "interrupted": None},
        {"resolved": "Bed", "completed": True, "elapsed_ticks": 1, "interrupted": "Job"},
        {"resolved": "Job", "completed": False, "elapsed_ticks": 1, "interrupted": None},
        {"resolved": "Job", "completed": True, "elapsed_ticks": 2, "interrupted": None},
    ]
