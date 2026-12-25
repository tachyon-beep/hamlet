"""Policy transfer through the training command, including the published receiving boundary."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic, set_transfer_curiosity
from tests.test_townlet.helpers.config_builder import mutate_level_documents
from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.run_identity import read_training_run
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import load_checkpoint_for_mode

ROOT = Path(__file__).resolve().parents[4]
LEVEL = "L0_transfer"
PACK = ROOT / "configs/test/token_transfer_a"


@pytest.fixture(scope="module")
def donor(tmp_path_factory):
    root = tmp_path_factory.mktemp("source")
    with DemoRunner(PACK, root / "metrics.db", root / "checkpoints", level_name=LEVEL, max_environment_steps=16) as runner:
        runner.run()
    # Stop after real updates, before the first target sync. The untouched target
    # gives us a control for what the same seed would produce without transfer.
    assert runner.population.clock_ledger.optimizer_updates > 0
    assert not torch.equal(runner.population.q_network.q_head[-1].bias, runner.population.target_network.q_head[-1].bias)
    (checkpoint,) = (root / "checkpoints").rglob("*.pt")
    return checkpoint, runner


def _options(checkpoint, database, parameters, state):
    return {
        "--transfer-checkpoint": str(checkpoint),
        "--source-db": str(database),
        "--source-config": str(PACK),
        "--source-level": LEVEL,
        "--parameter-policy": parameters,
        "--state-policy": state,
    }


def _command(pack, output, options, episodes, *, level=LEVEL):
    return [
        str(ROOT / "scripts/run_demo.py"),
        "--config",
        str(pack),
        "--level",
        level,
        "--inference-port",
        "0",
        "--episodes",
        str(episodes),
        "--checkpoint-dir",
        str(output / "checkpoints"),
        "--metrics-db",
        str(output / "metrics.db"),
        *(item for pair in options.items() for item in pair),
    ]


def _run(pack, output, options, episodes, *, level=LEVEL):
    return subprocess.run(
        [sys.executable, *_command(pack, output, options, episodes, level=level)],
        cwd=output.parent,
        env={**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=90,
    )


@pytest.mark.parametrize(
    ("pack_name", "parameters", "state", "episodes"),
    [
        ("token_transfer_a", "strict_complete", "fresh_target", 0),
        ("token_transfer_c", "partial", "retain_compatible", 1),
    ],
)
def test_transfer_installs_donor_weights_before_the_first_checkpoint(donor, tmp_path, pack_name, parameters, state, episodes):
    checkpoint, source = donor
    pack = copytree(PACK.with_name(pack_name), tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    receiving_level = "L1_receiver"
    (pack / "levels" / LEVEL).rename(pack / "levels" / receiving_level)
    # Two ticks can train over the declared ten episodes, while the first
    # episode alone cannot change the installed weights.
    settings = pack / "levels" / receiving_level / "level.yaml"
    document = yaml.safe_load(settings.read_text())
    document["level"]["episode"]["time_limit"] = 2
    settings.write_text(yaml.safe_dump(document))
    output = tmp_path / "receiver"
    result = _run(pack, output, _options(checkpoint, source.db_path, parameters, state), episodes, level=receiving_level)
    assert result.returncode == 0, result.stderr
    (line,) = [line for line in result.stderr.splitlines() if "Transfer report: " in line]
    saved_report = Path(line.split("Transfer report: ", 1)[1])
    assert saved_report == output / "metrics.db.transfer.json"
    report = json.loads(saved_report.read_text())["report"]
    source_id = read_training_run(source.db_path).run_id
    assert report["provenance"]["run_id"] == source_id
    assert report["provenance"]["path"] == str(checkpoint)
    assert report["source"]["level"] == LEVEL and report["target"]["level"] == receiving_level
    assert report["parameter_policy"] == parameters and report["state_policy"] == state
    assert {head["disposition"] for head in report["heads"]} == {"matched"}
    decisions = {item["owner"]: item["disposition"] for item in report["state"]}
    assert decisions["optimizer_and_scheduler"] == ("reset" if state == "fresh_target" else "retained")
    assert report["parameters"]["dropped_types"] == (["structure"] if parameters == "partial" else [])
    log = (output / "training.log").read_text()
    changes = report["meaning_changes"]
    assert f"Transfer report: {saved_report}\n{len(changes)} declared meaning" in log
    # The list stops at twenty and says where the rest is.
    assert ("timing.episode.time_limit: 100 -> 2" in log) == (len(changes) <= 20)
    assert (f"  and {len(changes) - 20} more, all listed under meaning_changes in {saved_report}" in log) == (len(changes) > 20)
    assert '"meaning_changes"' not in log, "the whole report belongs in its file"

    receiver_id = read_training_run(output / "metrics.db").run_id
    assert receiver_id != source_id
    expected = dict(source.population.q_network.named_parameters())
    assert "q_head.3.bias" in report["parameters"]["loaded_parameters"]
    checkpoints = sorted((output / "checkpoints").rglob("*.pt"))
    assert len(checkpoints) == episodes + 1
    for completed, published in enumerate(checkpoints):
        saved = load_checkpoint_for_mode(published, source_run_id=receiver_id, requested_mode="learned_fresh_episode")
        population = saved["population_state"]
        assert population["clock_ledger"]["completed_batch_episodes"] == completed
        assert population["clock_ledger"]["optimizer_updates"] == 0
        for key in report["parameters"]["loaded_parameters"]:
            for network in ("q_network", "target_network"):
                assert torch.equal(population[network][key], expected[key].detach()), key


def test_failure_during_first_episode_resumes_from_transferred_weights(donor, tmp_path, monkeypatch):
    checkpoint, source = donor
    transfer = PolicyTransfer(checkpoint, source.db_path, PACK, LEVEL, "strict_complete", "fresh_target")
    db, store = tmp_path / "metrics.db", tmp_path / "checkpoints"

    def interrupt(*args, **kwargs):
        raise RuntimeError("interrupted first step")

    with monkeypatch.context() as fault:
        fault.setattr(VectorizedPopulation, "step_population", interrupt)
        with DemoRunner(PACK, db, store, level_name=LEVEL, transfer=transfer) as receiver:
            with pytest.raises(RuntimeError, match="interrupted first step"):
                receiver.run()

    with DemoRunner(PACK, db, store, level_name=LEVEL, max_environment_steps=1) as resumed:
        resumed.run()
    assert resumed.population.clock_ledger.optimizer_updates == 0
    assert torch.equal(resumed.population.q_network.q_head[-1].bias, source.population.q_network.q_head[-1].bias)


@pytest.mark.parametrize("policy", ["partial", "strict_complete"])
@pytest.mark.parametrize(
    "change", [{"when": "energy > 0.5"}, {"commands": [{"modify": "energy", "value": "0.0"}]}], ids=["when", "command"]
)
def test_transfer_refuses_changed_custom_action_before_creating_run(donor, tmp_path, policy, change):
    checkpoint, source = donor
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "actions.yaml"
    document = yaml.safe_load(path.read_text())
    (wait,) = document["actions"]["custom_actions"]
    wait.update(change)
    path.write_text(yaml.safe_dump(document))
    output = tmp_path / "receiver"
    result = _run(pack, output, _options(checkpoint, source.db_path, policy, "fresh_target"), 0)
    assert result.returncode == 1 and "action_mismatch" in result.stderr, result.stderr
    assert "Transfer report: " not in result.stderr
    assert not output.exists()


@pytest.mark.parametrize("policy", ["partial", "strict_complete"])
def test_transfer_refuses_a_changed_move_and_says_what_changed(donor, tmp_path, policy):
    checkpoint, source = donor
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    path = pack / "functions.yaml"
    path.write_text(path.read_text().replace('{return: "move"}', '{return: "2.0 * move"}'))
    output = tmp_path / "receiver"
    result = _run(pack, output, _options(checkpoint, source.db_path, policy, "fresh_target"), 0)
    assert result.returncode == 1 and "action_mismatch (LEFT -> LEFT)" in result.stderr, result.stderr
    assert 'movement.LEFT.move: ["return = $0"] -> ["$1 = 2.0 * $0", "return = $1"]' in result.stderr
    assert not output.exists()


def test_partial_transfer_refuses_incompatible_reward_before_creating_run(donor, tmp_path):
    checkpoint, source = donor
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    drive = pack / "levels" / LEVEL / "drive.yaml"
    document = yaml.safe_load(drive.read_text())
    document["drive"]["extrinsic"][0]["value"] = "0.02"
    drive.write_text(yaml.safe_dump(document))
    output = tmp_path / "receiver"
    result = _run(pack, output, _options(checkpoint, source.db_path, "partial", "fresh_target"), 1)
    assert result.returncode == 1 and "reward_mismatch" in result.stderr, result.stderr
    assert "Transfer report: " not in result.stderr
    assert not output.exists()


def test_transfer_cannot_resume_existing_run(donor, tmp_path):
    checkpoint, source = donor
    output = tmp_path / "existing"
    with DemoRunner(PACK, output / "metrics.db", output / "checkpoints", level_name=LEVEL, max_episodes=0) as existing:
        existing.run()

    def contents():
        return {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}

    before = contents()
    result = _run(PACK, output, _options(checkpoint, source.db_path, "strict_complete", "fresh_target"), 1)
    assert result.returncode == 1 and "new training run" in result.stderr, result.stderr
    assert contents() == before


@pytest.mark.parametrize(
    "missing", ["--transfer-checkpoint", "--source-db", "--source-config", "--source-level", "--parameter-policy", "--state-policy"]
)
def test_transfer_requires_every_source_and_policy_option(tmp_path, monkeypatch, capsys, missing):
    from scripts import run_demo

    options = _options("donor.pt", "source.db", "strict_complete", "fresh_target")
    del options[missing]
    monkeypatch.setattr(sys, "argv", _command(PACK, tmp_path, options, 1))
    with pytest.raises(SystemExit) as error:
        run_demo.parse_args()
    assert error.value.code == 2 and missing in capsys.readouterr().err.split("error: ")[-1]


def test_transfer_cannot_rewind(tmp_path, monkeypatch, capsys):
    from scripts import run_demo

    options = _options("donor.pt", "source.db", "strict_complete", "fresh_target")
    monkeypatch.setattr(sys, "argv", [*_command(PACK, tmp_path, options, 1), "--rewind-to-sequence", "1"])
    with pytest.raises(SystemExit) as error:
        run_demo.parse_args()
    assert error.value.code == 2 and "--rewind-to-sequence" in capsys.readouterr().err.split("error: ")[-1]


@pytest.mark.parametrize(("fault", "episodes"), [("admitted", 1), ("declaration", 1), ("link", 1), ("link", 0), ("frontier", 1)])
def test_startup_fault_never_substitutes_seeded_weights(donor, tmp_path, monkeypatch, fault, episodes):
    checkpoint, source = donor
    db, store = tmp_path / "metrics.db", tmp_path / "checkpoints"
    transfer = PolicyTransfer(checkpoint, source.db_path, PACK, LEVEL, "strict_complete", "fresh_target")

    def fail(*args, **kwargs):
        raise OSError("publication fault")

    link = os.link

    def fail_payload(src, dst, *args, **kwargs):
        if (fault == "declaration" and Path(dst).name == "metrics.db.run.json") or Path(dst).suffix == ".pt":
            fail()
        return link(src, dst, *args, **kwargs)

    with DemoRunner(PACK, db, store, level_name=LEVEL, transfer=transfer, max_episodes=episodes) as receiver:
        with monkeypatch.context() as patch:
            if fault == "admitted":
                receiver.on_outputs_admitted = fail
            elif fault in ("declaration", "link"):
                patch.setattr(os, "link", fail_payload)
            else:
                from townlet.demo.database import DemoDatabase

                patch.setattr(DemoDatabase, "set_checkpoint_frontier", fail)
            with pytest.raises(OSError, match="publication fault"):
                receiver.run()

    if fault == "declaration":
        assert not (tmp_path / "metrics.db.run.json").exists()
        assert not db.exists()
    if fault == "frontier":
        # The initial checkpoint is already linked. Resume it even if the DB lags.
        with DemoRunner(PACK, db, store, level_name=LEVEL, max_environment_steps=1) as retry:
            retry.run()
        assert torch.equal(retry.population.q_network.q_head[-1].bias, source.population.q_network.q_head[-1].bias)
    else:
        assert not list(store.rglob("*.pt"))
        for selected in (store, tmp_path / "other-store"):
            with DemoRunner(PACK, db, selected, level_name=LEVEL, max_environment_steps=1) as retry:
                with pytest.raises(ValueError, match="transfer.*checkpoint"):
                    retry.run()
        assert not list(tmp_path.rglob("*.pt"))
    receipt = json.loads((tmp_path / "metrics.db.transfer.json").read_text())
    assert receipt["report"]["provenance"]["run_id"] == read_training_run(source.db_path).run_id
    if fault != "declaration":
        assert receipt["run_id"] == read_training_run(db).run_id


def test_negative_episode_count_cannot_create_a_receiver(donor, tmp_path):
    checkpoint, source = donor
    dest = tmp_path / "target"
    result = _run(PACK, dest, _options(checkpoint, source.db_path, "strict_complete", "fresh_target"), -1)
    assert result.returncode == 2 and "--episodes" in result.stderr
    assert not dest.exists()
    with pytest.raises(ValueError, match="max_episodes"):
        DemoRunner(PACK, dest / "metrics.db", dest / "store", level_name=LEVEL, max_episodes=-1)


@pytest.mark.parametrize("strategy", ["adaptive_rnd", "rnd", "icm"])
def test_shared_transfer_resumes_after_initial_publication(tmp_path, strategy):
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))

    def configure(data):
        data["learner"]["intrinsic"] = declare_intrinsic(strategy, scope="shared").model_dump()

    if strategy == "adaptive_rnd":
        set_transfer_curiosity(pack / "levels" / LEVEL, "shared")
    else:
        mutate_level_documents(pack / "levels" / LEVEL, configure)

    def train(name, transfer=None, episodes=1):
        folder = tmp_path / name
        with DemoRunner(
            pack,
            folder / "metrics.db",
            folder / "checkpoints",
            level_name=LEVEL,
            max_episodes=episodes,
            max_environment_steps=16 if episodes else None,
            transfer=transfer,
        ) as runner:
            runner.run()
        return runner

    source = train("source")
    (checkpoint,) = source.checkpoint_dir.rglob("*.pt")
    transfer = PolicyTransfer(checkpoint, source.db_path, pack, LEVEL, "strict_complete", "fresh_target")
    direct = train("direct", transfer)
    train("split", transfer, episodes=0)
    resumed = train("split")
    assert resumed.population.clock_ledger.optimizer_updates > 0

    def publication(run, index):
        file = sorted(run.checkpoint_dir.rglob("*.pt"))[index]
        return load_checkpoint_for_mode(file, source_run_id=read_training_run(run.db_path).run_id, requested_mode="learned_fresh_episode")

    for index in (0, 1):
        expected, actual = publication(direct, index), publication(resumed, index)
        reset = actual["population_state"]["exploration_state"]["bank"]["learning_reset_origin"]
        assert reset["optimizer_origins"] == {None: 0}
        for owner in ("native_boundary", "population_state", "curriculum_state", "vfs_persistent_state", "vfs_random_state"):
            assert VectorizedPopulation._same_replay_state(actual[owner], expected[owner]), owner


def test_stop_during_admission_publishes_only_one_initial_checkpoint(donor, tmp_path):
    checkpoint, source = donor
    transfer = PolicyTransfer(checkpoint, source.db_path, PACK, LEVEL, "strict_complete", "fresh_target")
    with DemoRunner(PACK, tmp_path / "metrics.db", tmp_path / "store", level_name=LEVEL, max_episodes=1, transfer=transfer) as runner:
        runner.on_outputs_admitted = lambda: signal.raise_signal(signal.SIGTERM)
        runner.run()
    (published,) = runner.checkpoint_dir.rglob("*.pt")
    initial = load_checkpoint_for_mode(
        published, source_run_id=read_training_run(runner.db_path).run_id, requested_mode="learned_fresh_episode"
    )
    assert initial["native_boundary"]["kind"] == "INITIAL"


@pytest.mark.parametrize(
    ("change", "expected", "announced"),
    [
        ("same", [], ["No declared meaning changed between the donor and the recipient."]),
        (
            "scale",
            [{"field": "observations.agent.energy.normalization.max", "change": "changed", "before": 1.0, "after": 2.0}],
            [
                "1 declared meaning changed between the donor and the recipient:",
                "  observations.agent.energy.normalization.max: 1.0 -> 2.0",
            ],
        ),
        (
            "discount",
            [{"field": "learner.algorithm.gamma", "change": "changed", "before": 0.99, "after": 0.0}],
            ["1 declared meaning changed between the donor and the recipient:", "  learner.algorithm.gamma: 0.99 -> 0.0"],
        ),
    ],
)
def test_transfer_discloses_changes_and_starts_trainable_independent_history(donor, tmp_path, change, expected, announced, caplog):
    checkpoint, source = donor
    before = checkpoint.read_bytes()
    source_parameters = {name: tensor.detach().clone() for name, tensor in source.population.q_network.named_parameters()}
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    if change == "scale":
        path = pack / "groups.yaml"
        data = yaml.safe_load(path.read_text())
        data["groups"]["groups"][0]["members"][0]["normalization"]["max"] = 2.0
        path.write_text(yaml.safe_dump(data))
    if change == "discount":
        path = pack / "levels" / LEVEL / "learner.yaml"
        data = yaml.safe_load(path.read_text())
        data["learner"]["algorithm"]["gamma"] = 0.0
        path.write_text(yaml.safe_dump(data))
    transfer = PolicyTransfer(checkpoint, source.db_path, PACK, LEVEL, "strict_complete", "fresh_target")

    def run(name, n, install):
        folder = tmp_path / name
        with DemoRunner(
            pack, folder / "metrics.db", folder / "models", level_name=LEVEL, max_episodes=n, transfer=transfer if install else None
        ) as r:
            r.run()
        state = load_checkpoint_for_mode(
            Path(r.result.checkpoint["path"]), source_run_id=r.training_run.run_id, requested_mode="learned_fresh_episode"
        )
        return state

    caplog.set_level("INFO", logger="townlet.population.vectorized")
    initial = run("split", 0, True)
    plans = [entry.getMessage() for entry in caplog.records if entry.getMessage().startswith("Transfer plan before installation: ")]
    assert plans == ["Transfer plan before installation: " + "\n".join(announced)]
    record = json.loads((tmp_path / "split" / "metrics.db.transfer.json").read_text())
    assert record["schema"] == "policy-transfer-v3"
    report = record["report"]
    assert report["meaning_changes"] == expected
    assert set(report["parameters"]["loaded_parameters"]) == set(source_parameters)
    clocks = initial["population_state"]["clock_ledger"]
    assert clocks["optimizer_updates"] == clocks["vector_ticks"] == clocks["eligible_transitions"] == 0
    for key in ("q_network", "target_network"):
        assert all(torch.equal(initial["population_state"][key][name], tensor) for name, tensor in source_parameters.items())
    resumed = run("split", 1, False)
    direct = run("direct", 1, True)
    assert resumed["population_state"]["clock_ledger"]["optimizer_updates"] > 0
    assert all(not torch.equal(resumed["population_state"]["q_network"][name], tensor) for name, tensor in source_parameters.items())
    for owner in ("native_boundary", "population_state", "curriculum_state", "vfs_persistent_state", "vfs_random_state"):
        assert VectorizedPopulation._same_replay_state(resumed[owner], direct[owner]), owner
    assert checkpoint.read_bytes() == before
    assert all(torch.equal(source.population.q_network.state_dict()[name], tensor) for name, tensor in source_parameters.items())


@pytest.mark.parametrize("defect", ["old", "mismatch", "wrong_destination", "absent"])
def test_changed_transfer_receipt_is_refused_before_resume(donor, tmp_path, defect):
    from townlet.config.world_roster import canonical_hash

    checkpoint, source = donor
    transfer = PolicyTransfer(checkpoint, source.db_path, PACK, LEVEL, "strict_complete", "fresh_target")
    db, store = tmp_path / "metrics.db", tmp_path / "models"
    with DemoRunner(PACK, db, store, level_name=LEVEL, transfer=transfer, max_episodes=0) as runner:
        runner.run()
    report = tmp_path / "metrics.db.transfer.json"
    record = json.loads(report.read_bytes())
    if defect == "old":
        record["schema"] = "policy-transfer-v1"
    elif defect == "mismatch":
        record["report"]["source"]["meanings"] = []
    elif defect == "wrong_destination":
        record["report"]["target"]["meanings"] = []
        record["report_hash"] = canonical_hash(record["report"])
    report.write_text(json.dumps(record))
    if defect == "absent":
        report.rename(tmp_path / "mislaid.json")
        # A standalone evaluation only needs the checkpoint publication and own experiment.
        from townlet.demo.policy_evaluation import evaluate_policy

        observation = evaluate_policy(config=PACK, level=LEVEL, checkpoint=Path(runner.result.checkpoint["path"]), episodes=1, overrides={})
        assert observation["policy"]["checkpoint"]["transfer_report_digest"] == record["report_hash"]

    def contents():
        return {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file() and not path.name.endswith(".lock")}

    before = contents()
    with DemoRunner(PACK, db, store, level_name=LEVEL, max_episodes=1) as resumed:
        with pytest.raises(ValueError, match="transfer report"):
            resumed.run()
    assert contents() == before
