"""Current outer checkpoint selection and identity on real learned boundaries."""

from __future__ import annotations

import copy

import pytest
import torch

from townlet.training import checkpoint_utils as ck


def dump_verified(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, path)
    ck.persist_checkpoint_digest(path)


@pytest.fixture(scope="module")
def learned_runs(tmp_path_factory):
    from tests.test_townlet.regressions.bac.test_exploration_routing import _pack, _run

    result = []
    for name in ("selected", "foreign"):
        path = tmp_path_factory.mktemp(name)
        pack = _pack(path, "feedforward", "count_based", 0.5, 0.25, adaptive_pressure=False, episodes=2)
        _run(pack, path, budget=None, episodes=2)
        checkpoints = sorted((path / "checkpoints").rglob("checkpoint_save*.pt"))
        actual = [ck.load_verified_demo_checkpoint(p) for p in checkpoints]
        by_episode = {a["episode"]: a for a in actual}
        assert {1, 2} <= by_episode.keys()
        result.append(by_episode)
    return result


def test_numeric_latest_within_run(learned_runs, tmp_path):
    from townlet.training.load_modes import checkpoint_path, select_latest_checkpoint

    mine, other = learned_runs
    chosen, foreign = mine[1]["run_id"], other[1]["run_id"]
    assert chosen != foreign
    assert any(not torch.equal(a, mine[2]["population_state"]["q_network"][k]) for k, a in mine[1]["population_state"]["q_network"].items())
    expected = {}
    for run, seq, original in [
        (chosen, 99999, mine[1]),
        (chosen, 100000, mine[2]),
        (foreign, 100000, other[1]),
        (foreign, 100001, other[2]),
    ]:
        payload = dict(original)
        ck.stamp_checkpoint_boundary(
            payload,
            run_id=run,
            checkpoint_sequence=seq,
            save_reason="manual",
        )
        dest = checkpoint_path(tmp_path, run_id=run, sequence=seq, next_episode=original["episode"])
        dump_verified(dest, payload)
        expected[run, seq] = dest
    (expected[chosen, 99999].parent / ".checkpoint_save987654_next00002.pt.tmp").touch()
    ref = select_latest_checkpoint(tmp_path, run_id=chosen)
    assert (ref.run_id, ref.sequence, ref.next_episode, ref.path) == (chosen, 100000, 2, expected[chosen, 100000])
    assert select_latest_checkpoint(tmp_path, run_id=foreign).sequence == 100001
    corrupt_name = ref.path.with_name("checkpoint_savebroken.pt")
    corrupt_name.touch()
    with pytest.raises(ValueError, match="filename"):
        select_latest_checkpoint(tmp_path, run_id=chosen)


def test_mode_and_boundary_validate_before_mutation(learned_runs, tmp_path):
    from townlet.training.load_modes import checkpoint_path, select_latest_checkpoint

    mine, foreign = learned_runs
    source = mine[2]
    run = source["run_id"]
    seq = source["checkpoint_boundary"]["checkpoint_sequence"]
    path = checkpoint_path(tmp_path, run_id=run, sequence=seq, next_episode=2)
    dump_verified(path, source)
    for mode in ("inference", "learned_fresh_episode", "cross_universe_transfer"):
        assert ck.load_checkpoint_for_mode(path, source_run_id=run, requested_mode=mode)["episode"] == 2
    for mode in ("auto", "archived_history_fresh_episode", "recorded_full_resume", ("inference", "cross_universe_transfer"), None):
        with pytest.raises(ValueError, match="mode"):
            ck.load_checkpoint_for_mode(path, source_run_id=run, requested_mode=mode)
    with pytest.raises(ValueError, match="run"):
        ck.load_checkpoint_for_mode(path, source_run_id=foreign[2]["run_id"], requested_mode="inference")
    variants = []
    for key, value in (
        ("next_episode", 3),
        ("completed_batch_episodes", True),
        ("last_completed_episode", False),
        ("checkpoint_sequence", 0),
        ("mode", "auto"),
    ):
        variants.append(source | {"checkpoint_boundary": source["checkpoint_boundary"] | {key: value}})
    wrong_world = copy.deepcopy(source["native_boundary"])
    wrong_world["world_state"]["execution_identity"] = "f" * 64
    variants.extend(
        [
            source | {"native_boundary": wrong_world},
            source | {"agent_ids": source["agent_ids"][:-1]},
            source | {"agent_ids": [*source["agent_ids"], "extra"]},
            source | {"version": 10},
            source | {"drive_hash": "broken"},
            source | {"run_id": foreign[2]["run_id"]},
        ]
    )
    for invalid in variants:
        dump_verified(path, invalid)
        for mode in ("inference", "learned_fresh_episode", "cross_universe_transfer"):
            with pytest.raises(ValueError):
                ck.load_checkpoint_for_mode(path, source_run_id=run, requested_mode=mode)
        with pytest.raises(ValueError):
            select_latest_checkpoint(tmp_path, run_id=run)
    dump_verified(path, source)
    assert select_latest_checkpoint(tmp_path, run_id=run).sequence == seq


@pytest.mark.parametrize("size_delta", [-1, 1])
def test_publication_checks_agent_count_before_creating_destination(learned_runs, tmp_path, size_delta):
    checkpoint = dict(learned_runs[0][2])
    run_id = checkpoint["run_id"]
    ck.stamp_checkpoint_boundary(
        checkpoint,
        run_id=run_id,
        checkpoint_sequence=0,
        save_reason="capture",
    )
    destination = tmp_path / "checkpoints"
    agent_ids = checkpoint["agent_ids"]
    malformed = agent_ids[:-1] if size_delta < 0 else [*agent_ids, "extra"]
    with pytest.raises(ValueError, match="agent_ids length mismatch"):
        ck.publish_next_checkpoint(destination, checkpoint | {"agent_ids": malformed}, run_id=run_id, save_reason="manual")
    assert not destination.exists()
    ref = ck.publish_next_checkpoint(destination, checkpoint, run_id=run_id, save_reason="manual")
    assert ref.sequence == 1 and ref.path.is_file()


def test_sequence_and_next_episode_are_visible_and_verified(learned_runs, tmp_path):
    from townlet.training.load_modes import select_latest_checkpoint

    capture = dict(learned_runs[0][2])
    run = capture["run_id"]
    ck.stamp_checkpoint_boundary(capture, run_id=run, checkpoint_sequence=0, save_reason="capture")
    first = ck.publish_next_checkpoint(tmp_path, capture, run_id=run, save_reason="manual")
    assert first.path.name == "checkpoint_save00001_next00002.pt"
    repeat = ck.publish_next_checkpoint(tmp_path, capture, run_id=run, save_reason="manual")
    assert repeat.path.name == "checkpoint_save00002_next00002.pt"

    wrong_episode = repeat.path.with_name("checkpoint_save00002_next00003.pt")
    repeat.path.rename(wrong_episode)
    repeat.path.with_suffix(".pt.sha256").rename(wrong_episode.with_suffix(".pt.sha256"))
    for mode in ("learned_fresh_episode", "inference", "cross_universe_transfer"):
        with pytest.raises(ValueError, match="filename.*episode"):
            ck.load_checkpoint_for_mode(wrong_episode, source_run_id=run, requested_mode=mode)
    with pytest.raises(ValueError, match="filename.*episode"):
        select_latest_checkpoint(tmp_path, run_id=run)
    first.path.with_name("checkpoint_save00002_next00004.pt").touch()
    with pytest.raises(ValueError, match="ambiguous checkpoint sequence"):
        select_latest_checkpoint(tmp_path, run_id=run)


def test_interrupted_publication_reserves_its_sequence_for_the_same_boundary(learned_runs, tmp_path, monkeypatch):
    from townlet.training.load_modes import checkpoint_path, select_latest_checkpoint

    first, later = (dict(learned_runs[0][episode]) for episode in (1, 2))
    run = first["run_id"]
    for capture in (first, later):
        ck.stamp_checkpoint_boundary(capture, run_id=run, checkpoint_sequence=0, save_reason="capture")
    dest = checkpoint_path(tmp_path, run_id=run, sequence=1, next_episode=1)
    digest = dest.with_suffix(".pt.sha256")

    def interrupt(source, target):
        assert target == dest and digest.is_file()
        raise OSError("interrupted after publishing digest")

    with monkeypatch.context() as patch:
        patch.setattr(ck.os, "link", interrupt)
        with pytest.raises(OSError, match="interrupted after publishing digest"):
            ck.publish_next_checkpoint(tmp_path, first, run_id=run, save_reason="manual")
    original = digest.read_bytes()
    assert select_latest_checkpoint(tmp_path, run_id=run) is None

    with pytest.raises(ValueError, match="digest.*checkpoint_save00001_next00001"):
        ck.publish_next_checkpoint(tmp_path, later, run_id=run, save_reason="manual")
    assert digest.read_bytes() == original
    assert ck.plan_checkpoint_cleanup(dest.parent, sequence=0, rewind=False) == ((digest,), ())
    assert select_latest_checkpoint(tmp_path, run_id=run) is None

    retried = ck.publish_next_checkpoint(tmp_path, first, run_id=run, save_reason="manual")
    assert retried.path == dest and select_latest_checkpoint(tmp_path, run_id=run) == retried
    assert ck.plan_checkpoint_cleanup(dest.parent, sequence=1, rewind=False) == ((), ())
    following = ck.publish_next_checkpoint(tmp_path, later, run_id=run, save_reason="manual")
    assert (following.sequence, following.next_episode) == (2, 2)


def test_legacy_names_fail_before_selection_or_publication(learned_runs, tmp_path):
    from townlet.training.load_modes import run_directory, select_latest_checkpoint

    capture = dict(learned_runs[0][1])
    run = capture["run_id"]
    old = run_directory(tmp_path, run) / "checkpoint_ep00001.pt"
    dump_verified(old, capture)
    with pytest.raises(ValueError, match="retrain"):
        select_latest_checkpoint(tmp_path, run_id=run)
    with pytest.raises(ValueError, match="retrain"):
        ck.load_verified_demo_checkpoint(old)
    for mode in ("learned_fresh_episode", "inference", "cross_universe_transfer"):
        with pytest.raises(ValueError, match="retrain"):
            ck.load_checkpoint_for_mode(old, source_run_id=run, requested_mode=mode)
    ck.stamp_checkpoint_boundary(capture, run_id=run, checkpoint_sequence=0, save_reason="capture")
    with pytest.raises(ValueError, match="retrain"):
        ck.publish_next_checkpoint(tmp_path, capture, run_id=run, save_reason="manual")
    assert old.is_file() and not list(old.parent.glob("checkpoint_save*.pt"))


@pytest.mark.parametrize(
    "name",
    [
        "checkpoint_save00000_next00001.pt",
        "checkpoint_save00001_next-1.pt",
        "checkpoint_save00001_next1.pt",
        "checkpoint_save000001_next00001.pt",
        "checkpoint_save00001_next000001.pt",
        "checkpoint_save00001_next0000٣.pt",
    ],
)
def test_malformed_checkpoint_names_are_not_discoverable(tmp_path, name):
    from townlet.training.load_modes import publications

    (tmp_path / name).touch()
    with pytest.raises(ValueError, match="filename"):
        publications(tmp_path)


def test_rewind_rejects_an_episode_mismatch_between_payload_and_sidecar(tmp_path):
    (tmp_path / "checkpoint_save00002_next00014.pt").touch()
    (tmp_path / "checkpoint_save00002_next00015.pt.sha256").touch()
    with pytest.raises(ValueError, match="sidecar"):
        ck.plan_checkpoint_cleanup(tmp_path, sequence=1, rewind=True)


@pytest.mark.parametrize("sequence", [True, 1.0, "1", 0, -1])
def test_rewind_rejects_invalid_sequences_before_reading_the_store(tmp_path, sequence):
    from townlet.training.load_modes import select_rewind_checkpoint

    with pytest.raises(ValueError, match="positive checkpoint sequence"):
        select_rewind_checkpoint(tmp_path, run_id="run", sequence=sequence)
