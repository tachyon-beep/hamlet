"""Ordinary T24 authors, immutable publications and selected run consumers."""

import asyncio
from concurrent.futures import ThreadPoolExecutor

import pytest
import torch
import uvicorn

from tests.test_townlet.integration.test_checkpointing import write_unbound_checkpoint
from tests.test_townlet.regressions.bac.test_exploration_routing import IDS, _pack
from townlet.config.world_roster import WorldRosterDeclaration
from townlet.demo.inference_worker import serve_live_viewer
from townlet.demo.live_inference import LiveInferenceServer
from townlet.demo.run_identity import publish_training_run, read_training_run, run_identity_path, stage_training_run
from townlet.demo.runner import DemoRunner
from townlet.training.checkpoint_utils import load_checkpoint_for_mode, persist_checkpoint_digest
from townlet.training.load_modes import publications, run_directory, select_latest_checkpoint


def train(pack, root, db, *, episodes):
    with DemoRunner(
        config_dir=pack,
        checkpoint_dir=root,
        db_path=db,
        max_episodes=episodes,
        level_name="L0_0_minimal",
    ) as runner:
        capture = runner._capture_native_boundary

        def capture_and_save(**kwargs):
            capture(**kwargs)
            if runner._last_native_checkpoint["episode"] == episodes:
                runner.save_checkpoint()

        runner._capture_native_boundary = capture_and_save
        runner.run()
        return runner


def select(root, db):
    run = read_training_run(db)
    publication = select_latest_checkpoint(root, run_id=run.run_id)
    assert publication is not None
    return publication, run


def test_selected_run_training_restart_publication_and_viewer(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    pack = _pack(tmp_path, "feedforward", "count_based", 0.5, 0.25, adaptive_pressure=False, episodes=2)
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "shared-checkpoints"
    selected_db, other_db = tmp_path / "first/run.db", tmp_path / "second/run.db"
    first = train(pack, root, selected_db, episodes=1)
    selection, selected_run = select(root, selected_db)
    assert selection.sequence == 3 and selection.next_episode == 1
    publications_by_sequence = publications(run_directory(root, selected_run.run_id))
    assert set(publications_by_sequence) == {1, 2, 3}
    reasons = [
        load_checkpoint_for_mode(path, source_run_id=selected_run.run_id, requested_mode="learned_fresh_episode")["checkpoint_boundary"][
            "save_reason"
        ]
        for _, path in sorted(publications_by_sequence.items())
    ]
    assert reasons == ["manual", "periodic", "final"]
    assert first._last_native_checkpoint["checkpoint_boundary"]["checkpoint_sequence"] == 0
    source_files = {path: path.read_bytes() for path in publications_by_sequence.values()}

    other = train(pack, root, other_db, episodes=2)
    foreign, foreign_run = select(root, other_db)
    assert foreign_run.run_id != selected_run.run_id and foreign.next_episode == 2
    assert select_latest_checkpoint(root, run_id=selected_run.run_id) == selection
    with pytest.raises(ValueError, match="another source run"):
        load_checkpoint_for_mode(foreign.path, source_run_id=selected_run.run_id, requested_mode="inference")

    resumed = train(pack, root, selected_db, episodes=2)
    resumed_ref, unchanged = select(root, selected_db)
    assert unchanged == selected_run
    assert resumed_ref.sequence == 6 and resumed_ref.next_episode == resumed.current_episode == other.current_episode == 2
    assert all(path.read_bytes() == data for path, data in source_files.items())
    assert resumed_ref.path.parent != foreign.path.parent

    viewer = LiveInferenceServer(
        checkpoint_dir=root,
        config_dir=pack,
        level_name="L0_0_minimal",
        world_roster=selected_run.world_roster,
        source_run_id=selected_run.run_id,
    )
    viewer._initialize_components()
    assert asyncio.run(viewer._check_and_load_checkpoint())
    assert viewer.current_checkpoint_path == resumed_ref.path and viewer.current_checkpoint_episode == 2
    assert not asyncio.run(viewer._check_and_load_checkpoint())
    asyncio.run(viewer.shutdown())

    selected_paths = []
    real_load = LiveInferenceServer._load_latest_checkpoint

    async def observe_load(server):
        loaded = await real_load(server)
        selected_paths.append(server.current_checkpoint_path)
        return loaded

    async def serve_without_socket(server):
        app = server.config.app
        async with app.router.lifespan_context(app):
            server.started = True

    monkeypatch.setattr(LiveInferenceServer, "_load_latest_checkpoint", observe_load)
    monkeypatch.setattr(uvicorn.Server, "serve", serve_without_socket)
    selected_bytes = run_identity_path(selected_db).read_bytes()
    ready = []
    serve_live_viewer(
        root,
        pack,
        "L0_0_minimal",
        2,
        8766,
        selected_db,
        "127.0.0.1",
        (),
        None,
        "operator",
        None,
        on_ready=lambda port, drain: ready.append(port),
    )
    assert ready == [8766]
    assert selected_paths == [resumed_ref.path]
    assert run_identity_path(selected_db).read_bytes() == selected_bytes

    branch = train(pack, tmp_path / "branch/checkpoints", tmp_path / "branch/run.db", episodes=1)
    branch_ref, branch_run = select(branch.checkpoint_dir, branch.db_path)
    assert branch_run.run_id not in {selected_run.run_id, foreign_run.run_id}
    assert branch_ref.sequence == 3 and branch_ref.next_episode == 1
    assert select(root, selected_db) == (resumed_ref, selected_run)

    damaged = load_checkpoint_for_mode(resumed_ref.path, source_run_id=selected_run.run_id, requested_mode="learned_fresh_episode")
    damaged["native_boundary"]["world_state"]["execution_identity"] = "0" * 64
    unbound = tmp_path / "unbound-invalid-execution"
    write_unbound_checkpoint(resumed, resumed_ref.path, damaged, unbound)
    with DemoRunner(
        config_dir=pack,
        checkpoint_dir=unbound,
        db_path=selected_db,
        max_episodes=2,
        level_name="L0_0_minimal",
    ) as receiver:
        with pytest.raises(ValueError, match="native world execution identity"):
            receiver.run()
        assert receiver.current_episode == 0

    # Use the disposable admitted branch to exercise actual store substitution.
    branch_marker = branch.db_path
    before = branch_marker.read_bytes()
    damaged_branch = torch.load(branch_ref.path, weights_only=False)
    damaged_branch["native_boundary"]["world_state"]["execution_identity"] = "0" * 64
    torch.save(damaged_branch, branch_ref.path)
    persist_checkpoint_digest(branch_ref.path)
    with pytest.raises(ValueError, match="native world execution identity"):
        train(pack, branch.checkpoint_dir, branch.db_path, episodes=1)
    assert branch_marker.read_bytes() == before
    assert select_latest_checkpoint(root, run_id=selected_run.run_id) == resumed_ref
    assert all(path.read_bytes() == data for path, data in source_files.items())


def test_run_admission_is_atomic_and_read_only_for_viewers(tmp_path):
    db = tmp_path / "selected/run.db"
    with pytest.raises(ValueError, match="training run declaration"):
        read_training_run(db)
    assert not db.parent.exists()
    roster = WorldRosterDeclaration(IDS)

    def stage_and_publish(_):
        run = stage_training_run(db, world_roster=roster)
        try:
            publish_training_run(db, run)
        except ValueError as error:  # A racing publisher won; this stage must not overwrite it.
            assert "declaration changed" in str(error)
            return None
        return run

    with ThreadPoolExecutor(max_workers=4) as pool:
        records = [record for record in pool.map(stage_and_publish, range(8)) if record is not None]
    assert records and len({record.run_id for record in records}) == 1
    assert read_training_run(db) == records[0]
    stamp = run_identity_path(db).read_bytes()
    with pytest.raises(ValueError, match="roster"):
        stage_training_run(db, world_roster=WorldRosterDeclaration(tuple(reversed(IDS))))
    assert run_identity_path(db).read_bytes() == stamp
    assert not db.exists()
