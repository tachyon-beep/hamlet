"""Guard the A44 reset probes against ambiguous or destructive evidence collection."""

from __future__ import annotations

import json
import subprocess
import sys
from argparse import Namespace

import pytest
import torch


def test_census_uses_private_temporary_copy_even_when_the_old_destination_is_occupied(tmp_path, monkeypatch):
    from scripts.a44_encoder_join import pack_census

    occupied = tmp_path / "items_smoke_arena_39"
    occupied.mkdir()
    sentinel = occupied / "keep"
    sentinel.write_text("unrelated")
    # Keep this test independent of the evolving fixture format.
    monkeypatch.setattr(pack_census, "compile_pack", lambda path: path)
    monkeypatch.setattr(pack_census, "row_counts", lambda path: {"name": path.name})
    pack_census.part_2(tmp_path)
    assert sentinel.read_text() == "unrelated"
    assert list(tmp_path.iterdir()) == [occupied]


def test_result_keys_include_optimizer_and_requested_split_and_never_replace_a_file(tmp_path):
    from scripts.a44_encoder_join.artifacts import run_and_record

    settings = Namespace(out=tmp_path, runs="results", steps=2, seed=4, schedule="linear", lr=0.003, n_train=5000)

    def fit(args):
        return {"n_train": args.n_train - 2, "n_test": 300}

    run_and_record(settings, "types_onehot", fit)
    settings.lr = 0.002
    run_and_record(settings, "types_onehot", fit)
    settings.n_train = 5001
    run_and_record(settings, "types_onehot", fit)
    files = sorted((tmp_path / "results").glob("*.json"))
    assert len(files) == 3
    rows = [json.loads(path.read_text()) for path in files]
    assert {row["requested_n_train"] for row in rows} == {5000, 5001}
    assert all(row["n_train"] == row["requested_n_train"] - 2 for row in rows)
    with pytest.raises(FileExistsError):
        run_and_record(settings, "types_onehot", lambda args: pytest.fail("retrained a completed job"))


@pytest.mark.parametrize(
    ("name", "bad_value"),
    [
        ("runs", "../outside"),
        ("runs", "/absolute"),
        ("n_train", 1),
        ("seed", -1),
        ("steps", 0),
        ("lr", float("nan")),
        ("lr", 0.0),
    ],
)
def test_invalid_jobs_fail_before_fitting(tmp_path, name, bad_value):
    from scripts.a44_encoder_join.artifacts import run_and_record

    settings = Namespace(out=tmp_path, runs="results", steps=2, seed=4, schedule="linear", lr=0.003, n_train=5000)
    setattr(settings, name, bad_value)
    with pytest.raises(ValueError):
        run_and_record(settings, "types_onehot", lambda args: pytest.fail("unexpected fit"))


def test_groups_do_not_average_different_splits_or_double_count_a_seed(tmp_path):
    from scripts.a44_encoder_join.artifacts import grouped_results

    base = {
        "probe": "flat_types",
        "arm": "onehot",
        "n_train": 42,
        "n_test": 19,
        "requested_n_train": 44,
        "seed": 0,
        "steps": 20,
        "lr": 0.002,
        "schedule": "linear",
        "input_dim": 500,
        "batch": 64,
    }
    (tmp_path / "a.json").write_text(json.dumps(base))
    (tmp_path / "b.json").write_text(json.dumps(dict(base, requested_n_train=45)))
    assert len(grouped_results([tmp_path], ("probe", "arm"))) == 2
    (tmp_path / "c.json").write_text(json.dumps(base))
    with pytest.raises(ValueError, match="duplicate"):
        grouped_results([tmp_path], ("probe", "arm"))


def _shard(root, start, *, count=3, beta=0, width=11):
    root.mkdir(exist_ok=True)
    data = {
        "obs_af": torch.arange(start * width, (start + count) * width, dtype=torch.float32).view(count, width),
        "sign_af": torch.ones(count, 13),
        "obs_bf": torch.ones(beta, width) if beta else torch.zeros(0),
        "sign_bf": torch.ones(beta, 13) if beta else torch.zeros(0),
    }
    torch.save(data, root / f"none_{start:06d}.pt")


def test_merge_checks_numeric_ranges_supports_no_beta_and_protects_earlier_results(tmp_path):
    from scripts.a44_encoder_join.merge_shards import merge

    _shard(tmp_path / "shards", 3)
    _shard(tmp_path / "shards", 0)
    merge(tmp_path, "none", 2)
    data = torch.load(tmp_path / "data_none.pt", weights_only=True)
    assert torch.equal(data["obs_af"], torch.arange(66, dtype=torch.float32).view(6, 11))
    assert data["obs_bf"].numel() == data["sign_bf"].numel() == 0
    with pytest.raises(FileExistsError):
        merge(tmp_path, "none", 2)


@pytest.mark.parametrize(("start", "width", "beta"), [(2, 11, 0), (4, 11, 0), (3, 13, 0), (3, 11, 1)])
def test_merge_rejects_gaps_overlap_width_mismatch_or_missing_beta_prefix(tmp_path, start, width, beta):
    from scripts.a44_encoder_join.merge_shards import merge

    _shard(tmp_path / "shards", 0)
    _shard(tmp_path / "shards", start, width=width, beta=beta)
    with pytest.raises(ValueError):
        merge(tmp_path, "none", 2)
    assert not (tmp_path / "data_none.pt").exists()


def test_shift_moves_the_same_shuffled_members_and_preserves_their_state_labels():
    # The historical controls alter process-wide logging and thread settings on import.
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
from types import SimpleNamespace

import torch
from scripts.item_identity_135.binding_train import paired_regimes
from scripts.item_identity_135.state_common import state_label

layout = SimpleNamespace(item=(0,117,9), ve=(117,156,3,13), blocks=[list(range(13))])
obs = torch.zeros(16,156)
mark = torch.zeros(16,13)
mark[:,:4]=torch.arange(1,5)
items = obs[:,:117].view(16,13,9)
items[:,:4,0]=1
items[:,:,1]=mark/4
members = obs[:,117:].view(16,13,3)
members[:,:4,0]=1
members[:,:,1]=mark/8
(_, a, ma),(_, b, mb) = paired_regimes(obs,mark,layout,torch.Generator().manual_seed(4242))
assert not torch.equal(mark,ma)
assert torch.equal(ma.roll(5,1),mb)
assert torch.equal(a[:,117:].view(16,13,3).roll(5,1),b[:,117:].view(16,13,3))
assert torch.equal(state_label(a,layout),state_label(b,layout))
""",
        ],
        check=True,
    )


@pytest.mark.parametrize("fault", ["empty-test", "missing-row", "non-finite", "bad-mark"])
def test_training_input_rejected_before_split(tmp_path, fault):
    from scripts.a44_encoder_join.artifacts import load_reset

    obs = torch.zeros(10, 45)
    signs = torch.zeros(10, 13)
    signs[:, :2] = 1
    if fault == "missing-row":
        signs = signs[:-1]
    elif fault == "non-finite":
        obs[8, 12] = float("nan")
    elif fault == "bad-mark":
        signs[0, 3] = 2
    file = tmp_path / "test.pt"
    torch.save({"obs_af": obs, "sign_af": signs}, file)
    with pytest.raises(ValueError):
        load_reset(file, 10 if fault == "empty-test" else 5)
