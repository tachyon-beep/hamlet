"""The #135 audit and A44 probes must agree on one checked, immutable shard format."""

import pytest
import torch


def _write(path, values):
    (path / "shards").mkdir(exist_ok=True)
    torch.save(dict(zip(("obs_af", "sign_af", "obs_bf", "sign_bf"), values, strict=True)), path / "shards/none_000000.pt")


def test_three_mode_audit_checks_all_destinations_before_writing_anything(tmp_path):
    from scripts.item_identity_135.binding_verify import verify_all

    previous = tmp_path / "data_different.pt"
    previous.write_bytes(b"already measured")
    with pytest.raises(FileExistsError):
        verify_all(tmp_path, 2, 1)
    assert previous.read_bytes() == b"already measured"
    assert not (tmp_path / "data_none.pt").exists()


def test_audit_requires_the_expected_contiguous_shards_and_nonempty_test_split(tmp_path):
    from scripts.item_identity_135.binding_verify import verify_mode

    _write(tmp_path, (torch.zeros(4, 10), torch.ones(4, 13), torch.zeros(0), torch.zeros(0)))
    with pytest.raises(ValueError, match="expected 2 shards"):
        verify_mode("none", tmp_path, 2, 2)
    with pytest.raises(ValueError, match="training split"):
        verify_mode("none", tmp_path, 4, 1)
    (tmp_path / "shards/none_000000.pt").rename(tmp_path / "shards/none_000001.pt")
    with pytest.raises(ValueError, match="expected world 0"):
        verify_mode("none", tmp_path, 2, 1)
    assert not (tmp_path / "data_none.pt").exists()


def test_three_mode_audit_rejects_unpaired_markers_before_publishing(tmp_path, monkeypatch):
    from scripts.item_identity_135 import binding_verify

    def example(mode, out, n_train, expected):
        marker = -1 if mode == "different" else 1
        return {"sign_af": torch.tensor([[marker]]), "sign_bf": torch.zeros(0)}

    monkeypatch.setattr(binding_verify, "verify_mode", example)
    with pytest.raises(ValueError, match="exposure modes"):
        binding_verify.verify_all(tmp_path, 2, 1)
    assert not list(tmp_path.glob("data_*.pt"))


def test_audit_compares_real_beta_pairs_and_accepts_an_empty_verification_prefix(tmp_path):
    from scripts.item_identity_135.binding_generate import work
    from scripts.item_identity_135.binding_verify import verify_mode

    values = work("none", 0, 4, 2, tmp_path)
    _write(tmp_path, values)
    verified = verify_mode("none", tmp_path, 2, 1)
    for field, value in zip(("obs_af", "sign_af", "obs_bf", "sign_bf"), values, strict=True):
        assert torch.equal(verified[field], value)

    values[2][1, 0] += 1
    _write(tmp_path, values)
    with pytest.raises(ValueError, match="beta-first"):
        verify_mode("none", tmp_path, 2, 1)
    assert not (tmp_path / "data_none.pt").exists()

    _write(tmp_path, (*values[:2], torch.zeros(0), torch.zeros(0)))
    assert verify_mode("none", tmp_path, 2, 1)["obs_bf"].numel() == 0
