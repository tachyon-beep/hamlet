"""The runner's seal includes both the attempt tree and the controller's external custody graph."""

import pytest
import verify_bac_hardware_v1 as verifier


@pytest.mark.parametrize(
    "difference", [None, "unexpected external", "missing external", "missing local", "missing second local", "changed external"]
)
def test_attempt_seal_requires_exact_internal_and_external_files(tmp_path, difference):
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    (attempt / "job").mkdir()
    local = verifier.publish(str(attempt / "start.json"), {"start": True})
    job = verifier.publish(str(attempt / "job" / "result.json"), {"code": 0})
    custody = verifier.publish(str(tmp_path / "custody.json"), {"subject": "this attempt"})
    grant = verifier.publish(str(tmp_path / "grant.json"), {"grant": True})
    seal = verifier.publish(str(attempt / "seal.json"), {"inventory": [local, job, custody, grant]})
    expected = [custody, grant]
    inventory = [local, job, custody, grant]
    if difference == "unexpected external":
        inventory.append(verifier.publish(str(tmp_path / "other.json"), {}))
    if difference == "missing external":
        inventory.remove(custody)
    if difference == "missing local":
        inventory.remove(local)
    if difference == "missing second local":
        inventory.remove(job)
    if difference == "changed external":
        (tmp_path / "custody.json").write_text('{"subject":"different"}')
    if difference:
        with pytest.raises(ValueError):
            verifier._inventory_exact(inventory, attempt, {seal["path"]}, external=expected)
    else:
        verifier._inventory_exact(inventory, attempt, {seal["path"]}, external=expected)


@pytest.mark.parametrize("schema", [verifier.protocol.WSL2_ADMISSION_SCHEMA, verifier.protocol.NATIVE_ADMISSION_SCHEMA])
def test_platform_capture_requires_out_of_band_manifest(monkeypatch, schema):
    monkeypatch.setattr(verifier, "load", lambda ref, kind: {"schema": schema})
    with pytest.raises(ValueError, match="independently pinned"):
        verifier.sealed_capture_references(None, {}, {"admission": {}}, {}, {}, {})
