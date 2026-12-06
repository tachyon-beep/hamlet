"""Exercise the public ENV transfer at a genuine completed runner boundary."""

from concurrent.futures import ThreadPoolExecutor
from shutil import copytree, ignore_patterns

import pytest
import torch

from tests.test_townlet.regressions.bac.test_artifact_transfer import PACK, _artifact, _run
from tests.test_townlet.regressions.bac.test_artifact_transfer import donor as donor  # re-export pytest fixture


@pytest.mark.parametrize("publish", [False, True], ids=["early-refusal", "partial-publication"])
def test_settled_transfer_custody(tmp_path, donor, monkeypatch, publish):
    source = _artifact(donor)
    runner = _run(copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled")), tmp_path)
    env, population = runner.env, runner.population
    parameter = next(population.q_network.parameters())
    previous = parameter.detach().clone()
    boundaries = []

    def refuse(self, boundary, artifact, *, parameter_policy, state_policy):
        assert self is population and artifact is source
        assert (parameter_policy, state_policy) == ("strict_complete", "retain_compatible")
        boundaries.append(boundary)
        with pytest.raises(ValueError, match="foreign or expired"):
            boundary.begin_population_publication(owner=donor[0].population)
        with ThreadPoolExecutor(max_workers=1) as pool, pytest.raises(ValueError, match="foreign or expired"):
            pool.submit(boundary.begin_population_publication, owner=self).result()
        assert not boundary.publishing
        if publish:
            boundary.begin_population_publication(owner=self)
            with torch.no_grad():
                parameter.add_(1)
        raise RuntimeError("injected POP refusal")

    monkeypatch.setattr(type(population), "_transfer_artifact_at_boundary", refuse, raising=False)
    kwargs = dict(source=source, parameter_policy="strict_complete", state_policy="retain_compatible")
    assert env.world_phase == "released-completed"
    with pytest.raises(ValueError, match="installed release"):
        env.transfer_artifact(population=donor[0].population, **kwargs)
    assert not boundaries
    with pytest.raises(RuntimeError, match="injected POP refusal"):
        env.transfer_artifact(population=population, **kwargs)
    (boundary,) = boundaries
    with pytest.raises(ValueError, match="foreign or expired"):
        boundary.begin_population_publication(owner=population)
    assert population._failed_step is publish
    assert env.world_phase == ("quarantined" if publish else "released-completed")
    assert torch.equal(parameter, previous + 1 if publish else previous)
