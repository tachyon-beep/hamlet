"""Two ordinary public learner updates must survive finite, large DAC rewards.

The high-alpha1 case qualifies C01 only after its real first update succeeds.
Compiler admission, reward bounds and liveness are explicit prerequisites; an
earlier failure is not evidence of the replay normalization defect. The fixture
exercises the authored prioritized learner with captured successor masks.
"""

from __future__ import annotations

import hashlib
import json
import math
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import yaml

from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path
from tests.test_townlet.helpers.config_builder import read_level_documents, terminal_pay_terms, write_level_documents
from tests.test_townlet.regressions.fixtures.episode_lanes import build_compiled_parent
from tests.test_townlet.regressions.fixtures.replay_config import with_priority
from tests.test_townlet.regressions.fixtures.reward_signal import author_test_extrinsic
from townlet.environment.vectorized_env import VectorizedHamletEnv
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.prioritized_replay_buffer import PrioritizedReplayBuffer
from townlet.universe.compiler import UniverseCompiler


def _last_update_loss(population) -> float:
    """The loss of the population's last optimizer update in this batch episode (episode telemetry)."""
    learner = population.episode_telemetry.learner
    assert learner.last is not None, "the batch episode made no optimizer update"
    return float(learner.last[learner.fields.index("loss")])


CPU = torch.device("cpu")
LEVEL = "L1_full_observability"


def _authored_pack(destination: Path, *, base: float, alpha: float) -> tuple[Path, str]:
    """Copy YAML DATA only; public loading/compilation performs all validation."""
    source = Path(__file__).resolve().parents[4] / "configs" / "default_curriculum"
    for original in sorted(source.rglob("*")):
        relative = original.relative_to(source)
        if original.suffix not in {".yaml", ".yml"} or ".compiled" in relative.parts:
            continue
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(original.read_text())
    brain_path = destination / "brain.yaml"
    brain = yaml.safe_load(brain_path.read_text())["brain"]
    assert brain["encoder"]["type"] == "flat_mlp"
    assert brain["encoder"]["dropout"] == 0.0
    level_dir = destination / "levels" / LEVEL
    training_document = read_level_documents(level_dir)
    training_document["learner"]["loss"] = {"type": "huber", "huber_delta": 0.25}
    training_document["run"]["identity"]["worlds"] = 2
    training_document["learner"]["algorithm"]["gamma"] = 0.0
    training_document["learner"]["optimizer"]["learning_rate"] = 0.0001
    training_document["learner"]["algorithm"]["target_sync_updates"] = 1000
    training_document["learner"]["replay"].update(capacity=2, batch_size=2, min_size=2)
    training_document["run"]["identity"]["episodes"] = 1
    training_document["curriculum"]["episode"]["time_limit"] = 20
    training_document["learner"]["update"]["train_frequency"] = 1
    training_document["learner"]["update"]["max_grad_norm"] = 10.0
    with_priority(training_document["learner"], alpha=alpha, beta=1.0, annealing=False, sampling_mode="successive_without_replacement")
    write_level_documents(level_dir, training_document)
    drive_path = editable_level_document_path(level_dir, "drive.yaml")
    drive_document = yaml.safe_load(drive_path.read_text())
    drive = drive_document["drive"]
    drive["extrinsic"] = author_test_extrinsic(destination, base) + terminal_pay_terms(level_dir)
    drive_path.write_text(yaml.safe_dump(drive_document, sort_keys=False))
    digest = hashlib.sha256()
    for path in sorted(destination.rglob("*.yaml")):
        digest.update(str(path.relative_to(destination)).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return destination, digest.hexdigest()


def _report(record_property: Callable[[str, Any], None], name: str, evidence: dict[str, Any]) -> None:
    encoded = json.dumps(evidence, sort_keys=True)
    record_property(name, encoded)
    print(f"T13 {name}: {encoded}")


def _observe_update(
    population: VectorizedPopulation,
    env: VectorizedHamletEnv,
    *,
    tick: int,
    base: float,
    alpha: float,
    record_property: Callable[[str, Any], None],
) -> None:
    observations = population.current_obs.detach().clone()
    masks = env.get_action_masks().detach().clone()
    assert torch.isfinite(observations).all(), "prerequisite: finite public observations"
    assert not env.dones.any(), "prerequisite: both ordinary lanes must enter this tick live"
    assert masks.shape == (2, env.action_dim) and masks.any(dim=1).all()
    before = {name: value.detach().clone() for name, value in population.q_network.named_parameters()}
    assert before and all(torch.isfinite(value).all() for value in before.values())
    before_max = max(float(value.abs().max()) for value in before.values())
    assert before_max <= 1e6
    with torch.no_grad():
        q_before = population.q_network(observations).detach().clone()
    assert q_before.shape == (2, env.action_dim)
    assert torch.isfinite(q_before).all() and q_before.abs().max() <= 1e6
    assert torch.count_nonzero(q_before) > 0, "prerequisite: nontrivial real network forward"
    with warnings.catch_warnings(record=True) as observed:
        warnings.simplefilter("always")
        try:
            state = population.step_population(env)
        except Exception as error:
            error.add_note(
                f"T13 ordinary tick {tick}; completed learner updates={population.training_step_counter}; "
                f"base={base}, alpha={alpha}. Earlier admission/runtime errors do not establish C01."
            )
            raise
        finally:
            _report(record_property, f"tick_{tick}_warnings", {"warnings": [str(item.message) for item in observed]})
    metrics = population.get_training_metrics()
    assert population.training_step_counter == tick and metrics["training_step"] == tick
    assert math.isfinite(_last_update_loss(population)), "prerequisite: the actual Huber learner loss must remain finite"
    after = dict(population.q_network.named_parameters())
    assert all(torch.isfinite(value).all() for value in after.values())
    changed = sum(not torch.equal(before[name], value.detach()) for name, value in after.items())
    assert changed > 0, "real optimizer must change parameters"
    after_max = max(float(value.detach().abs().max()) for value in after.values())
    assert after_max <= 1e6
    optimizer_state = population.optimizer.state_dict()["state"]
    assert optimizer_state, "real Adam optimizer must own updated moments"
    for values in optimizer_state.values():
        assert float(values["step"].item()) == tick
        assert all(torch.isfinite(value).all() for value in values.values() if isinstance(value, torch.Tensor))
    with torch.no_grad():
        q_after = population.q_network(observations)
    assert torch.isfinite(q_after).all() and not torch.equal(q_before, q_after)
    assert state.info["active_on_entry"].all(), "prerequisite: this update must contain both real lanes"
    assert masks.gather(1, state.actions[:, None]).all(), "ordinary selected actions must have been legal"
    torch.testing.assert_close(q_before, torch.tensor(state.info["q_values"], dtype=q_before.dtype, device=CPU), rtol=0.0, atol=0.0)
    rows = population.replay_buffer.serialize()
    assert rows["size_current"] == 2 and rows["capacity"] == 2
    assert rows["alpha"] == alpha and rows["beta"] == 1.0 and not rows["beta_annealing"]
    torch.testing.assert_close(rows["observations"], observations, rtol=0.0, atol=0.0)
    torch.testing.assert_close(rows["next_observations"], state.observations, rtol=0.0, atol=0.0)
    assert torch.equal(rows["actions"], state.actions) and torch.equal(rows["dones"], state.dones)
    assert torch.equal(rows["rewards"], state.rewards)
    assert torch.isfinite(state.observations).all() and torch.isfinite(state.rewards).all()
    component_evidence = {}
    for name in ("extrinsic", "intrinsic", "shaping"):
        actual = state.info["reward_components"][name]
        assert torch.isfinite(actual).all()
        if name != "extrinsic":
            assert actual.abs().max() <= 1e6, "prerequisite: other ordinary DAC components stay small"
        component_evidence[name] = actual.tolist()
    intrinsic_weight = state.info["intrinsic_weight"]
    assert intrinsic_weight is None or torch.isfinite(intrinsic_weight).all()
    selected_q = q_before.gather(1, rows["actions"][:, None]).squeeze(1).double().numpy()
    # Gamma is zero in both admitted declarations, so this independent TD bound
    # needs neither the learner's bootstrap implementation nor post-update Q.
    td = np.abs(rows["rewards"].double().numpy() - selected_q)
    priorities = rows["priorities"][:2].astype(np.float64)
    assert np.isfinite(td).all() and np.isfinite(priorities).all() and (priorities > 0).all()
    np.testing.assert_allclose(priorities, td + 1e-6, rtol=2e-6, atol=1e-6)
    scores = priorities**alpha
    probabilities = scores / scores.sum(dtype=np.float64)
    assert np.isfinite(probabilities).all() and (probabilities > 0).all()
    assert probabilities.sum() == pytest.approx(1.0)
    if base > 1e38:
        assert ((state.rewards.double() >= 1.9e38) & (state.rewards.double() <= 2.1e38)).all()
        assert ((td >= 1.9e38) & (td <= 2.1e38)).all()
        assert priorities.sum(dtype=np.float64) > np.finfo(np.float32).max
        np.testing.assert_allclose(probabilities, [0.5, 0.5], rtol=0.0, atol=1e-6)
    _report(
        record_property,
        f"tick_{tick}_actual_update",
        {
            "updates": population.training_step_counter,
            "loss": _last_update_loss(population),
            "mean_td_logging": str(metrics["td_error"]),
            "pre_q_abs_max": float(q_before.abs().max()),
            "parameter_abs_max_before": before_max,
            "parameter_abs_max_after": after_max,
            "changed_parameter_tensors": changed,
            "adam_steps": sorted({float(values["step"].item()) for values in optimizer_state.values()}),
            "actions": state.actions.tolist(),
            "dones": state.dones.tolist(),
            "dac_totals": state.rewards.tolist(),
            "dac_components": component_evidence,
            "intrinsic_weight": None if intrinsic_weight is None else intrinsic_weight.tolist(),
            "pre_optimizer_td": td.tolist(),
            "priorities": priorities.tolist(),
            "float64_priority_sum": float(priorities.sum(dtype=np.float64)),
            "float64_probabilities": probabilities.tolist(),
        },
    )
    assert tick == 2 or not state.dones.any(), "prerequisite: two live ticks; report an early terminal boundary before qualifying C01"


@pytest.mark.parametrize(
    ("base", "alpha"),
    [(1.0, 1.0), (2e38, 0.0), (2e38, 1.0)],
    ids=["modest-alpha1-control", "large-alpha0-control", "large-alpha1-c01"],
)
def test_public_learner_two_finite_priority_updates(
    tmp_path: Path, record_property: Callable[[str, Any], None], base: float, alpha: float
) -> None:
    """Catch float32 priority normalization failure after genuine learner TD updates."""
    pack, data_hash = _authored_pack(tmp_path / "pack", base=base, alpha=alpha)
    _report(record_property, "authored_data", {"base": base, "alpha": alpha, "yaml_sha256": data_hash, "capacity": 2})
    numpy_state = np.random.get_state()
    try:
        np.random.seed(731)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(731)
            compiled = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
            parent = build_compiled_parent(compiled, ("first", "second"))
            selected = compiled.get_level(LEVEL)
            learner, brain = selected.learner, selected.brain
            loop = learner.update
            assert brain.encoder.type == "flat_mlp" and learner.replay.type == "prioritized"
            assert learner.replay.capacity == 2
            assert learner.replay.batch_size == learner.replay.min_size == 2
            assert learner.replay.priority_alpha == alpha and learner.replay.priority_beta == 1.0
            assert learner.replay.priority_beta_annealing is False
            assert learner.algorithm.gamma == 0.0
            assert learner.loss.type == "huber" and learner.loss.huber_delta == 0.25
            assert learner.optimizer.learning_rate == 0.0001
            assert loop.max_grad_norm == 10.0 and loop.train_frequency == 1
            assert selected.curriculum.curriculum.episode.time_limit == 20
            _report(
                record_property,
                "admitted_config",
                {"brain": brain.model_dump(mode="json"), "learner": learner.model_dump(mode="json")},
            )
            env, population = parent.env, parent.population
            assert isinstance(population.replay_buffer, PrioritizedReplayBuffer) and population.use_per and not population.is_recurrent
            assert isinstance(population.optimizer, torch.optim.Adam)
            assert population.learner_config.algorithm.gamma == 0.0 and population.learner_config.loss.huber_delta == 0.25
            assert population.training_step_counter == 0 and not population.optimizer.state_dict()["state"]
            parent.enter()
            for tick in (1, 2):
                _observe_update(population, env, tick=tick, base=base, alpha=alpha, record_property=record_property)
    finally:
        np.random.set_state(numpy_state)
