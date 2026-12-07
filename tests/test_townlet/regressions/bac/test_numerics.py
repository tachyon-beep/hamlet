"""Constructible authored numerics, through compilation and real factories."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

import townlet
from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path, learner_dto
from townlet.agent.optimizer_factory import OptimizerFactory
from townlet.config.learner_config import LearnerConfig
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

ROOT = Path(__file__).resolve().parents[4]
LEVEL = "L1_full_observability"


def _read(path):
    return yaml.safe_load(path.read_text())


def _write(path, data):
    path.write_text(yaml.safe_dump(data))


def _set(data, path, value):
    for key in path[:-1]:
        data = data[key]
    data[path[-1]] = value


@pytest.fixture(scope="module", autouse=True)
def source_and_fixture_preflight(tmp_path_factory):
    assert Path(townlet.__file__).resolve().is_relative_to(ROOT / "src")
    torch.set_num_threads(1)
    original = ROOT / "configs/default_curriculum"
    assert _read(original / "brain.yaml")["brain"]["encoder"]["type"] == "flat_mlp"
    assert "learner" in _read(original / "learner.yaml")
    pack = tmp_path_factory.mktemp("numerics-preflight") / "pack"
    shutil.copytree(original, pack)
    compiled = UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)
    assert compiled.brain.encoder.type == "flat_mlp"
    learner_dto(pack / "levels" / LEVEL)


@pytest.fixture
def pack(tmp_path):
    destination = tmp_path / "pack"
    shutil.copytree(ROOT / "configs/default_curriculum", destination)
    return destination


def _compile(pack):
    return UniverseCompiler().compile(pack, primary_level=LEVEL, use_cache=False)


def _learner(pack):
    return learner_dto(pack / "levels" / LEVEL)


def _dueling_head():
    return {
        "type": "dueling_q",
        "value_stream": {"hidden": [8], "activation": "relu"},
        "advantage_stream": {"hidden": [8], "activation": "relu"},
        "layer_norm": False,
    }


@pytest.mark.parametrize("width", [-1, 0])
@pytest.mark.parametrize(
    "width_path, located",
    [
        (("encoder", "hidden"), r"encoder\.hidden\[1\]"),
        (("head", "value_stream", "hidden"), r"head\.value_stream\.hidden\[1\]"),
        (("head", "advantage_stream", "hidden"), r"head\.advantage_stream\.hidden\[1\]"),
    ],
)
def test_invalid_width_is_located(pack, width, width_path, located):
    path = pack / "brain.yaml"
    doc = _read(path)
    data = doc["brain"]
    data["head"] = _dueling_head()
    _set(data, width_path, [8, width])
    _write(path, doc)
    with pytest.raises(CompilationError, match=located):
        _compile(pack)


@pytest.mark.parametrize("momentum,nesterov,valid", [(0.0, True, False), (0.9, True, True), (0.0, False, True)])
def test_nesterov_requires_positive_momentum(pack, momentum, nesterov, valid):
    path = editable_level_document_path(pack / "levels" / LEVEL, "learner.yaml")
    doc = _read(path)
    data = doc["learner"]
    data["optimizer"] = _optimizer_spec("sgd", sgd_momentum=momentum, sgd_nesterov=nesterov)
    _write(path, doc)
    if not valid:
        with pytest.raises(CompilationError, match="(?i)nesterov.*momentum"):
            _compile(pack)
        return
    _finite_update(_compile(pack).get_level(LEVEL).learner.optimizer)


@pytest.mark.parametrize("value", [float("inf"), float("-inf"), float("nan")], ids=["inf", "minus-inf", "nan"])
@pytest.mark.parametrize("location", ["learner_lr", "inactive_schedule_eta"])
def test_infinite_override_refused(pack, value, location):
    if location == "learner_lr":
        path = editable_level_document_path(pack / "levels" / LEVEL, "learner.yaml")
        data = _read(path)
        data["learner"]["optimizer"]["learning_rate"] = value
        field = "learning_rate"
    else:
        path = editable_level_document_path(pack / "levels" / LEVEL, "learner.yaml")
        data = _read(path)
        data["learner"]["optimizer"]["schedule"]["eta_min"] = value
        field = "eta_min"
    _write(path, data)
    with pytest.raises(CompilationError, match=field):
        _compile(pack)


@pytest.mark.parametrize(
    "section,field_path",
    [
        ("learner", ("optimizer", "adam_eps")),
        ("learner", ("optimizer", "rmsprop_eps")),
        ("learner", ("optimizer", "weight_decay")),
        ("learner", ("loss", "huber_delta")),
        ("drive", ("intrinsic", "rnd_config", "learning_rate")),
        ("drive", ("intrinsic", "adaptive_config", "threshold")),
        ("drive", ("intrinsic", "initial_weight")),
        ("learner", ("update", "max_grad_norm")),
    ],
)
@pytest.mark.parametrize("value", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_other_unbounded_behavioral_floats_are_finite(pack, section, field_path, value):
    if section == "learner":
        data = _learner(pack).model_dump()
        if field_path[-1] == "rmsprop_eps":
            data["optimizer"] = _optimizer_spec("rmsprop")
        if field_path[0] == "loss":
            data["loss"] = {"type": "huber", "huber_delta": 1.0}
        _set(data, field_path, value)
        with pytest.raises(ValidationError, match=field_path[-1]):
            LearnerConfig.model_validate(data)
    elif section == "drive":
        path = editable_level_document_path(pack / "levels" / LEVEL, "drive.yaml")
        data = _read(path)
        _set(data["drive"], field_path, value)
        _write(path, data)
        with pytest.raises(CompilationError, match=field_path[-1]):
            _compile(pack)


def _finite_update(config):
    parameter = torch.nn.Parameter(torch.tensor([1.0]))
    optimizer, _ = OptimizerFactory.build(config, iter([parameter]))
    parameter.square().sum().backward()
    optimizer.step()
    assert torch.isfinite(parameter).all()
    assert parameter.item() != 1.0
    return optimizer


def _optimizer_spec(kind, **overrides):
    selected = {
        "adam": {"adam_beta1": 0.9, "adam_beta2": 0.999, "adam_eps": 1e-8},
        "adamw": {"adam_beta1": 0.9, "adam_beta2": 0.999, "adam_eps": 1e-8},
        "sgd": {"sgd_momentum": 0.9, "sgd_nesterov": True},
        "rmsprop": {"rmsprop_alpha": 0.9, "rmsprop_eps": 1e-8},
    }
    return {
        "type": kind,
        "learning_rate": 0.123,
        "weight_decay": 0.0,
        "schedule": {"type": "constant"},
        **selected[kind],
        **overrides,
    }


@pytest.mark.parametrize("optimizer_type", ["adam", "adamw", "sgd", "rmsprop"])
def test_selected_optimizer_performs_a_finite_update(pack, optimizer_type):
    path = editable_level_document_path(pack / "levels" / LEVEL, "learner.yaml")
    doc = _read(path)
    doc["learner"]["optimizer"] = _optimizer_spec(optimizer_type)
    _write(path, doc)
    selected = _compile(pack).get_level(LEVEL).learner.optimizer
    optimizer = _finite_update(selected)
    assert type(optimizer).__name__.lower() == optimizer_type
    assert selected.schedule.type == "constant"


def test_level_brain_remains_complete_replacement(pack):
    data = _read(pack / "brain.yaml")["brain"]
    data["encoder"]["hidden"] = [8]
    data["head"] = _dueling_head()
    data["description"] = "complete level replacement"
    _write(pack / "levels" / LEVEL / "brain.yaml", {"brain": data})
    brain = _compile(pack).brain
    assert brain.description == "complete level replacement"
    assert brain.head.type == "dueling_q"

    assert brain.encoder.hidden == [8]


@pytest.mark.parametrize("width", [8, -1])
def test_unselected_head_field_is_located(pack, width):
    path = pack / "brain.yaml"
    doc = _read(path)
    doc["brain"]["head"]["value_stream"] = {"hidden": [width], "activation": "relu"}
    _write(path, doc)
    line = next(i for i, text in enumerate(path.read_text().splitlines(), 1) if text.strip() == "value_stream:")
    with pytest.raises(CompilationError) as raised:
        _compile(pack)
    assert any(
        issue.location == f"{path}:{line}" and "head.value_stream" in issue.message for issue in raised.value.issues
    ), raised.value.issues
