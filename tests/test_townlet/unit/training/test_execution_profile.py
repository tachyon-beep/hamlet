"""The profile's contents on each kind of device, and the history that a save accepts."""

import copy
import platform
from pathlib import Path

import pytest
import torch

from townlet.training.execution_profile import NOT_USED, current_profile, profile_changes, validate_profile_history

CPU = torch.device("cpu")


def test_a_cuda_profile_names_the_card_and_its_libraries(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: f"Card {device.index}")
    monkeypatch.setattr(torch.version, "cuda", "13.0")
    monkeypatch.setattr(torch.backends.cudnn, "version", lambda: 91400)
    profile = current_profile(torch.device("cuda", 1))
    assert (profile["device_type"], profile["device_model"], profile["cuda"], profile["cudnn"]) == ("cuda", "Card 1", "13.0", "91400")
    # The index is a place in this machine, and the device check already compares it.
    assert "cuda:1" not in profile.values()


@pytest.mark.parametrize(
    ("cpuinfo", "model"),
    [("processor\t: 0\nmodel name\t: Example CPU @ 3.00GHz\nmodel name\t: another\n", "Example CPU @ 3.00GHz"), ("processor\t: 0\n", None)],
)
def test_a_cpu_profile_names_the_processor_or_its_architecture(monkeypatch, cpuinfo, model):
    read = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda path, **options: cpuinfo if str(path) == "/proc/cpuinfo" else read(path, **options))
    profile = current_profile(CPU)
    assert profile["device_model"] == (platform.machine() if model is None else model)
    assert (profile["device_type"], profile["cuda"], profile["cudnn"]) == ("cpu", NOT_USED, NOT_USED)


def test_each_difference_is_one_phrase_with_both_values():
    profile = current_profile(CPU)
    assert profile_changes(profile, dict(profile)) == ()
    changed = {**profile, "cpu_threads": 77, "hamlet": "9.9.9"}
    assert profile_changes(profile, changed) == (
        f"Hamlet version changed from {profile['hamlet']} to 9.9.9",
        f"CPU thread count changed from {profile['cpu_threads']} to 77",
    )


def _history() -> list[dict]:
    first = current_profile(CPU)
    return [{"from_episode": 0, "profile": first}, {"from_episode": 2, "profile": {**first, "cpu_threads": 77}}]


def test_a_history_accepts_a_change_at_any_resumed_boundary():
    history = _history()
    validate_profile_history(history, completed_batches=3)
    # A run can stop after its initial save and resume elsewhere before the first batch.
    history[1]["from_episode"] = 0
    validate_profile_history(history, completed_batches=1)


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda h: h.clear(), "nonempty list"),
        (lambda h: h[0].pop("from_episode"), "exactly from_episode and profile"),
        (lambda h: h[1]["profile"].pop("torch"), "requires exactly"),
        (lambda h: h[1]["profile"].update(host="example"), "requires exactly"),
        (lambda h: h[1]["profile"].update(cpu_threads="77"), "wrong type: cpu_threads"),
        (lambda h: h[1]["profile"].update(cpu_threads=True), "wrong type: cpu_threads"),
        (lambda h: h[1].update(from_episode=2.0), "must be an integer"),
        (lambda h: h[0].update(from_episode=1), "start at episode 0"),
        (lambda h: h[1].update(from_episode=3), "in the order"),
        (lambda h: h[1].update(from_episode=-1), "in the order"),
        (lambda h: h[1].update(profile=copy.deepcopy(h[0]["profile"])), "in the order"),
    ],
)
def test_a_damaged_history_is_refused(damage, message):
    history = _history()
    damage(history)
    with pytest.raises(ValueError, match=message):
        validate_profile_history(history, completed_batches=3)
