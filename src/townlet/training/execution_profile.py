"""The execution profile: what must match, beside the pack and the seed, for two runs to give identical results.

RUNTIME §8.1 defines it for a reader and says why each part is in it. A save and the run database hold a
history: a list of entries, each with a profile and ``from_episode``, the first batch episode played under it.
More than one entry means that exact continuation was not promised from each later entry on.

The profile names no host, user, path or serial number. It is a record: no identity hash reads it, and a
difference never refuses a resume.
"""

import platform
from collections.abc import Mapping
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy
import torch

EXECUTION_PROFILE_VERSION = 1
#: The run database's ``system_state`` key for the history.
EXECUTION_PROFILES_KEY = "execution_profiles"
#: Recorded for ``cuda`` and ``cudnn`` when the device is the CPU, where neither can change a result.
NOT_USED = "not used"
# Every field, with the type of its value and its name in a message.
_FIELDS: dict[str, tuple[type, str]] = {
    "version": (int, "Execution profile version"),
    "hamlet": (str, "Hamlet version"),
    "python": (str, "Python version"),
    "torch": (str, "PyTorch version"),
    "numpy": (str, "NumPy version"),
    "device_type": (str, "Device type"),
    "device_model": (str, "Device model"),
    "cuda": (str, "CUDA version"),
    "cudnn": (str, "cuDNN version"),
    "cpu_capability": (str, "CPU instruction set"),
    "cpu_threads": (int, "CPU thread count"),
}


def current_profile(device: torch.device) -> dict[str, str | int]:
    """Read the profile of this process on ``device``.

    Call it on the thread that does the work, because PyTorch keeps the thread count for each thread.
    Hamlet never sets that count. It comes from PyTorch's default or from ``OMP_NUM_THREADS`` and
    ``MKL_NUM_THREADS``.
    """
    model, cuda, cudnn = _cpu_model(), NOT_USED, NOT_USED
    if device.type == "cuda":
        model = torch.cuda.get_device_name(device)
        cuda, cudnn = str(torch.version.cuda), str(torch.backends.cudnn.version())
    return {
        "version": EXECUTION_PROFILE_VERSION,
        "hamlet": version("townlet"),
        "python": platform.python_version(),
        # PyTorch's version is a subclass of str, which a save cannot hold.
        "torch": str(torch.__version__),
        "numpy": numpy.__version__,
        "device_type": device.type,
        "device_model": model,
        "cuda": cuda,
        "cudnn": cudnn,
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "cpu_threads": torch.get_num_threads(),
    }


def _cpu_model() -> str:
    """The processor's model name, or its architecture where Linux publishes no name, as on many ARM systems."""
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            return line.partition(":")[2].strip()
    return platform.machine()


def profile_changes(recorded: Mapping[str, str | int], current: Mapping[str, str | int]) -> tuple[str, ...]:
    """One phrase for each part that differs, with both values."""
    return tuple(
        f"{name} changed from {recorded[field]} to {current[field]}"
        for field, (_, name) in _FIELDS.items()
        if recorded[field] != current[field]
    )


def validate_profile_history(history: Any, *, completed_batches: int) -> None:
    """Check the shape and order of a saved history. Its values are never compared with this process here."""
    if type(history) is not list or not history:
        raise ValueError("checkpoint execution_profiles must be a nonempty list")
    previous: Mapping[str, Any] | None = None
    for entry in history:
        if type(entry) is not dict or entry.keys() != {"from_episode", "profile"}:
            raise ValueError("checkpoint execution_profiles entries require exactly from_episode and profile")
        start, profile = entry["from_episode"], entry["profile"]
        if type(profile) is not dict or profile.keys() != _FIELDS.keys():
            raise ValueError(f"checkpoint execution profile requires exactly {', '.join(_FIELDS)}")
        if wrong := [field for field, (kind, _) in _FIELDS.items() if type(profile[field]) is not kind]:
            raise ValueError(f"checkpoint execution profile holds a value of the wrong type: {', '.join(wrong)}")
        if type(start) is not int:
            raise ValueError("checkpoint execution_profiles from_episode must be an integer")
        if previous is None:
            if start != 0:
                raise ValueError("checkpoint execution_profiles must start at episode 0")
        elif not previous["from_episode"] <= start < completed_batches or previous["profile"] == profile:
            raise ValueError("checkpoint execution_profiles must list changed profiles in the order they were used")
        previous = entry
