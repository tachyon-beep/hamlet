"""The one rule that picks a process's torch device."""

import torch

__all__ = ["process_device"]


def process_device() -> torch.device:
    """CUDA's current device when CUDA is visible, otherwise the CPU.

    Training, serving and evaluation run on this device, and checkpoints load onto it.
    Device is an infrastructure concern, not a declared parameter (no-defaults exemption).
    """
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")
