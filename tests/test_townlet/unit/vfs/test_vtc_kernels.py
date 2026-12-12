"""Tests for eager VTC transition kernels."""

from __future__ import annotations

import inspect

from townlet.vfs import vtc_kernels


def test_vtc_hot_transition_kernels_are_plain_eager_functions() -> None:
    """Generated transition kernels should have one plain eager implementation."""
    kernels = (vtc_kernels.apply_masked_candidate,)

    for kernel in kernels:
        assert inspect.isfunction(kernel)
        assert not hasattr(kernel, "graph")
