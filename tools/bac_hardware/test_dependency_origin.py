"""Installed Torch and setuptools contain nested files with the same suffix."""
from importlib import metadata

import capture_bac_hardware_v1 as capture
import pytest


@pytest.mark.parametrize("name", ["torch", "setuptools"])
def test_real_dependency_origin_is_the_declared_package(name):
    entry, = capture.dependency_observations({"dependencies": [{"name": name}]}, [])
    dist = metadata.distribution(name)
    target = "torch/__init__.py" if name == "torch" else f"setuptools-{dist.version}.dist-info/METADATA"
    expected = dist.locate_file(target).resolve(strict=True)
    assert entry == {"name": name, "version": dist.version, "reference": capture.protocol.file_reference(expected)}
