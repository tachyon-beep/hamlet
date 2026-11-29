"""Installed Torch and setuptools contain nested files with the same suffix."""
from importlib import metadata

import capture_bac_hardware_v1 as capture
import pytest


@pytest.mark.parametrize("name", ["torch", "numpy", "setuptools"])
def test_real_dependency_origin_is_the_declared_package(name):
    entry, = capture.dependency_observations({"dependencies": [{"name": name}]}, [])
    dist = metadata.distribution(name)
    target = f"{name}/__init__.py" if name in ("torch", "numpy") else f"setuptools-{dist.version}.dist-info/METADATA"
    expected = dist.locate_file(target).resolve(strict=True)
    assert entry == {"name": name, "version": dist.version, "reference": capture.protocol.file_reference(expected)}


@pytest.mark.parametrize(
    "name", ["random", "pickle", "contextlib", "threading", "dis", "torch.utils._pytree", "torch.utils._python_dispatch"]
)
def test_declared_workload_module_matches_imported_origin(name):
    import importlib
    import platform
    from pathlib import Path

    imported = importlib.import_module(name)
    version = metadata.version("torch") if name.startswith("torch.") else platform.python_version()
    entry, = capture.dependency_observations({"dependencies": [{"name": name}]}, [])
    assert entry == {
        "name": name,
        "version": version,
        "reference": capture.protocol.file_reference(Path(imported.__file__).resolve(strict=True)),
    }
