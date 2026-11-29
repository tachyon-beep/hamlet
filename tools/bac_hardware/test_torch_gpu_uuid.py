"""The pinned Torch backend returns a native wrapper with a bare physical UUID."""

from types import SimpleNamespace
from uuid import UUID

import capture_bac_hardware_v1 as capture
import pytest


class NativeUUID:
    def __init__(self, value):
        self.value = value

    def __str__(self):
        return self.value


TORCH = SimpleNamespace(_C=SimpleNamespace(_CUuuid=NativeUUID))
BARE = "9a9ad789-f7b3-2001-c400-23707319a1b9"
FULL = "GPU-" + BARE


def test_pinned_torch_uuid_is_joined_to_the_physical_inventory():
    assert capture.torch_gpu_uuid(TORCH, NativeUUID(BARE)) == FULL
    assert capture.torch_gpu_uuid(TORCH, UUID(BARE).bytes) == FULL
    assert capture.torch_gpu_uuid(TORCH, FULL) == FULL


@pytest.mark.parametrize("malformed", ["", BARE.replace("-", ""), "MIG-" + BARE, FULL])
def test_native_wrapper_requires_its_canonical_bare_value(malformed):
    with pytest.raises(ValueError):
        capture.torch_gpu_uuid(TORCH, NativeUUID(malformed))


def test_only_the_pinned_native_type_can_supply_a_string_representation():
    class Lookalike(NativeUUID):
        def __str__(self):
            raise AssertionError("untrusted object's conversion must not run")

    with pytest.raises(ValueError, match="Torch GPU UUID"):
        capture.torch_gpu_uuid(TORCH, Lookalike(BARE))
