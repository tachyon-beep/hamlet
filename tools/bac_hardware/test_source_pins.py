"""The six maintained BAC tools must agree on the exact dependency bytes."""

import ast
import hashlib
from pathlib import Path

import bac_hardware_identity_v1 as identity
import bac_hardware_protocol_v1 as protocol
import capture_bac_hardware_v1 as capture
import run_bac_hardware_v1 as runner
import verify_bac_hardware_v1 as verifier


def test_capture_and_protocol_pins_match_maintained_sources():
    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    protocol_sha = digest(Path(protocol.__file__))
    assert protocol_sha == capture.PROTOCOL_SHA256 == identity.PROTOCOL_SHA == verifier.PROTOCOL_SHA256
    assert protocol_sha == runner.PROTOCOL_SHA256
    capture_path = Path(capture.__file__)
    assert runner.CAPTURE_SHA256 == digest(capture_path)
    assert runner.CAPTURE_BYTES == capture_path.stat().st_size
    for expected in (runner.CAPTURE_SHA256, protocol_sha):
        assert expected in {node.value for node in ast.walk(ast.parse(runner.CAPTURE_BOOTSTRAP)) if isinstance(node, ast.Constant)}
    assert runner.CAPTURE_SHA256 == verifier.CAPTURE_SHA256
    assert digest(capture_path.with_name("verify_bac_hardware_children_v1.py")) == verifier.P5_SHA256
