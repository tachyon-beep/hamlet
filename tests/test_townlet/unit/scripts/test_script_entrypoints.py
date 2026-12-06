"""Entry-point behaviour of maintained scripts, run as real subprocesses."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
INVENTORY = ROOT / "docs/product/evidence/static-epistemic-access/frozen-live-inputs.json"


def test_regen_frozen_live_inputs_help_does_not_regenerate():
    before = INVENTORY.read_bytes()
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/regen_frozen_live_inputs.py"), "--help"], capture_output=True, text=True, cwd=ROOT
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("usage:")
    assert "inventory regenerated" not in result.stdout
    assert INVENTORY.read_bytes() == before


def test_regen_frozen_live_inputs_refuses_unknown_arguments():
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts/regen_frozen_live_inputs.py"), "--dry-run"], capture_output=True, text=True, cwd=ROOT
    )
    assert result.returncode == 2
    assert "inventory regenerated" not in result.stdout


def test_run_demo_puts_this_checkouts_source_tree_on_the_path():
    probe = (
        "import runpy, sys\n"
        "sys.argv = ['run_demo.py', '--help']\n"
        "try:\n"
        f"    runpy.run_path({str(ROOT / 'scripts/run_demo.py')!r}, run_name='__main__')\n"
        "except SystemExit:\n"
        "    pass\n"
        "import townlet\n"
        "print('SRC', sys.path[0])\n"
        "print('TOWNLET', townlet.__file__)\n"
    )
    result = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    assert f"SRC {ROOT / 'src'}\n" in result.stdout


def test_run_demo_forwards_explicit_rewind(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    import pytest

    from scripts import run_demo

    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps({"schema": "world-roster-v1", "world_ids": ["cli-world"]}))
    pack = str(ROOT / "configs/test/effects_smoke")
    metrics, checkpoints = tmp_path / "metrics.db", tmp_path / "checkpoints"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_demo.py",
            "--world-roster",
            str(roster),
            "--config",
            pack,
            "--level",
            "L0_effects",
            "--metrics-db",
            str(metrics),
            "--checkpoint-dir",
            str(checkpoints),
            "--inference-port",
            "8766",
            "--rewind-to-sequence",
            "3",
        ],
    )
    received = {}

    def server(**kwargs):
        received.update(kwargs)
        return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(run_demo, "UnifiedServer", server)
    monkeypatch.setattr(run_demo.signal, "signal", lambda *_: None)
    with pytest.raises(SystemExit) as result:
        run_demo.main()
    assert result.value.code == 0
    assert received["rewind_to_sequence"] == 3
    assert received["metrics_db"] == metrics and received["checkpoint_dir"] == str(checkpoints)
