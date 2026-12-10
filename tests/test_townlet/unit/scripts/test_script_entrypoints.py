"""Entry-point behaviour of maintained scripts, run as real subprocesses."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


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


def test_run_demo_serves_the_viewer_on_loopback_unless_told_otherwise(tmp_path, monkeypatch):
    """#111: the training launcher keeps the viewer on loopback; widening host or origins is explicit."""
    import json
    from types import SimpleNamespace

    import pytest

    from scripts import run_demo

    roster = tmp_path / "roster.json"
    roster.write_text(json.dumps({"schema": "world-roster-v1", "world_ids": ["cli-world"]}))
    required = [
        "run_demo.py",
        "--world-roster",
        str(roster),
        "--config",
        str(ROOT / "configs/test/effects_smoke"),
        "--level",
        "L0_effects",
        "--inference-port",
        "8766",
    ]
    received: list[dict] = []

    def server(**kwargs):
        received.append(kwargs)
        return SimpleNamespace(start=lambda: None)

    monkeypatch.setattr(run_demo, "UnifiedServer", server)
    monkeypatch.setattr(run_demo.signal, "signal", lambda *_: None)
    for argv in (required, [*required, "--inference-host", "0.0.0.0", "--inference-allow-origin", "http://viewer.lan:5173"]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as result:
            run_demo.main()
        assert result.value.code == 0
    assert [(kwargs["inference_host"], kwargs["inference_extra_origins"]) for kwargs in received] == [
        ("127.0.0.1", ()),
        ("0.0.0.0", ("http://viewer.lan:5173",)),
    ]
