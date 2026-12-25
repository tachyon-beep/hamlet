"""Training, serving and evaluation refuse other systems at once. Checking a pack needs nothing that only Linux has."""

import subprocess
import sys
from pathlib import Path
from shutil import copytree, ignore_patterns

import pytest

ROOT = Path(__file__).resolve().parents[4]
PACK = ROOT / "configs/reference/dispatch_a"
LEVEL = "L0"
SCRIPTS = {name: ROOT / "scripts" / f"{name}.py" for name in ("run_demo", "evaluate_policy", "compare_runs")}

# A system without Linux file locks. The platform name is what each system's own Python reports. The PyTorch and
# standard library installed here cannot start under another name, so they load before it changes.
WITHOUT_LOCKS = (
    "import os, runpy, sys, sysconfig, uvicorn, torch\nsysconfig.get_config_vars()\n"
    "sys.modules['fcntl'] = None\nsys.platform = {platform!r}\nsys.argv = {argv!r}\n"
)
# Names in `os` that Windows or macOS lacks. The checking commands must not reach for one.
WITHOUT_LINUX = WITHOUT_LOCKS + (
    "for name in ('O_DIRECTORY', 'O_NOFOLLOW', 'listxattr', 'getxattr', 'setxattr', 'removexattr', 'sched_getaffinity'):\n"
    "    delattr(os, name)\n"
)


def _run(code: str, *, cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-c", code], cwd=cwd, capture_output=True, text=True, timeout=600)


def _refusal(system: str) -> str:
    return (
        f"Hamlet needs Linux for training, evaluation and the live server. This system is {system}.\n"
        "You can still check a pack here: python -m townlet.universe validate path/to/pack\n"
    )


def _launch(out: Path) -> dict[str, list[str]]:
    """A complete command line for each entry point, with every output inside ``out``."""
    side = [str(PACK), LEVEL, str(out / "save.pt")]
    pack = ["--config", str(PACK), "--level", LEVEL]
    return {
        "run_demo": [*pack, "--episodes", "1", "--metrics-db", str(out / "metrics.db"), "--checkpoint-dir", str(out / "checkpoints")],
        "evaluate_policy": [*pack, "--checkpoint", str(out / "save.pt"), "--episodes", "1", "--output", str(out / "report.json")],
        "compare_runs": ["--a", *side, "--b", *side, "--measure", "dispatch_rate", "--episodes", "1"],
        "live_inference": [*pack, "--checkpoint-dir", str(out / "checkpoints"), "--source-db", str(out / "metrics.db")],
    }


@pytest.mark.parametrize(("platform", "system"), [("win32", "Windows"), ("darwin", "macOS")])
@pytest.mark.parametrize("asking", ["help", "launch"])
@pytest.mark.parametrize("entry", ["run_demo", "evaluate_policy", "compare_runs", "live_inference"])
def test_an_entry_point_refuses_another_system_with_one_message(tmp_path, entry, asking, platform, system):
    arguments = ["--help"] if asking == "help" else _launch(tmp_path)[entry]
    if entry == "live_inference":
        start = "runpy.run_module('townlet.demo.live_inference', run_name='__main__')\n"
    else:
        start = f"runpy.run_path({str(SCRIPTS[entry])!r}, run_name='__main__')\n"
    result = _run(WITHOUT_LOCKS.format(platform=platform, argv=[entry, *arguments]) + start, cwd=tmp_path)
    assert (result.returncode, result.stdout, result.stderr) == (1, "", _refusal(system))
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("platform", ["win32", "darwin"])
def test_checking_a_pack_needs_no_linux_import(tmp_path, platform):
    pack = copytree(PACK, tmp_path / "pack", ignore=ignore_patterns(".compiled"))
    # In this order, because `inspect` reads what `compile` wrote.
    for command in ("validate", "compile", "inspect", "check"):
        argv = ["townlet.universe", command, str(pack)]
        if command == "check":
            argv += ["--level", LEVEL, "--ticks", "4", "--seed", "7"]
        code = WITHOUT_LINUX.format(platform=platform, argv=argv)
        result = _run(code + "runpy.run_module('townlet.universe', run_name='__main__')\n", cwd=tmp_path)
        assert result.returncode == 0, f"{command}: {result.stderr}"
