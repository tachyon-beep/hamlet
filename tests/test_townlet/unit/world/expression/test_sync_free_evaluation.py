"""Evaluating an expression costs no host sync for its constants.

A literal is filled on the device, never copied from host memory, and a profile keeps a done
world's marked row by selecting on the device. Evaluating the profiles syncs only where a domain
error must be raised in a live world (``check_live``). Measured with torch's sync debug mode on
the survival worlds' shared multiplier, ``mood_factor``.
"""

from __future__ import annotations

import traceback
import warnings
from collections import Counter
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet.helpers.expression import evaluate_marked_rows
from tests.test_townlet.helpers.group_declarations import agent_members
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.universe.compiler import UniverseCompiler

pytestmark = [pytest.mark.gpu, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")]

FLAGSHIP = Path(__file__).resolve().parents[5] / "configs" / "default_curriculum"
LEVEL = "L1_full_observability"
# The sync debug mode's warning per synchronizing operation (its one-off "prototype" notice is not one).
SYNC = "called a synchronizing CUDA operation"


def _mood_factor() -> str:
    declarations = agent_members(yaml.safe_load((FLAGSHIP / "groups.yaml").read_text()))
    (expression,) = [d["expression"] for d in declarations if d["id"] == "mood_factor"]
    return expression


def _sync_sites(run) -> Counter[str]:
    """The townlet function each host sync during ``run()`` happened in."""
    torch.cuda.synchronize()
    sites: Counter[str] = Counter()

    def record(message, category, filename, lineno, file=None, line=None):
        if not str(message).startswith(SYNC):
            return
        frames = [frame for frame in traceback.extract_stack()[:-1] if "/townlet/" in frame.filename and "/tests/" not in frame.filename]
        sites[frames[-1].name if frames else "<outside townlet>"] += 1

    with warnings.catch_warnings():
        warnings.simplefilter("always")
        warnings.showwarning = record
        torch.cuda.set_sync_debug_mode("warn")
        try:
            run()
        finally:
            torch.cuda.set_sync_debug_mode(0)
    return sites


def test_evaluating_the_shared_multiplier_costs_no_sync_for_its_constants() -> None:
    mood = torch.tensor([0.0, 0.2, 0.39, 0.4, 0.9], device="cuda")
    sites = _sync_sites(lambda: evaluate_marked_rows(_mood_factor(), {"mood": mood}, device=torch.device("cuda")))
    assert sites == Counter()


def test_evaluating_the_profiles_syncs_only_to_raise_domain_errors() -> None:
    universe = UniverseCompiler().compile(FLAGSHIP, use_cache=False)
    env = create_world_environment(universe, level=LEVEL, worlds=("a", "b", "c"), device="cuda")
    start_manual_episode(env)
    sites = _sync_sites(env._evaluate_vfs_profiles)
    evaluator_sites = {site: count for site, count in sites.items() if site in {"visit_constant", "evaluate_global_profile", "check_live"}}
    # mood_factor is the one evaluated expression whose rows can be marked; day_phase reads tick.
    assert evaluator_sites == {"check_live": 1}
