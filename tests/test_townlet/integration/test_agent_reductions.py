"""Agent reductions on fixture pack R: one-agent equivalence, telescoping, and the world-0 differential.

Pack R and its harness live in ``tests/test_townlet/helpers/agent_reductions.py``. A world holds one
agent (S1), so an unfiltered reduction's value is its argument's; the tests prove that at every site the
engine wires (a global expression, a global-target rule, an affordance-target rule), and that no
reduction reads across the batch axis: two runs that differ only in world 0's actions leave worlds
1..N-1 bitwise identical, and a test-only kernel that does reduce over the batch axis is caught at
all three sites.

The int argument is the expression ``where(flag, 1, 0)``. Tests marked by the ``device`` parameter run on CPU, and on
CUDA where available.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.test_townlet.helpers import agent_reductions as ar
from tests.test_townlet.helpers.execution_limits import declare_no_effects
from tests.test_townlet.helpers.group_declarations import append_members
from tests.test_townlet.helpers.manual_episode import create_world_environment, start_manual_episode
from townlet.identity import identity
from townlet.universe.compiled import COMPILED_SCHEMA_VERSION, CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.vfs.namespace import GLOBAL_EXPRESSION, Namespace, expression_sources
from townlet.world.expression import functions as registry
from townlet.world.expression.ast_nodes import ASTNode
from townlet.world.expression.checked import Origin, check_expr, reduction_calls
from townlet.world.expression.domain import ExpressionDomainError
from townlet.world.expression.evaluator import Evaluator
from townlet.world.expression.frame import Frame

DEVICES = [
    pytest.param("cpu", id="cpu"),
    pytest.param("cuda", id="cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")),
]
INT_FLAG = lambda snap: torch.where(snap["var:flag"], 1, 0)  # noqa: E731  the int argument, recomputed


def bits(value: torch.Tensor) -> torch.Tensor:
    return ar._bits(value)


def bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


@pytest.fixture(scope="module")
def pack_r(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return ar.build(tmp_path_factory.mktemp("pack_r") / "pack")


@pytest.fixture(scope="module")
def universe(pack_r: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack_r, use_cache=False)


_TRACES: dict[tuple[int, str, str], list[dict]] = {}


def traces(universe: CompiledUniverse, device: str) -> tuple[list[dict], list[dict]]:
    """The two honest runs of test 34 (cached per universe and device)."""
    out = []
    for which in ("A", "B"):
        key = (id(universe), device, which)
        if key not in _TRACES:
            _TRACES[key] = ar.run(universe, which, device)
        out.append(_TRACES[key])
    return out[0], out[1]


def _variant(tmp_path: Path, *, declarations: list[dict] = (), change: Any = None) -> CompiledUniverse:  # type: ignore[assignment]
    pack = ar.build(tmp_path / "pack")
    if declarations:
        append_members(pack, declarations)
    if change is not None:
        change(pack)
    return UniverseCompiler().compile(pack, use_cache=False)


def _global(var_id: str, expression: str) -> dict:
    return ar.var(var_id, "global", "scalar", 0.0, expression=expression)


# --- B. One-agent equivalence ------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_26_a_reducing_global_equals_its_argument_at_every_instant(universe: CompiledUniverse, device: str) -> None:
    a, b = traces(universe, device)
    assert ar.N >= 3 and any(bool(snap["dones"][1:].any()) for snap in a[:-1]), "a lane must be done before the run ends"
    for trace in (a, b):
        for k, snap in enumerate(trace):
            energy, flag = snap["var:energy"], snap["var:flag"]
            expected = {
                "g_sum": energy,
                "g_min": energy,
                "g_max": energy,
                "g_mean": energy.to(torch.float32),
                "g_any": flag,
                "g_all": flag,
                # The int argument: an int result lands in float32 storage.
                **{f"gi_{fn}": INT_FLAG(snap).to(torch.float32) for fn in ar.NUMERIC},
            }
            for name, value in expected.items():
                assert bit_equal(snap[f"var:{name}"], value), (k, name, snap[f"var:{name}"].tolist(), value.tolist())


@pytest.mark.parametrize("device", DEVICES)
def test_27_rule_targets_equal_their_agent_target_twins(universe: CompiledUniverse, device: str) -> None:
    a, b = traces(universe, device)
    affordances = universe.get_level(ar.LEVEL).affordance_metadata
    for trace in (a, b):
        for k, snap in enumerate(trace[1:], start=1):
            for fn, arg in ar.FUNCTIONS.items():
                twin = snap[f"var:t_{fn}"]
                assert bit_equal(snap[f"var:r_{fn}"], twin), (k, fn)
                row_twin = snap[f"var:ta_{fn}"] if arg == "flag" else twin
                rows = snap[f"var:a_{fn}"]
                assert rows.shape[1] >= 2, affordances
                for row in range(rows.shape[1]):
                    assert bit_equal(rows[:, row].contiguous(), row_twin), (k, fn, row)
            for fn in ar.NUMERIC:
                twin = snap[f"var:ti_{fn}"]
                assert bit_equal(snap[f"var:ri_{fn}"], twin), (k, f"int {fn}")
                for row in range(snap[f"var:ai_{fn}"].shape[1]):
                    assert bit_equal(snap[f"var:ai_{fn}"][:, row].contiguous(), twin), (k, f"int {fn}", row)


def test_28_result_types_on_pack_rs_compiled_artifact(universe: CompiledUniverse) -> None:
    level = universe.get_level(ar.LEVEL)
    namespace = Namespace.of_registry(level.vfs_variables, item_profiles={})
    expected = {
        ar.call("sum", ar.INT_ARG): "int",
        ar.call("min", ar.INT_ARG): "int",
        ar.call("max", ar.INT_ARG): "int",
        ar.call("mean", ar.INT_ARG): "float",
        ar.call("any", "flag"): "bool",
        ar.call("all", "flag"): "bool",
    }
    for text, kind in expected.items():
        expr = check_expr(text, Origin.synthetic("<test 28>", text), GLOBAL_EXPRESSION, namespace)
        assert (expr.type, expr.rows) == (kind, "scalar"), text
    # The compiled global profile records the same result types for pack R's reducing globals.
    profile = universe.compiled_vfs_profiles.global_profile
    assert profile is not None
    result = {v.name: v.result_type for v in profile.variables}
    assert [result[f"gi_{fn}"] for fn in ar.NUMERIC] == ["int", "int", "int", "float"]
    assert (result["g_any"], result["g_all"]) == ("bool", "bool")


@pytest.mark.parametrize("device", DEVICES)
def test_28_int_mean_is_bitwise_the_float32_cast_of_its_argument(universe: CompiledUniverse, device: str) -> None:
    a, b = traces(universe, device)
    for snap in (*a, *b):
        assert bit_equal(snap["var:gi_mean"], INT_FLAG(snap).to(torch.float32))


@pytest.mark.parametrize("device", DEVICES)
def test_28_a_hand_built_int_variable(device: str) -> None:
    """Pins the int *variable* path for when an authored int type exists."""
    namespace = Namespace(variables=[("total", "agent", "int", ())], item_profiles={})
    total = torch.tensor([0, 3, -7, 2**40], dtype=torch.long, device=device)
    for fn, kind in (("sum", "int"), ("min", "int"), ("max", "int"), ("mean", "float")):
        fallback = "0.0" if kind == "float" else "0"
        expr = check_expr(
            f"{fn}_over(total, where: true, empty: {fallback})", Origin.synthetic("<test 28>", fn), GLOBAL_EXPRESSION, namespace
        )
        assert (expr.type, expr.rows) == (kind, "scalar")
        frame = Frame(total.shape[0], ())
        context = _context(frame, {"total": (namespace.variable("total"), total)}, device)
        value = Evaluator(frame, context).evaluate(expr.ast).value
        assert isinstance(value, torch.Tensor)
        assert bit_equal(value, total.to(torch.float32) if fn == "mean" else total), fn


def _context(frame: Frame, reads: dict, device: str) -> Any:
    from townlet.world.expression.context import ExecutionContext

    return ExecutionContext(
        frame,
        reads,
        torch.device(device),
        None,
        None,
        None,
        None,
        None,
        substrate=None,
        day_length=None,
        variable_bounds=None,
        interactions=None,
        collection_read=None,
    )


def _count_reductions(ast: ASTNode | None) -> int:
    return 0 if ast is None else len(reduction_calls(ast))


def _asts(value: Any, seen: set[int] | None = None) -> list[ASTNode]:
    """Every AST reachable from a compiled product (dataclasses, mappings, sequences)."""
    seen = set() if seen is None else seen
    if id(value) in seen:
        return []
    seen.add(id(value))
    if isinstance(value, ASTNode):
        return [value]
    found: list[ASTNode] = []
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for f in dataclasses.fields(value):
            found.extend(_asts(getattr(value, f.name), seen))
    elif isinstance(value, dict):
        for item in value.values():
            found.extend(_asts(item, seen))
    elif isinstance(value, list | tuple):
        for item in value:
            found.extend(_asts(item, seen))
    return found


def _reads(ast: ASTNode) -> set[str]:
    from townlet.world.expression.ast_nodes import read_paths

    return set(read_paths(ast))


def test_29_a_reducing_global_is_never_expanded(tmp_path: Path, universe: CompiledUniverse) -> None:
    profiles = universe.compiled_vfs_profiles
    sources = expression_sources([profiles.global_profile, profiles.agent_profile])
    reducing = [v.name for v in profiles.global_profile.variables if v.ast is not None and reduction_calls(v.ast)]
    assert set(reducing) == {f"g_{fn}" for fn in ar.FUNCTIONS} | {f"gi_{fn}" for fn in ar.NUMERIC} | {f"h_{n}" for n in ar.ADMITTED}
    for name in reducing:
        assert sources[name].stored_because is not None and sources[name].expansion is None, name

    # The three inlining consumers each read a reducing global; none receives a reduction it did not author.
    def consumers(pack: Path) -> None:
        ar.add_items(pack, when="g_max > 0.55")
        declare_no_effects(pack)
        ar.edit(
            pack / "affordances.yaml",
            lambda doc: doc["affordances"]["affordances"][0]["interactions"].update(on_start=[{"modify": "sink", "value": "g_sum"}]),
        )
        ar.edit(pack / "rules.yaml", lambda doc: doc["rules"]["rules"].append(ar.rule("reads_g", "rg", "g_mean + 0.0")))

    variant = _variant(
        tmp_path, declarations=[ar.var("sink", "agent", "scalar", 0.0), ar.var("rg", "global", "scalar", 0.0)], change=consumers
    )
    level = variant.get_level(ar.LEVEL)
    rules = level.transition_schedule.transition_rule_program.rules
    for compiled in rules:
        authored = compiled.authored_expression.ast
        assert _count_reductions(compiled.expression_ast) == _count_reductions(authored), compiled.rule_id
        assert _count_reductions(compiled.condition_ast) == _count_reductions(compiled.authored_condition_ast), compiled.rule_id
    reads_g = next(rule for rule in rules if rule.rule_id == "reads_g")
    assert "g_mean" in _reads(reads_g.expression_ast)
    actions = _asts(level.transition_schedule.action_write_program)
    commands = _asts(level.interactions)
    spawn = [rule.when_ast for rule in level.spawn_program.items if rule.when_ast is not None]
    assert actions and commands and spawn
    # Pack R's CHARGE writes a sink that reads the reducing global g_min: the compiled write reads it by name.
    (seen,) = [w for w in level.transition_schedule.action_write_program.writes if w.variable_id == "w_seen"]
    assert "g_min" in _reads(seen.expression_ast) and _count_reductions(seen.expression_ast) == 0
    for ast in (*actions, *commands, *spawn):
        assert _count_reductions(ast) == 0, ast
    assert any("g_sum" in _reads(ast) for ast in commands)
    assert "g_max" in _reads(spawn[0])


class _SpawnObserver(ar.Observer):
    """Per (step, world): did the item's periodic schedule fire, and did it spawn."""

    def __init__(self) -> None:
        self.rows: list[tuple[int, int, bool, int, float]] = []

    def before(self, env: Any, k: int) -> None:
        manager = env.item_manager
        original = manager.process_respawns
        record: dict[str, list] = {}

        def observed(current_tick: int, *, live: torch.Tensor) -> None:
            # The schedule fires in a world live on entry whose timer is due at the new instant.
            record["fired"] = [
                bool(live[w]) and current_tick >= manager.worlds[w].respawn_timers.get("token", current_tick + 1)
                for w in range(manager.num_worlds)
            ]
            record["before"] = [sum(manager.worlds[w].rule_spawn_counts.values()) for w in range(manager.num_worlds)]
            original(current_tick, live=live)
            record["after"] = [sum(manager.worlds[w].rule_spawn_counts.values()) for w in range(manager.num_worlds)]

        manager.process_respawns = observed
        self._record, self._original = record, original

    def after(self, env: Any, k: int, result: Any) -> None:
        env.item_manager.process_respawns = self._original
        g = env.vfs_registry.get("g_spawn", reader="engine").cpu()
        r = self._record
        for w in range(len(r["fired"])):
            self.rows.append((k, w, r["fired"][w], r["after"][w] - r["before"][w], float(g[w])))


SPAWN_THRESHOLD = ar.SWING_THRESHOLD
#: Per run, the least number of firing rows on each side of the predicate (measured on CPU: A 32 above,
#: 62 below; B 20 above, 98 below), and of firing rows whose predicate differs from the same world's at
#: the step before, where a read one step stale would spawn wrongly (measured: 16 in each run, all from
#: the energy swing that starts at ``SWING_FROM``).
MIN_EACH_SIDE = 15
MIN_FLIPS = 12


@pytest.mark.parametrize("device", DEVICES)
def test_30_a_spawn_predicate_reads_the_stored_reduction(tmp_path: Path, device: str) -> None:
    variant = _variant(
        tmp_path,
        declarations=[_global("g_spawn", "max_over(energy, where: true, empty: 0.0)")],
        change=lambda pack: ar.add_items(pack, when=f"g_spawn > {SPAWN_THRESHOLD}"),
    )
    for which in ("A", "B"):
        observer = _SpawnObserver()
        ar.run(variant, which, device, observer=observer)
        fired = [row for row in observer.rows if row[2]]
        above = sum(row[4] > SPAWN_THRESHOLD for row in fired)
        assert above >= MIN_EACH_SIDE and len(fired) - above >= MIN_EACH_SIDE, (which, above, len(fired) - above)
        holds = {(k, w): g > SPAWN_THRESHOLD for k, w, _, _, g in observer.rows}
        flips = sum((k - 1, w) in holds and holds[(k - 1, w)] != holds[(k, w)] for k, w, *_ in fired)
        assert flips >= MIN_FLIPS, (which, flips)
        for k, w, _, spawned, g in fired:
            assert spawned == int(g > SPAWN_THRESHOLD), (which, k, w, spawned, g)
        assert all(row[3] == 0 for row in observer.rows if not row[2]), "a spawn without a firing"


def _started_env(universe: CompiledUniverse, device: str) -> Any:
    env = create_world_environment(universe, level=ar.LEVEL, worlds=tuple(f"w{i}" for i in range(ar.N)), device=device)
    start_manual_episode(env, training_seed=7)
    return env


@pytest.mark.parametrize("device", DEVICES)
def test_31_a_domain_mark_raises_only_in_a_live_world(tmp_path: Path, device: str) -> None:
    variant = _variant(tmp_path, declarations=[_global("g_inv", "sum_over(1.0 / energy, where: true, empty: 0.0)")])
    energy = torch.tensor([0.5, 0.0, 0.25, 0.5], device=device)

    env = _started_env(variant, device)
    env.vfs_registry.set("energy", energy.clone(), writer="engine")
    with pytest.raises(ExpressionDomainError) as caught:
        env._evaluate_vfs_profiles()
    assert caught.value.worlds == (1,)

    env = _started_env(variant, device)
    env.vfs_registry.set("energy", energy.clone(), writer="engine")
    env.dones[1] = True
    before = env.vfs_registry.get("g_inv", reader="engine").clone()
    env._evaluate_vfs_profiles()
    after = env.vfs_registry.get("g_inv", reader="engine")
    assert bit_equal(after[1:2], before[1:2])
    assert bit_equal(after[2:3], 1.0 / energy[2:3])


@pytest.mark.parametrize("device", DEVICES)
def test_32_admitted_forms_equal_their_agent_expression_twins(universe: CompiledUniverse, device: str) -> None:
    a, b = traces(universe, device)
    for trace in (a, b):
        for k, snap in enumerate(trace):
            for name in ar.ADMITTED:
                assert bit_equal(snap[f"var:h_{name}"], snap[f"var:th_{name}"]), (k, name)


# --- C. Telescoping ----------------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_33_a_reducing_potential_telescopes(tmp_path: Path, device: str) -> None:
    potential = {"id": "phi", "kind": "potential", "value": "g_sum"}

    def with_potential(pack: Path) -> None:
        ar.edit(pack / "levels" / ar.LEVEL / "drive.yaml", lambda d: d["drive"]["shaping"].append(potential))

    variant = _variant(tmp_path, change=with_potential)
    potentials: list[torch.Tensor] = []
    stored: list[torch.Tensor] = []
    live_on_entry: list[torch.Tensor] = []

    class Phi(ar.Observer):
        def before(self, env: Any, k: int) -> None:
            if k == 0:
                stored.append(env.vfs_registry.get("g_sum", reader="engine").clone().cpu())
            live_on_entry.append((~env.dones).clone().cpu())

        def after(self, env: Any, k: int, result: Any) -> None:
            potentials.append(env._last_reward_terms["potentials"][0].clone().cpu())
            stored.append(env.vfs_registry.get("g_sum", reader="engine").clone().cpu())

    ar.run(variant, "A", device, observer=Phi())
    checked = 0
    for t in range(len(potentials)):
        # Step t+1 here is potentials[t]: Phi(s) at its entry; stored[t] is g after the step before it.
        for w in range(ar.N):
            if bool(live_on_entry[t][w]):
                assert bit_equal(potentials[t][w : w + 1], stored[t][w : w + 1]), (t, w)
                checked += 1
    assert checked > ar.N * 10


# --- D. World-0 differential --------------------------------------------------------------------


@pytest.mark.parametrize("device", DEVICES)
def test_34_world_zero_differential(universe: CompiledUniverse, device: str) -> None:
    a, b = traces(universe, device)
    assert ar.N >= 4 and ar.STEPS >= 40
    assert any(bool(snap["dones"][1:].any()) for snap in a[:-1]), "a world >= 1 must be done before the end"
    assert any(not bit_equal(x["obs"][0], y["obs"][0]) for x, y in zip(a, b, strict=True)), "world 0 must differ"
    variables = {name for name in a[0] if name.startswith("var:")}
    for site in ar.sites().values():
        assert {f"var:{v}" for v in site.values()} <= variables
    assert ar.differing(a, b) == []


@pytest.mark.parametrize("device", DEVICES)
def test_35_the_bite_precondition_holds_on_the_honest_runs(universe: CompiledUniverse, device: str) -> None:
    a, b = traces(universe, device)
    moved = ar.leak_steps(a, b, key=lambda fn: f"var:g_{fn}")
    assert set(moved) == set(ar.FUNCTIONS) and all(moved.values()), moved
    moved_int = ar.leak_steps(a, b, key=lambda fn: f"var:gi_{fn}")
    assert set(moved_int) == set(ar.NUMERIC) and all(moved_int.values()), moved_int
    # The construction behind it: world 0 strictly highest in A and strictly lowest in B at some instant;
    # a flag step false in every world >= 1 and one true in every world >= 1, world 0 differing at each.
    energy = [(x["var:energy"], y["var:energy"]) for x, y in zip(a, b, strict=True)]
    assert any(bool(ea[0] > ea[1:].max()) for ea, _ in energy)
    assert any(bool(eb[0] < eb[1:].min()) for _, eb in energy)
    flags = [(x["var:flag"], y["var:flag"]) for x, y in zip(a, b, strict=True)]
    assert any(not bool(fa[1:].any()) and bool(fa[0] != fb[0]) for fa, fb in flags)
    assert any(bool(fa[1:].all()) and bool(fa[0] != fb[0]) for fa, fb in flags)


def _leak(fn: str) -> Any:
    def kernel(operands: list, context: Any, nodes: tuple) -> torch.Tensor:
        value = operands[0].value
        if fn == "sum":
            return value.sum(dim=0, keepdim=True)
        if fn == "min":
            return value.amin(dim=0, keepdim=True)
        if fn == "max":
            return value.amax(dim=0, keepdim=True)
        if fn == "mean":
            return value.to(torch.float32).mean(dim=0, keepdim=True)
        if fn == "any":
            return value.any(dim=0, keepdim=True)
        return value.all(dim=0, keepdim=True)

    return kernel


@pytest.mark.parametrize("fn", list(ar.FUNCTIONS))
@pytest.mark.parametrize("device", DEVICES)
def test_36_the_differential_bites_a_batch_axis_leak(
    universe: CompiledUniverse, device: str, fn: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    a, b = traces(universe, device)
    assert ar.differing(a, b) == [], "the unpatched runs are the positive control"
    name = f"{fn}_over"
    honest = registry.FUNCTION_SPECS[name]
    monkeypatch.setitem(registry.FUNCTION_SPECS, name, dataclasses.replace(registry.FUNCTION_SPECS[name], eval_fn=_leak(fn)))
    leaked_a, leaked_b = ar.run(universe, "A", device), ar.run(universe, "B", device)
    found = ar.differing(leaked_a, leaked_b)
    assert found
    sites = [ar.sites()[fn]] + ([ar.sites()[f"i{fn}"]] if fn in ar.NUMERIC else [])
    for site in sites:
        for kind, variable in site.items():
            assert any(n == f"var:{variable}" and w >= 1 for _, n, w in found), (fn, kind, variable)
    monkeypatch.undo()
    assert registry.FUNCTION_SPECS[name] is honest, "the patch is undone"


STEP_STATE = {
    "completed": 'where(completed("station"), 1.0, 0.0)',
    "interacted": 'where(interacted("station"), 1.0, 0.0)',
    "progress": 'interaction_progress("station")',
    "acted": 'where(acted("CHARGE"), 1.0, 0.0)',
}


@pytest.mark.parametrize("device", DEVICES)
def test_a_global_target_rule_reduces_this_steps_interactions_and_actions(tmp_path: Path, device: str) -> None:
    """Regression: the per-world rule frame is served interactions and actions, so a global-target rule
    over them runs and equals its agent-target twin (the affordance-target form refuses at compile)."""
    declarations = [ar.var(f"{p}_{fn}", scope, "scalar", 0.0) for fn in STEP_STATE for p, scope in (("xg", "global"), ("xt", "agent"))]

    def rules(pack: Path) -> None:
        def add(doc: dict) -> None:
            for fn, arg in STEP_STATE.items():
                for target, value in ((f"xg_{fn}", ar.call("sum", arg)), (f"xt_{fn}", arg)):
                    doc["rules"]["rules"].append({**ar.rule(f"r_{target}", target, value), "phase": "after_interactions"})

        ar.edit(pack / "rules.yaml", add)

    variant = _variant(tmp_path, declarations=declarations, change=rules)
    trace = ar.run(variant, "A", device)
    for k, snap in enumerate(trace[1:], start=1):
        for fn in STEP_STATE:
            assert bit_equal(snap[f"var:xg_{fn}"], snap[f"var:xt_{fn}"]), (k, fn)
    assert any(bool(snap["var:xg_acted"].any()) for snap in trace), "CHARGE is acted in some step"


# --- E. The artifact -----------------------------------------------------------------------------


def test_39_pack_r_round_trips_and_a_stale_artifact_is_refused(tmp_path: Path, universe: CompiledUniverse) -> None:
    path = tmp_path / "universe.msgpack"
    universe.save_to_cache(path)
    restored = CompiledUniverse.load_from_cache(path)
    assert universe.vfs_history_spec, "pack R reads lag(energy, 1)"
    for field in dataclasses.fields(CompiledUniverse):
        if field.name != "_all_levels":
            assert getattr(restored, field.name) == getattr(universe, field.name), field.name
    for level_name, level in universe.all_levels.items():
        again = restored.all_levels[level_name]
        for field in dataclasses.fields(CompiledUniverse.LevelMetadata):
            x, y = getattr(level, field.name), getattr(again, field.name)
            if field.name == "substrate":
                assert type(x) is type(y) and vars(x) == vars(y)
            elif field.name == "transition_schedule":
                assert identity(x) == identity(y)
            else:
                assert x == y, field.name
    payload = universe.to_dict()
    assert payload["compiled_schema_version"] == COMPILED_SCHEMA_VERSION
    payload["compiled_schema_version"] = f"stale-{COMPILED_SCHEMA_VERSION}"
    with pytest.raises(ValueError, match="Compiled universe schema mismatch"):
        CompiledUniverse.from_dict(payload)


def test_reducing_globals_in_pack_r_are_unexposed_sinks(universe: CompiledUniverse) -> None:
    """Pack R's fixture contract: every reduction output and twin is unexposed (no token, no twins refusal)."""
    level = universe.get_level(ar.LEVEL)
    exposed = {v.id for v in level.vfs_variables if v.exposed_to}
    assert not exposed, exposed


def test_filtered_globals_and_rules_follow_agent_masks_and_frozen_worlds_after_reload(tmp_path: Path) -> None:
    # The fallback is declared after its consumer so it must be a dependency of the expression.
    def change(pack: Path) -> None:
        def add(doc: dict) -> None:
            doc["rules"]["rules"].append(ar.rule("filtered", "filtered_rule", "min_over(energy, where: flag, empty: -3.0)"))

        ar.edit(pack / "rules.yaml", add)

    variant = _variant(
        tmp_path,
        declarations=[
            _global("filtered", "mean_over(energy, where: flag and energy > 0.0, empty: backup)"),
            _global("backup", "tick + 8.0"),
            ar.var("filtered_rule", "global", "scalar", 0.0),
        ],
        change=change,
    )
    path = tmp_path / "filtered.msgpack"
    variant.save_to_cache(path)
    env = create_world_environment(CompiledUniverse.load_from_cache(path), level=ar.LEVEL, worlds=("a", "b", "c", "d"), device="cpu")
    _, step = start_manual_episode(env, training_seed=7)

    def read(name: str) -> list:
        return env.vfs_registry.get(name, reader="engine").tolist()

    assert read("filtered") == [8.0] * 4
    step(torch.tensor([env.action_ids[name] for name in ("SET_FLAG", "WAIT", "END", "SET_FLAG")]))
    assert read("filtered") == [0.5, 9.0, 9.0, 0.5]
    assert read("filtered_rule") == [0.5, -3.0, -3.0, 0.5]
    step(torch.tensor([env.action_ids[name] for name in ("CLEAR_FLAG", "SET_FLAG", "WAIT", "WAIT")]))
    assert read("filtered") == [10.0, 0.5, 9.0, 0.5]
    assert read("filtered_rule") == [-3.0, 0.5, -3.0, 0.5]


@pytest.mark.parametrize("device", DEVICES)
def test_inlined_scalar_reads_match_profile_float32_storage_before_arithmetic_and_reductions(tmp_path: Path, device: str) -> None:
    # 2**24 + 1 rounds to 2**24 in storage. Subtracting 2**24 exposes an integer that escaped the conversion.
    pack = ar.build(tmp_path / "scalar_storage", reductions=False)
    cases = {
        "mean_candidate": "mean_over(where(flag, 16777217, 16777217), where: true, empty: fallback) - 16777216",
        "mean_empty": "mean_over(where(flag, 1, 2), where: false, empty: large) - 16777216",
        "direct": "large - 16777216",
        "nested": "twice - 33554432",
        "fractional": "fractional + 0.25",
    }
    for fn in ("sum", "min", "max"):
        cases[fn] = f"{fn}_over(where(flag, large, large), where: true, empty: fallback) - 16777216"
        cases[f"{fn}_reciprocal"] = f"{fn}_over(where(flag, 3, 2) + fallback, where: true, empty: fallback) ** -1"
        cases[f"{fn}_empty"] = f"{fn}_over(energy, where: false, empty: large) - 16777216"
    declarations = [
        _global("fallback", "0"),
        _global("large", "16777217"),
        _global("twice", "large + large"),
        _global("fractional", "0.25"),
    ]
    rules = []
    for name, expression in cases.items():
        declarations.extend([_global(f"profile_{name}", expression), ar.var(f"rule_{name}", "global", "scalar", 0.0)])
        rules.append(ar.rule(f"read_{name}", f"rule_{name}", expression))
    append_members(pack, declarations)
    ar.edit(pack / "rules.yaml", lambda d: d["rules"]["rules"].extend(rules))
    compiled = UniverseCompiler().compile(pack, use_cache=False)
    cache = tmp_path / "scalar_storage.msgpack"
    compiled.save_to_cache(cache)
    for universe in (compiled, CompiledUniverse.load_from_cache(cache)):
        env = create_world_environment(universe, level=ar.LEVEL, worlds=("a", "b"), device=device)
        _, step = start_manual_episode(env, training_seed=7)
        step(torch.tensor([env.action_ids["WAIT"], env.action_ids["SET_FLAG"]], device=device))

        def read(prefix: str) -> dict[str, list]:
            return {name: env.vfs_registry.get(f"{prefix}_{name}", reader="engine").tolist() for name in cases}

        expected = {name: [0.5 if name == "fractional" else 0.0] * 2 for name in cases}
        for fn in ("sum", "min", "max"):
            expected[f"{fn}_reciprocal"] = [0.5, torch.tensor(1.0 / 3.0, dtype=torch.float32).item()]
        assert read("profile") == expected
        assert read("rule") == expected
