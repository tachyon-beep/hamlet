"""Shared helpers for building temporary config packs in tests."""

from __future__ import annotations

import shutil
from collections.abc import Callable
from pathlib import Path

import yaml

from tests.test_townlet._fixtures.declaration_docs import editable_level_document_path, level_document_path
from tests.test_townlet.unit.config.fixtures import CONFIGS_DIR

# Experiment/root-level files for the test pack skeleton.
TOP_LEVEL_FILES = [
    "experiment.yaml",
    "evaluation.yaml",
    "stratum.yaml",
    "functions.yaml",
    "movement.yaml",
    "groups.yaml",
    "actions.yaml",
    "brain.yaml",
    "effects.yaml",
    "variables.yaml",
    "items.yaml",
]

# Level-local files.
LEVEL_FILES = [
    "arena.yaml",
    "affordances.yaml",
    "level.yaml",
    "drive.yaml",
    "learner.yaml",
    "measures.yaml",
    "run.yaml",
    "evaluation.yaml",
    "rules.yaml",
    "terminals.yaml",
]
LEVEL_CONTROL_FAMILIES = ("learner", "run", "evaluation", "level")

# Source skeletons: test experiment + level template.
EXPERIMENT_SRC = CONFIGS_DIR / "test" / "model_config"
LEVEL_TEMPLATE_SRC = CONFIGS_DIR / "test" / "model_config" / "levels" / "L0_test"

TEMPLATE_CURIOSITY_SCOPE = "per_world"

# Single-level test packs use this level name (matches experiment.yaml in the skeleton).
TEST_LEVEL_NAME = "L0_test"


def _copy_top_level_files(dest_dir: Path) -> None:
    """Copy experiment-level YAMLs into the destination config directory."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    for filename in TOP_LEVEL_FILES:
        src = EXPERIMENT_SRC / filename
        if not src.exists():
            raise FileNotFoundError(f"Required test config file '{filename}' missing in {EXPERIMENT_SRC}")
        shutil.copy(src, dest_dir / filename)


def _copy_level_support_files(level_dir: Path) -> None:
    """Copy the level's authored declarations."""
    level_dir.mkdir(parents=True, exist_ok=True)
    for filename in LEVEL_FILES:
        src = LEVEL_TEMPLATE_SRC / filename
        if not src.exists():
            raise FileNotFoundError(f"Required level file '{filename}' missing in {LEVEL_TEMPLATE_SRC}")
        shutil.copy(src, level_dir / filename)
    # Built packs run the curiosity scope every shipped level declares; the skeleton level declares `shared`.
    learner_path = level_dir / "learner.yaml"
    learner = yaml.safe_load(learner_path.read_text())
    learner["learner"]["intrinsic"]["scope"] = TEMPLATE_CURIOSITY_SCOPE
    learner_path.write_text(yaml.safe_dump(learner, sort_keys=False))


def read_level_documents(level_dir: Path) -> dict:
    """Load each level control under its actual authoring family name."""
    return {
        family: yaml.safe_load(level_document_path(level_dir, f"{family}.yaml").read_text())[family] for family in LEVEL_CONTROL_FAMILIES
    }


def write_level_documents(level_dir: Path, documents: dict) -> None:
    """Write updated level controls to their own declaration files."""
    unknown = documents.keys() - set(LEVEL_CONTROL_FAMILIES)
    if unknown:
        raise ValueError(f"Unknown level control families: {sorted(unknown)}")
    for family, payload in documents.items():
        (level_dir / f"{family}.yaml").write_text(yaml.safe_dump({family: payload}, sort_keys=False))


def _get_level_dir(config_dir: Path) -> Path:
    """Resolve the level directory of a single-level pack built by ``prepare_config_dir``."""
    return config_dir / "levels" / TEST_LEVEL_NAME


def prepare_config_dir(tmp_path: Path, modifier: Callable[[dict], None] | None = None, name: str = "config") -> Path:
    """Prepare a config pack with an optional callback over the level control families."""
    config_dir = tmp_path / name
    config_dir.mkdir()

    _copy_top_level_files(config_dir)

    level_dir = config_dir / "levels" / TEST_LEVEL_NAME
    _copy_level_support_files(level_dir)

    if modifier is not None:
        mutate_level_documents(level_dir, modifier)

    return config_dir


def mutate_level_documents(level_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Edit the level's native declaration payloads in one test callback."""
    documents = read_level_documents(level_dir)
    mutator(documents)
    write_level_documents(level_dir, documents)


def mutate_brain_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load brain.yaml, apply mutator, and write back."""
    brain_yaml = config_dir / "brain.yaml"
    data = yaml.safe_load(brain_yaml.read_text())["brain"]
    mutator(data)
    with open(brain_yaml, "w") as handle:
        yaml.safe_dump({"brain": data}, handle, sort_keys=False)


def mutate_stratum_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load stratum.yaml, apply mutator, and write back."""
    stratum_yaml = config_dir / "stratum.yaml"
    data = yaml.safe_load(stratum_yaml.read_text())
    mutator(data)
    with open(stratum_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def mutate_level_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load the test level's level.yaml, apply mutator, and write back."""
    level_dir = _get_level_dir(config_dir)
    level_yaml = level_dir / "level.yaml"
    data = yaml.safe_load(level_yaml.read_text())
    mutator(data)
    with open(level_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def mutate_arena_yaml(level_dir: Path, mutator: Callable[[dict], None]) -> None:
    path = editable_level_document_path(level_dir, "arena.yaml")
    document = yaml.safe_load(path.read_text())
    mutator(document["arena"])
    path.write_text(yaml.safe_dump(document, sort_keys=False))


def use_fixed_survival_arena(level_dir: Path) -> None:
    """Install the fixed survival map for tests that exercise a fixed spawn regime."""
    cells = {
        "EAT": [2, 2],
        "SLEEP": [0, 0],
        "WORK": [4, 4],
        "SHOWER": [1, 1],
        "EXERCISE": [6, 6],
        "SOCIALIZE": [3, 3],
        "MEDITATE": [2, 6],
        "DRINK_WATER": [2, 2],
        "BRUSH_TEETH": [1, 1],
        "LAUNDRY": [5, 1],
        "COOK": [2, 2],
        "CLEAN_HOUSE": [4, 2],
        "ENTERTAINMENT": [6, 2],
        "DOCTOR": [7, 4],
    }

    def set_fixed(arena):
        placements = arena["placement"]["affordances"]
        for name in placements:
            placements[name] = {"type": "fixed", "at": cells[name]}
        arena["spawn"]["avoid_affordances"] = False

    mutate_arena_yaml(level_dir, set_fixed)


def mutate_learner_yaml(config_dir: Path, mutator: Callable[[dict], None]) -> None:
    """Load the test level's learner.yaml, apply mutator, and write back."""
    level_dir = _get_level_dir(config_dir)
    learner_yaml = level_dir / "learner.yaml"
    data = yaml.safe_load(learner_yaml.read_text())
    mutator(data)
    with open(learner_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def copy_config_pack(src_dir: Path, tmp_path: Path, name: str = "pack") -> Path:
    """Copy a whole shipped config pack into tmp_path so a test can mutate it.

    The other helpers here build a synthetic single-level pack from the
    `configs/test/model_config` skeleton. Some behaviour is only reachable in a
    real multi-level pack (temporal mechanics live in L3), so those tests copy
    the shipped pack and re-parameterize it rather than reconstructing one.
    """
    dest = tmp_path / name
    shutil.copytree(src_dir, dest)
    return dest


def mutate_affordances_yaml(
    config_dir: Path,
    mutator: Callable[[dict], None],
    *,
    level_name: str | None = None,
) -> None:
    """Load a level's affordances.yaml, apply mutator, and write back.

    `level_name` selects the level in a multi-level pack; it defaults to the
    test level, matching the other mutators. Note that the affordance
    *vocabulary* is cross-validated against groups.yaml — the compiler
    rejects an added or renamed affordance with AFFORDANCE_VOCAB_MISMATCH — so
    a mutator may change an affordance's parameters but must not change the set
    of names.
    """
    level_dir = (config_dir / "levels" / level_name) if level_name else _get_level_dir(config_dir)
    affordances_yaml = editable_level_document_path(level_dir, "affordances.yaml")
    if not affordances_yaml.exists():
        raise FileNotFoundError(f"affordances.yaml not found in {level_dir}")
    data = yaml.safe_load(affordances_yaml.read_text())
    mutator(data)
    with open(affordances_yaml, "w") as handle:
        yaml.safe_dump(data, handle, sort_keys=False)


def authored_terminal_ids(level_dir: Path) -> list[str]:
    """The ids of the terminals ``level_dir`` authors (its own ``terminals.yaml``, else its pack's)."""
    path = level_document_path(level_dir, "terminals.yaml")
    if not path.exists():
        return []
    return yaml.safe_load(path.read_text())["terminals"]["stops"]


def terminal_pay_terms(level_dir: Path, value: str = "0.0") -> list[dict[str, str]]:
    """A ``value`` terminal term for each terminal ``level_dir`` authors.

    Use these to keep a pack’s explicit payments when replacing its extrinsic terms.
    """
    return [
        {"id": f"{terminal}_pay", "kind": "terminal", "weight": "1.0", "terminal": terminal, "when": "true", "value": value}
        for terminal in authored_terminal_ids(level_dir)
    ]


def _level_rules(level_dir: Path) -> tuple[Path, dict]:
    """The level's own ``rules.yaml``, materialized from the pack default (or empty) when it inherits."""
    local = level_dir / "rules.yaml"
    if not local.exists() and not level_document_path(level_dir, "rules.yaml").exists():
        local.write_text(yaml.safe_dump({"rules": {"version": "1.0", "rules": []}}, sort_keys=False))
    path = editable_level_document_path(level_dir, "rules.yaml")
    return path, yaml.safe_load(path.read_text())


def set_meter_tick_rule(level_dir: Path, meter: str, expression: str | None) -> None:
    """Make ``meter``'s per-tick rule write ``expression``; ``None`` removes the rule.

    A meter's per-tick drain and recovery is the authored ``tick`` rule ``tick_<meter>`` on it. The
    level's own ``rules.yaml`` is edited, materialized first from the pack default when the level
    inherits it; a missing rule is appended.
    """
    writes = None if expression is None else [{"variable_id": meter, "expression": expression, "composition": "overwrite"}]
    _set_meter_tick_writes(level_dir, meter, writes)


def _set_meter_tick_writes(level_dir: Path, meter: str, writes: list[dict] | None) -> None:
    path, data = _level_rules(level_dir)
    rules = data["rules"]["rules"]
    index = next((i for i, rule in enumerate(rules) if rule["id"] == f"tick_{meter}"), None)
    if writes is None:
        if index is not None:
            del rules[index]
    else:
        for write in writes:
            write.update(condition=None, clamp=None, phase=None, priority=None, telemetry_label=None)
        rule = {"id": f"tick_{meter}", "priority": None, "phase": "tick", "condition": None, "writes": writes}
        if index is None:
            rules.append(rule)
        else:
            rules[index] = rule
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def set_meter_tick_rates(level_dir: Path, meter: str, *, passive: float, natural: float) -> None:
    """Author ``meter`` draining by ``passive`` and recovering by ``natural`` every tick, as the
    shipped packs do: ``additive_delta`` writes of ``-passive`` and ``+natural`` (a zero rate
    writes nothing; both zero removes the rule)."""
    deltas = [delta for delta in (-passive, natural) if delta]
    writes = [
        {"variable_id": meter, "expression": f"({delta!r})" if delta < 0 else repr(delta), "composition": "additive_delta"}
        for delta in deltas
    ]
    _set_meter_tick_writes(level_dir, meter, writes or None)


def drop_meter_tick_drain(level_dir: Path, meter: str) -> None:
    """Remove ``meter``'s per-tick drain and keep its recovery: of the ``tick_<meter>`` rule's
    literal ``additive_delta`` writes, only the positive ones stay (none left removes the rule)."""
    _, data = _level_rules(level_dir)
    rule = next((rule for rule in data["rules"]["rules"] if rule["id"] == f"tick_{meter}"), None)
    if rule is None:
        return
    kept = []
    for write in rule["writes"]:
        if write["composition"] != "additive_delta":
            raise ValueError(f"tick_{meter} write is not an additive delta: {write!r}")
        if float(str(write["expression"]).strip("()")) > 0:
            kept.append(dict(write))
    _set_meter_tick_writes(level_dir, meter, kept or None)


ACTION_COST_RULES = {"move_cost": "acted_movement()", "interact_cost": 'acted("INTERACT")'}


def set_meter_action_costs(level_dir: Path, meter: str, *, move: float, interact: float) -> None:
    """Author ``meter`` paying ``move`` on every chosen move and ``interact`` on every INTERACT.

    A cost of acting is the ``after_movement`` rule ``move_cost`` (on ``acted_movement()``) or
    ``interact_cost`` (on ``acted("INTERACT")``), one additive write per meter. A zero cost
    drops the meter's write, and a rule left with none is removed.
    """
    path, data = _level_rules(level_dir)
    rules = data["rules"]["rules"]
    for position, (rule_id, amount) in enumerate((("move_cost", move), ("interact_cost", interact))):
        index = next((i for i, rule in enumerate(rules) if rule["id"] == rule_id), None)
        if index is None:
            rule = {"id": rule_id, "priority": None, "phase": "after_movement", "condition": ACTION_COST_RULES[rule_id], "writes": []}
            rules.insert(min(position, len(rules)), rule)
            index = rules.index(rule)
        writes = [write for write in rules[index]["writes"] if write["variable_id"] != meter]
        if amount:
            write = {"variable_id": meter, "expression": f"({-amount!r})", "composition": "additive_delta"}
            write.update(condition=None, clamp=None, phase=None, priority=None, telemetry_label=None)
            writes.append(write)
        if writes:
            rules[index]["writes"] = writes
        else:
            del rules[index]
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def authored_rules_path(pack: Path) -> Path:
    """The ``rules`` declaration a test's added rules belong in: the pack's, else the one level that
    declares its own, else a new pack-scope one. A level that declares ``rules`` replaces the pack's
    whole, so a rule added at pack scope never reaches it."""
    if (pack / "rules.yaml").exists():
        return pack / "rules.yaml"
    owned = sorted((pack / "levels").glob("*/rules.yaml"))
    if len(owned) > 1:
        raise ValueError(f"{pack} has no pack-scope rules and {len(owned)} levels declare their own: name the level")
    return owned[0] if owned else pack / "rules.yaml"


def append_rules(pack: Path, rules: list[dict] | tuple[dict, ...], path: Path | None = None) -> Path:
    """Add ``rules`` after the rules the pack already authors (its meter dynamics); returns the file.

    ``path`` names the declaration to extend; by default, :func:`authored_rules_path`.
    """
    path = authored_rules_path(pack) if path is None else path
    document = yaml.safe_load(path.read_text()) if path.exists() else {"rules": {"version": "1.0", "rules": []}}
    document["rules"]["rules"] = [*document["rules"]["rules"], *rules]
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return path


def pay_unpaid_terminals(drive: dict, level_dir: Path, value: str = "0.0") -> None:
    """Append to ``drive`` (a ``drive`` payload) a ``value`` terminal term for each terminal
    ``level_dir`` authors that no term of ``drive`` pays yet. A drive whose terms are not lists
    (an old shape a test expects refused) is left as it is."""
    if not isinstance(drive.get("extrinsic"), list) or not isinstance(drive.get("shaping"), list):
        return
    paid = {term.get("terminal") for term in [*drive["extrinsic"], *drive["shaping"]]}
    drive["extrinsic"] = [*drive["extrinsic"], *(term for term in terminal_pay_terms(level_dir, value) if term["terminal"] not in paid)]


def cascade_rule(source: str, target: str, *, threshold: float, strength: float, bounds: tuple[float, float]) -> dict:
    """The ``after_tick`` rule that drains ``target`` by up to ``strength`` while ``source`` is below
    ``threshold``, in proportion to the shortfall, held to ``target``'s ``bounds``."""
    write = {"variable_id": target, "expression": f"{-strength!r} * (({threshold!r} - {source}) / {threshold!r})"}
    write.update(composition="additive_delta", condition=None, clamp=list(bounds), phase=None, priority=None, telemetry_label=None)
    return {
        "id": f"cascade_{source}_to_{target}",
        "priority": None,
        "phase": "after_tick",
        "condition": f"{source} < {threshold!r}",
        "writes": [write],
    }


def drop_lethal_terminals(level_dir: Path) -> None:
    """Remove the terminals ``level_dir`` authors at its meters' bounds (``*_lethal_min`` and
    ``*_lethal_max``) and the drive terms that pay them, so a world outlives its meters."""
    lethal = ("_lethal_min", "_lethal_max")
    terminals_path = editable_level_document_path(level_dir, "terminals.yaml")
    terminals = yaml.safe_load(terminals_path.read_text())
    kept = [condition for condition in terminals["terminals"]["conditions"] if not condition["id"].endswith(lethal)]
    dropped = {condition["id"] for condition in terminals["terminals"]["conditions"]} - {condition["id"] for condition in kept}
    if kept:
        terminals["terminals"]["conditions"] = kept
        terminals["terminals"]["stops"] = [name for name in terminals["terminals"]["stops"] if name not in dropped]
        terminals_path.write_text(yaml.safe_dump(terminals, sort_keys=False))
    else:
        if (level_dir.parent.parent / "terminals.yaml").exists():
            raise ValueError(f"{level_dir} would inherit its pack's terminals once its own are all dropped")
        terminals_path.unlink()
    drive_path = editable_level_document_path(level_dir, "drive.yaml")
    drive = yaml.safe_load(drive_path.read_text())
    for ledger in ("extrinsic", "shaping"):
        drive["drive"][ledger] = [term for term in drive["drive"][ledger] if term.get("terminal") not in dropped]
    drive_path.write_text(yaml.safe_dump(drive, sort_keys=False))
