"""A curiosity change is reported and never decides whether a policy can move (q59)."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from itertools import product
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.curiosity import declare_intrinsic, set_transfer_curiosity
from tests.test_townlet.regressions.bac.test_transfer_meanings import LEVEL, _copy, _identity
from townlet.config.world_roster import canonical_hash
from townlet.demo.policy_transfer import PolicyTransfer
from townlet.demo.run_identity import transfer_report_path
from townlet.demo.runner import DemoRunner
from townlet.population.vectorized import VectorizedPopulation
from townlet.training.checkpoint_utils import load_checkpoint_for_mode
from townlet.training.reward_identity import learner_reward_parameters
from townlet.training.transfer import MeaningChange, TransferIdentity, _changes, _heads, describe_changes
from townlet.universe.compiler import UniverseCompiler

LEVEL_DIR = f"levels/{LEVEL}"
HOURS = "time_in_window(tick, 9, 17)"
KINDS = [("none", "shared"), *product(("rnd", "adaptive_rnd", "count_based", "icm"), ("shared", "per_world"))]


def _name(kind: tuple[str, str]) -> str:
    return "none" if kind[0] == "none" else "-".join(kind)


def _edit(pack: Path, change: Callable[[dict], object]) -> None:
    """Change any of the level's declarations, each under its own wrapper."""
    documents = {path: yaml.safe_load(path.read_text()) for path in sorted((pack / LEVEL_DIR).glob("*.yaml"))}
    change({wrapper: body for document in documents.values() for wrapper, body in document.items()})
    for path, document in documents.items():
        path.write_text(yaml.safe_dump(document, sort_keys=False))


def _curious(tmp_path: Path, name: str, kind: tuple[str, str], *edits: tuple[str, Callable[[dict], object]]) -> Path:
    """The transfer pack with one kind of curiosity. Every pack measures the same progress, which only one kind follows."""
    pack = _copy(tmp_path, name, *edits)
    strategy, scope = kind
    set_transfer_curiosity(pack / LEVEL_DIR, scope)

    def declare(data: dict) -> None:
        data["learner"]["intrinsic"] = declare_intrinsic(strategy, scope=scope).model_dump()

    _edit(pack, declare)
    return pack


def _settings(kind: tuple[str, str]) -> dict[str, object]:
    found: dict[str, object] = {}

    def visit(path: str, value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                visit(f"{path}.{key}", child)
        else:
            found[path] = value

    visit("learner.intrinsic", declare_intrinsic(kind[0], scope=kind[1]).model_dump())
    return found


def _differences(source: tuple[str, str], target: tuple[str, str]) -> dict[str, tuple[object, object]]:
    before, after = _settings(source), _settings(target)
    fields = before.keys() | after.keys()
    return {field: (before.get(field), after.get(field)) for field in fields if before.get(field) != after.get(field)}


def _dispositions(source: TransferIdentity, target: TransferIdentity) -> set[str]:
    return {head.disposition for head in _heads(source, target)}


def _changed(source: TransferIdentity, target: TransferIdentity) -> dict[str, tuple[object, object]]:
    return {entry.field: (entry.before, entry.after) for entry in _changes(source, target)}


# ------------------------------------------------------------------------------ what decides


def test_no_kind_or_scope_of_curiosity_decides_and_each_setting_is_named(tmp_path) -> None:
    found = {kind: _identity(_curious(tmp_path, _name(kind), kind)) for kind in KINDS}
    for source, target in product(KINDS, KINDS):
        assert _dispositions(found[source], found[target]) == {"matched"}, (source, target)
        assert _changed(found[source], found[target]) == _differences(source, target), (source, target)


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("rnd_config", "learning_rate"), 0.01),
        (("rnd_config", "feature_dim"), 6),
        (("adaptive_config", "target"), 3.0),
        (("base_weight",), 0.5),
        (("initial_weight",), 0.7),
        (("weight",), "where(energy > 0.2, 1.0, 0.0)"),
    ],
    ids=lambda value: ".".join(value) if isinstance(value, tuple) else "",
)
def test_one_changed_setting_is_the_only_thing_reported(tmp_path, path, value) -> None:
    before = _identity(_curious(tmp_path, "donor", ("adaptive_rnd", "shared")))
    pack = _curious(tmp_path, "recipient", ("adaptive_rnd", "shared"))
    old = []

    def change(data: dict) -> None:
        block = data["learner"]["intrinsic"]
        for key in path[:-1]:
            block = block[key]
        old.append(block[path[-1]])
        block[path[-1]] = value

    _edit(pack, change)
    after = _identity(pack)
    assert _dispositions(before, after) == {"matched"}
    assert _changed(before, after) == {".".join(("learner.intrinsic", *path)): (old[0], value)}


def _wage(data: dict) -> None:
    data["drive"]["extrinsic"][0]["value"] = "0.02"


def _payout(data: dict) -> None:
    data["drive"]["delivery"] = "extrinsic + shaping"


def _novelty_at_a_stop(data: dict) -> None:
    data["drive"]["novelty"] = "live"


def _clipped(data: dict) -> None:
    data["learner"]["reward_transform"] = {"type": "clip", "min": -1.0, "max": 1.0}


@pytest.mark.parametrize("change", [_wage, _payout, _novelty_at_a_stop, _clipped])
def test_a_changed_drive_or_target_transform_still_refuses_beside_a_curiosity_change(tmp_path, change) -> None:
    donor = _identity(_curious(tmp_path, "donor", ("rnd", "shared")))
    pack = _curious(tmp_path, "recipient", ("none", "shared"))
    _edit(pack, change)
    assert _dispositions(donor, _identity(pack)) == {"reward_mismatch"}


def _potential(data: dict) -> None:
    data["drive"]["shaping"].append({"id": "full", "kind": "potential", "value": "energy"})


@pytest.mark.parametrize("paid", [False, True], ids=["without-potential", "with-potential"])
def test_a_changed_discount_refuses_only_where_a_potential_pays_it(tmp_path, paid) -> None:
    found = []
    for gamma in (0.99, 0.5):
        pack = _curious(tmp_path, str(gamma), ("rnd", "shared"))
        if paid:
            _edit(pack, _potential)
        _edit(pack, lambda data, gamma=gamma: data["learner"]["algorithm"].update(gamma=gamma))
        found.append(_identity(pack))
    assert _dispositions(*found) == {"reward_mismatch" if paid else "matched"}
    assert _changed(*found) == {"learner.algorithm.gamma": (0.99, 0.5)}


# ---------------------------------------------------------------------------- the day length


def _formula(name: str, kind: str, expression: str) -> dict:
    return {
        "id": name,
        "type": kind,
        "lifetime": "tick",
        "expression": expression,
        "initial_value": False if kind == "bool" else 0.0,
        "bounds": None,
        "readable_by": ["engine"],
        "writable_by": ["engine"],
        "exposed_to": [],
    }


def _term(**fields: str) -> Callable[[dict], None]:
    def add(data: dict) -> None:
        term = {"id": "hourly", "kind": "step", "eligibility": "live", "when": "true", "value": "1.0", "weight": "1.0"}
        data["drive"]["extrinsic"].append({**term, **fields})

    return add


def _follow(data: dict) -> None:
    data["learner"]["intrinsic"]["weight"] = "where(open_now, 1.0, 0.0)"


def _weigh(data: dict) -> None:
    data["learner"]["intrinsic"]["weight"] = f"where({HOURS}, 1.0, 0.0)"


def _closing(data: dict) -> None:
    data["terminals"]["conditions"].append({"id": "closing", "when": "time_in_window(tick, 17, 9)"})
    data["terminals"]["stops"].append("closing")


def _all(*changes: Callable[[dict], None]) -> Callable[[dict], None]:
    def apply(data: dict) -> None:
        for change in changes:
            change(data)

    return apply


OPEN = _formula("open_now", "bool", HOURS)
BUSY = _formula("busy", "scalar", "where(open_now, 0.5, 0.0)")
#: A name says nothing. This formula ignores the clock.
DECOY = _formula("time_in_window_day_length", "scalar", "0.5")
OPEN_FUNCTION = {
    "name": "open_at",
    "parameters": {"start": "int"},
    "returns": "bool",
    "writes": [],
    "body": [{"return": "time_in_window(tick, start, 17)"}],
}

#: By case: the terms that read the day length, and the change that declares them.
READERS: dict[str, tuple[tuple[str, ...], Callable[[dict], None]]] = {
    "when": (("hourly",), _term(when=HOURS)),
    "value": (("hourly",), _term(value=f"where({HOURS}, 1.0, 0.0)")),
    "weight": (("hourly",), _term(weight=f"where({HOURS}, 1.0, 0.0)")),
    "potential": (
        ("phase",),
        lambda d: d["drive"]["shaping"].append({"id": "phase", "kind": "potential", "value": f"where({HOURS}, 1.0, 0.0)"}),
    ),
    "function": (("hourly",), _term(when="open_at(9)")),
    "formula": (("hourly",), _term(when="open_now")),
    "formula of a formula": (("hourly",), _term(value="busy")),
    "event": (("hourly",), _all(_closing, _term(when="rose.closing"))),
    "stop": (
        ("late",),
        _all(
            _closing,
            lambda d: d["drive"]["extrinsic"].append(
                {"id": "late", "kind": "terminal", "terminal": "closing", "when": "true", "value": "1.0", "weight": "1.0"}
            ),
        ),
    ),
    "drive and curiosity": (("hourly",), _all(_weigh, _term(when=HOURS))),
    "nothing": ((), lambda d: None),
    "curiosity alone": ((), _weigh),
    "curiosity through a formula": ((), _follow),
    "a clock name that reads no clock": ((), _term(value="time_in_window_day_length")),
    "a clock that nobody pays for": ((), _closing),
}


def _timed(tmp_path: Path, name: str, day: int, change: Callable[[dict], None], *, formulas: tuple[dict, ...]) -> Path:
    pack = _curious(
        tmp_path,
        name,
        ("rnd", "shared"),
        ("stratum.yaml", lambda d: d["stratum"].update(temporal_support="enabled")),
        ("variables.yaml", lambda d: d["variables"]["declarations"].extend(formulas)),
        ("functions.yaml", lambda d: d["functions"]["functions"].append(OPEN_FUNCTION)),
    )
    _edit(pack, lambda d: d["level"].update(active_temporal=True, day_length=day))
    _edit(pack, change)
    return pack


@pytest.mark.parametrize("case", READERS)
def test_a_day_length_refuses_only_where_a_drive_term_reads_it(tmp_path, case) -> None:
    readers, change = READERS[case]
    day, longer = (_identity(_timed(tmp_path, str(n), n, change, formulas=(OPEN, BUSY, DECOY))) for n in (24, 48))
    assert _dispositions(day, longer) == _dispositions(longer, day) == {"reward_mismatch" if readers else "matched"}
    assert _changed(day, longer) == {"timing.day_length": (24, 48)}
    assert (day.day_length, longer.day_length) == (24, 48)
    assert day.clocked_terms == longer.clocked_terms == readers


def test_a_changed_formula_is_reported_and_does_not_count_as_a_changed_day(tmp_path) -> None:
    always = _formula("open_now", "bool", "tick > 5")
    pays = _term(when="open_now")
    clocked = _identity(_timed(tmp_path, "clocked", 24, pays, formulas=(OPEN,)))
    same_day = _identity(_timed(tmp_path, "same", 24, pays, formulas=(always,)))
    assert _dispositions(clocked, same_day) == {"matched"}
    assert _changed(clocked, same_day) == {"variables.open_now.expression": (HOURS, "tick > 5")}
    # With another day as well, the donor's scores hold payments for hours that the recipient does not have.
    other_day = _identity(_timed(tmp_path, "other", 48, pays, formulas=(always,)))
    assert _dispositions(clocked, other_day) == _dispositions(other_day, clocked) == {"reward_mismatch"}


# ------------------------------------------------------------------- what evaluation reports


def _evaluation_identity(pack: Path) -> str:
    """As the evaluator and the learning check work it out."""
    universe = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
    return canonical_hash({"drive": universe.get_level(LEVEL).drive_hash, "learner": learner_reward_parameters(universe, LEVEL)})


#: Recorded before transfer had an identity of its own. A change here renames every published result.
REPORTED = {
    "none": "bfa324de92eef69d4e7a72f77cf4e3c21bfd01146860feaa2334ca47f79aa614",
    "rnd-shared": "367fe5d348895f4c45afaa3ca1742e766437729871dd20a8f8c791a0364107ff",
    "rnd-per_world": "a04211ee7bc750250a38af7f784f6cfe8152aff6bea2eeba17d9309341a56e6d",
    "adaptive_rnd-shared": "1cd12497a93de978cfccdf93a13bd641a74278968d83045299b48c34d8ad841b",
    "adaptive_rnd-per_world": "dc3b792e195467b2ac19e9d158d5932a6f2d85c1d37c7662b5f49c8415ea393d",
    "count_based-shared": "f73e524ab466f14fe45d130fc35b72f9139ead6d1bf363f890b9cd24de424b75",
    "count_based-per_world": "a84ec30303a27cf1162489519d33ccd99d3f80d0fb5e51d1ac3557577d7907d1",
    "icm-shared": "7c4dba5be620c19c9318643bc9f11ea78c8800b50537d5d1247fcba32eb8c595",
    "icm-per_world": "69e504310b4a5294905817df0f3b27bf8d6f3d1ec60bfdc96a1160d08723dac2",
    "curiosity alone": "d9b937f26c72693b0ce0f9ad8a6da0c2e6a823b5bad71759428646214ef1ff1c",
    "when": "eb58101b1edd4a6c327e975729c296bebfff90dc29987740b2a026b831133e5b",
    "formula": "9a1dcd5b954a0a8cc5e3e2c70ae993f50237fdf16e56ba4330be7d3dd7fd47d4",
    "potential": "e1d6d42fb01e99600d4932a0abcb04325b33f8325d82ed2a32bfcf116cfd56dc",
}


def test_the_reward_identity_that_evaluation_reports_has_not_moved(tmp_path) -> None:
    found = {_name(kind): _evaluation_identity(_curious(tmp_path, _name(kind), kind)) for kind in KINDS}
    for case in ("curiosity alone", "when", "formula", "potential"):
        found[case] = _evaluation_identity(_timed(tmp_path, case, 24, READERS[case][1], formulas=(OPEN, BUSY, DECOY)))
    assert found == REPORTED
    assert len(set(found.values())) == len(found), "each kind of curiosity still names its own payments"


# ------------------------------------------------------------------------------- the report


def test_a_long_list_still_shows_curiosity_and_the_day_length() -> None:
    others = tuple(MeaningChange(f"actions.{index}.name", "changed", "a", "b") for index in range(25))
    kept = (
        MeaningChange("learner.intrinsic.rnd_config.learning_rate", "changed", 0.001, 0.01),
        MeaningChange("timing.day_length", "changed", 24, 48),
    )
    lines = describe_changes((*others, *kept), full="metrics.db.transfer.json").splitlines()
    assert lines[0].startswith("27 declared meanings changed")
    assert lines[1:3] == ["  learner.intrinsic.rnd_config.learning_rate: 0.001 -> 0.01", "  timing.day_length: 24 -> 48"]
    assert len(lines) == 22 and lines[-1].startswith("  and 7 more")


NOVELTY = "The donor was paid for novelty, so the inherited scores include past novelty payments."


@pytest.mark.parametrize(
    ("kind", "change", "paid"),
    [
        (("none", "shared"), {}, False),
        (("rnd", "shared"), {}, True),
        (("adaptive_rnd", "per_world"), {}, True),
        (("count_based", "shared"), {}, True),
        (("icm", "per_world"), {}, True),
        (("rnd", "shared"), {"base_weight": 0.0}, False),
        (("count_based", "shared"), {"initial_weight": 0.0}, False),
        (("rnd", "shared"), {"weight": "1.0 - 1.0"}, False),
        (("rnd", "shared"), {"weight": "energy"}, True),
        (("rnd", "shared"), {"delivery": "extrinsic + shaping"}, False),
        (("rnd", "shared"), {"delivery": "0.5 * intrinsic"}, True),
    ],
)
def test_novelty_counts_as_paid_only_where_a_payment_can_reach_the_scores(tmp_path, kind, change, paid) -> None:
    pack = _curious(tmp_path, "pack", kind)

    def edit(data: dict) -> None:
        for key, value in change.items():
            (data["drive"] if key == "delivery" else data["learner"]["intrinsic"])[key] = value

    _edit(pack, edit)
    assert _identity(pack).pays_novelty is paid


# ---------------------------------------------------------------------------- whole transfers


def _run(pack: Path, folder: Path, *, episodes: int, transfer: PolicyTransfer | None) -> DemoRunner:
    with DemoRunner(
        pack,
        folder / "metrics.db",
        folder / "models",
        level_name=LEVEL,
        max_episodes=episodes,
        max_environment_steps=16 if episodes else None,
        transfer=transfer,
    ) as runner:
        runner.run()
    return runner


def _saved(runner: DemoRunner) -> dict:
    return load_checkpoint_for_mode(
        Path(runner.result.checkpoint["path"]), source_run_id=runner.training_run.run_id, requested_mode="learned_fresh_episode"
    )


@pytest.fixture(scope="module")
def donors(tmp_path_factory) -> dict[tuple[str, str], tuple[Path, DemoRunner]]:
    """One trained donor for each kind of curiosity."""
    root = tmp_path_factory.mktemp("curious-donors")
    found = {}
    for kind in KINDS:
        pack = _curious(root, _name(kind), kind)
        found[kind] = pack, _run(pack, root / f"{_name(kind)}-run", episodes=1, transfer=None)
        assert found[kind][1].population.clock_ledger.optimizer_updates > 0
    return found


def _from(donor: tuple[Path, DemoRunner]) -> PolicyTransfer:
    pack, runner = donor
    checkpoint = Path(runner.result.checkpoint["path"])
    return PolicyTransfer(checkpoint, runner.db_path, pack, LEVEL, "strict_complete", "fresh_target")


@pytest.mark.parametrize("index", range(len(KINDS)), ids=map(_name, KINDS))
def test_a_policy_moves_between_kinds_and_only_its_parameters_cross(donors, tmp_path, index) -> None:
    """The recipient's curiosity is the same whoever the donor was, and it is still untrained."""
    kind = KINDS[index]
    pack = _curious(tmp_path, "pack", kind)
    # A donor of another kind, one with curiosity of the same kind, and one that never had any.
    sources = {KINDS[(index + 3) % len(KINDS)], kind, KINDS[0]}
    received = {source: _run(pack, tmp_path / _name(source), episodes=0, transfer=_from(donors[source])) for source in sorted(sources)}
    states = {source: _saved(runner) for source, runner in received.items()}
    plain = states[KINDS[0]]
    for source, state in states.items():
        weights = dict(donors[source][1].population.q_network.named_parameters())
        for network in ("q_network", "target_network"):
            assert all(torch.equal(state["population_state"][network][name], value) for name, value in weights.items()), source
        assert state["learner_hash"] == received[source].compiled.get_level(LEVEL).learner_hash
        for owner in ("vfs_random_state", "vfs_persistent_state", "curriculum_state"):
            assert VectorizedPopulation._same_replay_state(state[owner], plain[owner]), (source, owner)
        for owner in ("exploration_state", "clock_ledger", "replay_buffer"):
            assert VectorizedPopulation._same_replay_state(state["population_state"][owner], plain["population_state"][owner]), source
        if kind[0] != "none":
            assert state["population_state"]["exploration_state"]["bank"]["descriptor"]["scope"] == kind[1]
        report = json.loads(transfer_report_path(received[source].db_path).read_text())["report"]
        assert {head["disposition"] for head in report["heads"]} == {"matched"}
        assert report["inherits_novelty"] is (source[0] != "none")
        assert {entry["field"] for entry in report["curiosity_changes"]} == _differences(source, kind).keys()


def test_the_plan_names_a_curiosity_change_before_it_installs_anything(donors, tmp_path, caplog) -> None:
    donor = donors["rnd", "shared"]
    pack = _curious(tmp_path, "pack", ("rnd", "shared"))
    _edit(pack, lambda d: d["learner"]["intrinsic"]["rnd_config"].update(learning_rate=0.01))
    weights = dict(donor[1].population.q_network.named_parameters())
    seen: list[tuple[str, bool]] = []
    recipient = DemoRunner(
        pack, tmp_path / "run/metrics.db", tmp_path / "run/models", level_name=LEVEL, max_episodes=0, transfer=_from(donor)
    )

    class Watch(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            if record.getMessage().startswith("Transfer plan before installation: "):
                online = recipient.population.q_network.named_parameters()
                seen.append((record.getMessage(), all(torch.equal(value, weights[name]) for name, value in online)))

    logger, watch = logging.getLogger("townlet.population.vectorized"), Watch()
    caplog.set_level("INFO", logger="townlet")
    logger.addHandler(watch)
    try:
        with recipient:
            recipient.run()
    finally:
        logger.removeHandler(watch)
    change = "  learner.intrinsic.rnd_config.learning_rate: 0.001 -> 0.01"
    plan = f"1 declared meaning changed between the donor and the recipient:\n{change}\n{NOVELTY}"
    assert seen == [(f"Transfer plan before installation: {plan}", False)]
    assert all(torch.equal(value, weights[name]) for name, value in recipient.population.q_network.named_parameters())
    path = transfer_report_path(recipient.db_path)
    assert f"Transfer report: {path}\n{plan}" in [entry.getMessage() for entry in caplog.records]
    record = json.loads(path.read_text())
    assert record["schema"] == "policy-transfer-v3"
    entry = {"field": "learner.intrinsic.rnd_config.learning_rate", "change": "changed", "before": 0.001, "after": 0.01}
    assert record["report"]["curiosity_changes"] == record["report"]["meaning_changes"] == [entry]
    assert record["report"]["source"]["day_length"] is record["report"]["target"]["day_length"] is None


def test_a_refused_day_names_the_terms_that_read_it(tmp_path) -> None:
    source, target = (_timed(tmp_path, str(n), n, READERS["formula"][1], formulas=(OPEN,)) for n in (24, 48))
    donor = source, _run(source, tmp_path / "donor", episodes=1, transfer=None)
    with pytest.raises(ValueError, match="reward_mismatch") as refusal:
        _run(target, tmp_path / "recipient", episodes=0, transfer=_from(donor))
    assert "The day length changed from 24 to 48, and these drive terms read it: hourly" in str(refusal.value)
    assert "  timing.day_length: 24 -> 48" in str(refusal.value)
    assert not transfer_report_path(tmp_path / "recipient/metrics.db").exists()


def test_a_curiosity_that_follows_the_clock_moves_to_another_day(tmp_path) -> None:
    source, target = (_timed(tmp_path, str(n), n, READERS["curiosity alone"][1], formulas=()) for n in (24, 48))
    donor = source, _run(source, tmp_path / "donor", episodes=1, transfer=None)
    recipient = _run(target, tmp_path / "recipient", episodes=0, transfer=_from(donor))
    report = json.loads(transfer_report_path(recipient.db_path).read_text())["report"]
    assert (report["source"]["day_length"], report["target"]["day_length"]) == (24, 48)
    assert [entry["field"] for entry in report["meaning_changes"]] == ["timing.day_length"]


@pytest.mark.parametrize("kind", [("rnd", "shared"), ("icm", "per_world")], ids=_name)
def test_an_exact_resume_still_refuses_a_curiosity_change(tmp_path, kind) -> None:
    pack = _curious(tmp_path, "pack", kind)
    _run(pack, tmp_path / "run", episodes=1, transfer=None)
    block = "rnd_config" if kind[0] == "rnd" else "icm_config"
    _edit(pack, lambda d: d["learner"]["intrinsic"][block].update(learning_rate=0.01))
    with pytest.raises(ValueError, match="learner_hash"):
        _run(pack, tmp_path / "run", episodes=2, transfer=None)


def test_a_report_from_an_older_format_is_refused_by_name(donors, tmp_path) -> None:
    pack = donors["none", "shared"][0]
    recipient = _run(pack, tmp_path / "run", episodes=0, transfer=_from(donors["none", "shared"]))
    path = transfer_report_path(recipient.db_path)
    path.write_text(json.dumps({**json.loads(path.read_text()), "schema": "policy-transfer-v2"}))
    with pytest.raises(ValueError, match="transfer report.*policy-transfer-v2.*policy-transfer-v3"):
        _run(pack, tmp_path / "run", episodes=1, transfer=None)
