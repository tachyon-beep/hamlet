"""What each brain can bind on a level, and what the compiler does about what it cannot.

The rule table below is written out by hand. Each row is compiled (the compiler must agree with
the table) and probed on the real encoder with every parameter random (the encoder must agree
with the table): "value swap is blind" exchanges the values of the two rows under test,
"which is present is blind" shows one of them alone and then the other alone. Blind means the
pooled embedding moves by less than 1e-9 in float64.

Fixtures, all compiled from shipped packs or test-local copies of them:

- ``twins``: ``test/token_sums_only`` as shipped, two always-present twin variables (energy, health)
  at full vision;
- ``row_twins``: a copy that separates health, adds an affordance-scope variable with one equal
  initial value on both affordances, and declares partial vision: the two rows are twins whose
  presence varies;
- ``item_rows``: ``test/item_profile_rows``, one item-profile variable published once per item
  slot; the rows differ only in their owner-slot lane and their presence always varies;
- ``effect_twins``: ``test/effect_twins``, two catalogued effects equal in every declared
  parameter. Their value swap keeps each slot's dynamic lanes and exchanges the catalog entry
  each slot names; "which is present" shows one effect naming one entry, then the other;
- ``trait_twins``: ``test/token_sums_only`` with one trait on energy: the twins differ only in
  their traits.

Each fixture is the pack's ``L0_*`` level alone: the sums-only pack's trait level is not a row.
"""

from __future__ import annotations

import shutil
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members
from townlet.agent.networks import TokenSetEncoder
from townlet.config.brain_config import BrainConfig, TokenSetConfig
from townlet.universe.__main__ import main
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import TokenSpec, identity_keys
from townlet.universe.errors import CompilationError

SUMS_ONLY = Path("configs/test/token_sums_only")
ITEM_ROWS = Path("configs/test/item_profile_rows")
EFFECT_TWINS = Path("configs/test/effect_twins")
RECURRENT_LEARNER = Path("configs/benchmarks/l2_token_regression/learner_templates/token_recurrent.yaml")

ENCODERS: dict[str, dict[str, Any]] = {
    "linear_mean": {"row_encoder": {"mode": "linear"}, "aggregator": {"type": "mean"}},
    "mlp_mean": {"row_encoder": {"mode": "interaction_mlp", "hidden_width": 8}, "aggregator": {"type": "mean"}},
    "linear_attention": {"row_encoder": {"mode": "linear"}, "aggregator": {"type": "attention", "num_heads": 2}},
    "mlp_attention": {"row_encoder": {"mode": "interaction_mlp", "hidden_width": 8}, "aggregator": {"type": "attention", "num_heads": 2}},
}


def _brain(encoder: str, memory: str, slot_identity: str) -> dict[str, Any]:
    memory_block: dict[str, Any] = {"type": "none"}
    if memory == "lstm":
        memory_block = {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0}
    return {
        "brain": {
            "reward": "reward",
            "description": "rule table row",
            "encoder": {
                "type": "token_set",
                "item_join": "coordinates",
                "token_embed_dim": 8,
                "slot_identity": slot_identity,
                **ENCODERS[encoder],
            },
            "memory": memory_block,
            "head": {"type": "q", "hidden": [8], "activation": "relu", "layer_norm": True, "dropout": 0.0},
        }
    }


def _level_dir(pack: Path) -> Path:
    (level,) = sorted(path for path in (pack / "levels").iterdir() if path.is_dir())
    return level


def _edit(path: Path, edit) -> None:
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _trait_twins(pack: Path) -> None:
    """Give energy a trait health lacks: the twins then differ only in their traits."""

    def variables(payload: dict[str, Any]) -> None:
        payload["groups"]["member_traits"] = {"vital": ["agent:energy"]}

    _edit(pack / "groups.yaml", variables)


def _row_twins(pack: Path) -> None:
    """Separate the shipped twins and add an affordance-scope variable whose two rows are twins, under partial vision."""

    def variables(payload: dict[str, Any]) -> None:
        declarations = agent_members(payload)
        for declaration in declarations:
            if declaration["id"] == "health":
                declaration["initial_value"] = 0.25
        for group in payload["groups"]["groups"]:
            if group["kind"] != "affordance":
                continue
            group["members"].append(
                {
                    "id": "stock",
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "type": "scalar",
                    "lifetime": "episode",
                    "expression": None,
                    "semantic_type": "custom",
                    "exposed_to": ["agent"],
                    "initial_value": 0.5,
                    "normalization": {"kind": "minmax", "min": 0.0, "max": 1.0, "clip": True},
                    "bounds": None,
                }
            )

    _edit(pack / "groups.yaml", variables)
    _partial_vision(pack)


def _partial_vision(pack: Path) -> None:
    def settings(payload: dict[str, Any]) -> None:
        payload["level"]["active_vision"] = "partial"
        payload["level"]["vision_range"] = 0.5

    _edit(_level_dir(pack) / "level.yaml", settings)


FIXTURES = {
    "twins": (SUMS_ONLY, None),
    "row_twins": (SUMS_ONLY, _row_twins),
    "item_rows": (ITEM_ROWS, None),
    "effect_twins": (EFFECT_TWINS, None),
    "trait_twins": (SUMS_ONLY, _trait_twins),
}


def _copy(tmp_path: Path, fixture: str, brain: dict[str, Any], *, memory: str) -> tuple[Path, str]:
    source, prepare = FIXTURES[fixture]
    pack = tmp_path / fixture
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled", "L1_*"))
    if prepare is not None:
        prepare(pack)
    (pack / "brain.yaml").write_text(yaml.safe_dump(brain, sort_keys=False))
    if memory == "lstm":
        learner = _level_dir(pack) / "learner.yaml"
        recurrent = yaml.safe_load(RECURRENT_LEARNER.read_text())["learner"]

        def small_replay(payload: dict[str, Any]) -> None:
            # Keep this level's curiosity policy when adopting sequential replay.
            payload["learner"].update(replay=recurrent["replay"], update=recurrent["update"])
            payload["learner"]["replay"].update(capacity=1000, batch_size=8, min_size=16)

        _edit(learner, small_replay)
    return pack, _level_dir(pack).name


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def _outcome(pack: Path, level: str) -> str:
    try:
        compiled = _compile(pack).get_level(level)
    except CompilationError as exc:
        codes = {message.code for message in exc.issues}
        if "BRAIN-SLOT-IDENTITY-INERT" in codes:
            return "inert"
        assert codes == {"TOKEN-IDENTITY"}, str(exc)
        return "refuse"
    kinds = {degradation.kind for degradation in compiled.binding_degradations}
    if "history_only" in kinds:
        return "history_only"
    if "sums_only" in kinds:
        return "sums_only"
    return "ok"


# (encoder, memory, slot identity, fixture): compile outcome, value swap is blind, which is present is blind
RULE_TABLE: list[tuple[str, str, str, str, str, bool, bool]] = [
    # Always-present twins at full vision.
    ("linear_mean", "none", "none", "twins", "sums_only", True, True),
    ("linear_mean", "none", "learned", "twins", "inert", True, False),
    ("linear_mean", "lstm", "none", "twins", "sums_only", True, True),
    ("linear_mean", "lstm", "learned", "twins", "inert", True, False),
    ("mlp_mean", "none", "none", "twins", "refuse", True, True),
    ("mlp_mean", "none", "learned", "twins", "ok", False, False),
    ("mlp_mean", "lstm", "none", "twins", "history_only", True, True),
    ("mlp_mean", "lstm", "learned", "twins", "ok", False, False),
    ("linear_attention", "none", "none", "twins", "refuse", True, True),
    ("linear_attention", "none", "learned", "twins", "ok", False, False),
    ("linear_attention", "lstm", "none", "twins", "history_only", True, True),
    ("linear_attention", "lstm", "learned", "twins", "ok", False, False),
    ("mlp_attention", "none", "none", "twins", "refuse", True, True),
    ("mlp_attention", "none", "learned", "twins", "ok", False, False),
    ("mlp_attention", "lstm", "none", "twins", "history_only", True, True),
    ("mlp_attention", "lstm", "learned", "twins", "ok", False, False),
    # Affordance-row twins whose presence varies (partial vision).
    ("linear_mean", "none", "none", "row_twins", "refuse", True, True),
    ("linear_mean", "none", "learned", "row_twins", "sums_only", True, False),
    ("linear_mean", "lstm", "none", "row_twins", "refuse", True, True),
    ("linear_mean", "lstm", "learned", "row_twins", "sums_only", True, False),
    ("mlp_mean", "none", "none", "row_twins", "refuse", True, True),
    ("mlp_mean", "none", "learned", "row_twins", "ok", False, False),
    ("mlp_mean", "lstm", "none", "row_twins", "history_only", True, True),
    ("mlp_mean", "lstm", "learned", "row_twins", "ok", False, False),
    ("linear_attention", "none", "none", "row_twins", "refuse", True, True),
    ("linear_attention", "none", "learned", "row_twins", "ok", False, False),
    ("linear_attention", "lstm", "none", "row_twins", "history_only", True, True),
    ("linear_attention", "lstm", "learned", "row_twins", "ok", False, False),
    ("mlp_attention", "none", "none", "row_twins", "refuse", True, True),
    ("mlp_attention", "none", "learned", "row_twins", "ok", False, False),
    ("mlp_attention", "lstm", "none", "row_twins", "history_only", True, True),
    ("mlp_attention", "lstm", "learned", "row_twins", "ok", False, False),
    # Item-profile rows: one key, separated by the owner-slot lane, presence always varies.
    ("linear_mean", "none", "none", "item_rows", "sums_only", True, False),
    ("linear_mean", "none", "learned", "item_rows", "sums_only", True, False),
    ("linear_mean", "lstm", "none", "item_rows", "sums_only", True, False),
    ("linear_mean", "lstm", "learned", "item_rows", "sums_only", True, False),
    ("mlp_mean", "none", "none", "item_rows", "ok", False, False),
    ("mlp_mean", "none", "learned", "item_rows", "ok", False, False),
    ("mlp_mean", "lstm", "none", "item_rows", "ok", False, False),
    ("mlp_mean", "lstm", "learned", "item_rows", "ok", False, False),
    ("linear_attention", "none", "none", "item_rows", "ok", False, False),
    ("linear_attention", "none", "learned", "item_rows", "ok", False, False),
    ("linear_attention", "lstm", "none", "item_rows", "ok", False, False),
    ("linear_attention", "lstm", "learned", "item_rows", "ok", False, False),
    # Effect twins: equal fixed payloads; under learned each catalog entry has its own row.
    ("linear_mean", "none", "none", "effect_twins", "refuse", True, True),
    ("linear_mean", "none", "learned", "effect_twins", "sums_only", True, False),
    ("linear_mean", "lstm", "none", "effect_twins", "refuse", True, True),
    ("linear_mean", "lstm", "learned", "effect_twins", "sums_only", True, False),
    ("mlp_mean", "none", "none", "effect_twins", "refuse", True, True),
    ("mlp_mean", "none", "learned", "effect_twins", "ok", False, False),
    ("mlp_mean", "lstm", "none", "effect_twins", "history_only", True, True),
    ("mlp_mean", "lstm", "learned", "effect_twins", "ok", False, False),
    ("linear_attention", "none", "none", "effect_twins", "refuse", True, True),
    ("linear_attention", "none", "learned", "effect_twins", "ok", False, False),
    ("linear_attention", "lstm", "none", "effect_twins", "history_only", True, True),
    ("linear_attention", "lstm", "learned", "effect_twins", "ok", False, False),
    # Twins separated only by a trait (energy carries it, health does not), always present.
    ("linear_mean", "none", "none", "trait_twins", "sums_only", True, False),
    ("linear_mean", "none", "learned", "trait_twins", "inert", True, False),
    ("linear_mean", "lstm", "none", "trait_twins", "sums_only", True, False),
    ("linear_mean", "lstm", "learned", "trait_twins", "inert", True, False),
    ("mlp_mean", "none", "none", "trait_twins", "ok", False, False),
    ("mlp_mean", "none", "learned", "trait_twins", "ok", False, False),
    ("mlp_mean", "lstm", "none", "trait_twins", "ok", False, False),
    ("mlp_mean", "lstm", "learned", "trait_twins", "ok", False, False),
    ("linear_attention", "none", "none", "trait_twins", "ok", False, False),
    ("linear_attention", "none", "learned", "trait_twins", "ok", False, False),
    ("linear_attention", "lstm", "none", "trait_twins", "ok", False, False),
    ("linear_attention", "lstm", "learned", "trait_twins", "ok", False, False),
]

_IDS = [f"{encoder}-{memory}-{identity}-{fixture}" for encoder, memory, identity, fixture, *_ in RULE_TABLE]

#: The two rows each fixture's probes exchange, by identity-key label and occurrence.
_PROBED = {
    "twins": (("energy", 0), ("health", 0)),
    "row_twins": (("stock@BED", 0), ("stock@FOOD", 0)),
    "item_rows": (("battery:charge", 0), ("battery:charge", 1)),
    "trait_twins": (("energy", 0), ("health", 0)),
}


def test_a_recurrent_flat_brain_compiles_twins_unchecked(tmp_path):
    """A flat_mlp encoder reads slots by position, with or without memory: twins compile with no
    refusal and no stamp."""
    flat = {
        "brain": {
            "reward": "reward",
            "description": "flat recurrent",
            "encoder": {"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False},
            "memory": {"type": "lstm", "hidden_size": 8, "num_layers": 1, "dropout": 0.0},
            "head": {"type": "q", "hidden": [8], "activation": "relu", "layer_norm": True, "dropout": 0.0},
        }
    }
    pack, level = _copy(tmp_path, "twins", flat, memory="lstm")
    assert _outcome(pack, level) == "ok"


@pytest.mark.parametrize("encoder, memory, slot_identity, fixture, outcome, swap_blind, presence_blind", RULE_TABLE, ids=_IDS)
def test_the_compiler_agrees_with_the_rule_table(tmp_path, encoder, memory, slot_identity, fixture, outcome, swap_blind, presence_blind):
    pack, level = _copy(tmp_path, fixture, _brain(encoder, memory, slot_identity), memory=memory)
    assert _outcome(pack, level) == outcome


@cache
def _fixture_spec(fixture: str) -> TokenSpec:
    """The fixture's token spec, compiled under a flat brain (the spec does not depend on the brain)."""
    import tempfile

    root = Path(tempfile.mkdtemp(prefix="rule-table-"))
    brain = {
        "brain": {
            "reward": "reward",
            "description": "flat",
            "encoder": {"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False},
            "memory": {"type": "none"},
            "head": {"type": "q", "hidden": [8], "activation": "relu", "layer_norm": True, "dropout": 0.0},
        }
    }
    pack, level = _copy(root, fixture, brain, memory="none")
    spec = _compile(pack).get_level(level).token_spec
    shutil.rmtree(root)
    return spec


def _probed_rows(spec: TokenSpec, fixture: str) -> tuple[int, int, tuple[str, ...]]:
    """Compact offsets of the two probed rows, and their type's compact lanes."""
    if fixture == "effect_twins":
        layout = spec.compact_layout().get_type("effect")
        assert layout is not None
        return layout.start, layout.start + layout.compact_row_width, layout.dynamic_features
    labels = [key.label for key in identity_keys(spec)["variable_element"]]
    layout = spec.compact_layout().get_type("variable_element")
    assert layout is not None
    offsets = []
    for label, occurrence in _PROBED[fixture]:
        slot = [index for index, found in enumerate(labels) if found == label][occurrence]
        offsets.append(layout.start + slot * layout.compact_row_width)
    first, second = offsets
    return first, second, layout.dynamic_features


def _probe_rows(fixture: str) -> tuple[tuple[dict[str, float], dict[str, float]], ...]:
    """(first, second) row contents for: the value swap, its exchange, one present, the other present.

    Variable twins exchange their values; effect twins keep their slots' dynamic lanes and
    exchange the catalog entry each slot names. "Which is present" shows one twin alone, then the
    other alone (for effects: the one present slot names one entry, then the other)."""
    absent = {"presence": 0.0}
    if fixture == "effect_twins":
        return (
            (
                {"presence": 1.0, "context_index": 0.0, "remaining_fraction": 0.2},
                {"presence": 1.0, "context_index": 1.0, "remaining_fraction": 0.9},
            ),
            (
                {"presence": 1.0, "context_index": 1.0, "remaining_fraction": 0.2},
                {"presence": 1.0, "context_index": 0.0, "remaining_fraction": 0.9},
            ),
            ({"presence": 1.0, "context_index": 0.0, "remaining_fraction": 0.6}, absent),
            ({"presence": 1.0, "context_index": 1.0, "remaining_fraction": 0.6}, absent),
        )
    # A scalar uses one value lane.
    return (
        ({"presence": 1.0, "value_0": 0.0, "value_1": 0.0}, {"presence": 1.0, "value_0": 1.0, "value_1": 0.0}),
        ({"presence": 1.0, "value_0": 1.0, "value_1": 0.0}, {"presence": 1.0, "value_0": 0.0, "value_1": 0.0}),
        ({"presence": 1.0, "value_0": 0.6, "value_1": 0.0}, absent),
        (absent, {"presence": 1.0, "value_0": 0.6, "value_1": 0.0}),
    )


def _pooled_moves(spec: TokenSpec, encoder: str, slot_identity: str, fixture: str, seed: int) -> tuple[float, float]:
    # A wide interaction MLP, so a value change flips some ReLU: with no flip the MLP is linear on
    # both rows and a swap is blind by accident.
    layers = dict(ENCODERS[encoder])
    if layers["row_encoder"]["mode"] == "interaction_mlp":
        layers["row_encoder"] = {"mode": "interaction_mlp", "hidden_width": 64}
    config = TokenSetConfig.model_validate(
        {"type": "token_set", "item_join": "coordinates", "token_embed_dim": 8, "slot_identity": slot_identity, **layers}
    )
    torch.manual_seed(seed)
    network = TokenSetEncoder(spec, config).double()
    with torch.no_grad():
        # Half-unit scale: at unit scale a wide MLP feeding attention saturates its softmax on some
        # seeds, so the probed pair gets no weight and a binding brain reads as blind by accident.
        for parameter in network.parameters():
            parameter.normal_(std=0.5)
    generator = torch.Generator().manual_seed(1000 + seed)
    base = torch.rand(1, spec.total_dims, generator=generator, dtype=torch.float64)
    for layout in spec.compact_layout().types:
        for slot in range(layout.capacity):
            row = layout.start + slot * layout.compact_row_width
            base[0, row] = 1.0  # every token present
            if "context_index" in layout.dynamic_features:
                base[0, row + layout.dynamic_features.index("context_index")] = 0.0  # a valid catalog entry
    first, second, lanes = _probed_rows(spec, fixture)

    def pooled(rows: tuple[dict[str, float], dict[str, float]]) -> torch.Tensor:
        obs = base.clone()
        for offset, row in zip((first, second), rows, strict=True):
            if row["presence"] == 0.0:
                obs[0, offset : offset + len(lanes)] = 0.0
            for lane, value in row.items():
                obs[0, offset + lanes.index(lane)] = value
        with torch.no_grad():
            return network(obs)

    swapped, exchanged, one, other = _probe_rows(fixture)
    swap = (pooled(swapped) - pooled(exchanged)).abs().max()
    present = (pooled(one) - pooled(other)).abs().max()
    return float(swap), float(present)


@pytest.mark.parametrize("encoder, memory, slot_identity, fixture, outcome, swap_blind, presence_blind", RULE_TABLE, ids=_IDS)
def test_the_encoder_agrees_with_the_rule_table(encoder, memory, slot_identity, fixture, outcome, swap_blind, presence_blind):
    spec = _fixture_spec(fixture)
    # Measured over every row and seeds 0-4 at the half-unit draw: the smallest move on a row
    # that is not blind is 3.8e-2 (swap; mlp_mean, none, item_rows, seed 1) and 4.8e-2
    # (presence); the largest on a blind row is 7.3e-15. The threshold sits between them.
    for seed in range(5):
        swap, present = _pooled_moves(spec, encoder, slot_identity, fixture, seed)
        assert (swap < 1e-9) is swap_blind, (seed, swap)
        assert (present < 1e-9) is presence_blind, (seed, present)


# --------------------------------------------------------------------------- outcomes on real packs


def _check(pack: Path, level: str) -> str:
    return str(main(["check", str(pack), "--level", level, "--ticks", "2", "--seed", "0"]))


def test_the_sums_only_pack_compiles_stamped_and_check_reports_it(capsys):
    level = _compile(SUMS_ONLY).get_level("L0_sums_only")
    assert [degradation.line for degradation in level.binding_degradations] == [
        "degraded: a linear row encoder under aggregator mean reads sums: it cannot tell which affordance token holds which value",
        "degraded: a linear row encoder under aggregator mean reads sums: it cannot tell which variable_element token holds which value",
    ]
    _check(SUMS_ONLY, "L0_sums_only")
    out = capsys.readouterr().out
    assert "Brain reads sums only:" in out
    assert "that merges up to 1 self, 2 affordance, 3 variable_element and 1 structure tokens." in out
    for degradation in level.binding_degradations:
        assert degradation.line in out


def test_learned_on_a_linear_mean_brain_is_inert_at_full_vision_and_compiles_at_partial(tmp_path):
    pack, level = _copy(tmp_path, "twins", _brain("linear_mean", "none", "learned"), memory="none")
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    (message,) = excinfo.value.issues
    assert message.code == "BRAIN-SLOT-IDENTITY-INERT"
    assert message.location is not None and message.location.startswith(str(pack / "brain.yaml"))
    assert message.message == (
        "`slot_identity: learned` does nothing on level 'L0_sums_only': a linear row encoder under aggregator mean reads a "
        "slot embedding only through which tokens are present, and on this level every token with an embedding is always "
        "present. Declare `slot_identity: none`, or a row encoder or aggregator that can bind: `row_encoder: {mode: "
        "interaction_mlp, hidden_width: <n>}` or `aggregator: {type: attention, num_heads: <n>}`."
    )
    _partial_vision(pack)
    assert _outcome(pack, level) == "sums_only"


def test_a_recurrent_binding_brain_compiles_twins_and_check_says_only_history_separates_them(tmp_path, capsys):
    pack, level = _copy(tmp_path, "twins", _brain("mlp_mean", "lstm", "none"), memory="lstm")
    compiled = _compile(pack).get_level(level)
    assert [degradation.line for degradation in compiled.binding_degradations] == [
        "degraded: a recurrent set encoder under slot_identity none can tell variable_element energy, health apart only from history"
    ]
    _check(pack, level)
    out = capsys.readouterr().out
    assert (
        "Twins under slot_identity none: energy, health are identical in every frame. A recurrent brain can tell them apart "
        "only from how they change over time, if your rules treat them differently. Declare slot_identity: learned." in out
    )


def test_a_feedforward_binding_brain_refuses_twins_naming_both_and_the_way_out(tmp_path):
    pack, level = _copy(tmp_path, "twins", _brain("mlp_mean", "none", "none"), memory="none")
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    (message,) = excinfo.value.issues
    assert message.code == "TOKEN-IDENTITY"
    assert message.message.startswith(
        "Variable 'energy' and Variable 'health' are identical as this brain sees them. A token_set encoder reads tokens as a "
        "set, and a variable's token carries its declared parameters (scope, semantic type, normalization, bounds, dtype, "
        "lifetime, initial value, shape) and its traits, not its name. Every one of those is equal here, so the brain "
        "cannot know which of the two holds which value. Either declare `encoder.slot_identity: learned`: each declaration "
        "then gets its own learned embedding, carried to another pack wherever the declaration has the same id. Or give "
        "one of them a trait the other lacks, if they play different roles. Do not change a declared parameter "
        "to make them differ; that changes your world. A `flat_mlp` encoder "
        "reads slots by position and compiles this pack unchanged."
    )
    assert f"(Variable 'energy' is declared at {pack / 'groups.yaml'}:" in message.message


def test_presence_varying_twins_on_a_linear_mean_brain_name_both_ways_out(tmp_path):
    pack, level = _copy(tmp_path, "row_twins", _brain("linear_mean", "none", "none"), memory="none")
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    (message,) = excinfo.value.issues
    assert message.code == "TOKEN-IDENTITY"
    assert "Variable 'stock' (the row of affordance 'BED') and Variable 'stock' (the row of affordance 'FOOD')" in message.message
    assert (
        "Declare `encoder.slot_identity: learned`, or give one of them a trait the other lacks. On this brain (a linear row "
        "encoder under aggregator mean) either tells the agent which of the two is present, not which holds which value; for "
        "that, also declare `row_encoder: {mode: "
        "interaction_mlp, hidden_width: <n>}` or `aggregator: {type: attention, num_heads: <n>}`." in message.message
    )


def test_the_distinct_pack_is_the_undegraded_none_level(capsys):
    level = _compile(Path("configs/test/token_none_distinct")).get_level("L0_distinct")
    encoder = level.brain.encoder
    assert isinstance(encoder, TokenSetConfig) and encoder.slot_identity == "none" and encoder.row_encoder.mode == "interaction_mlp"
    assert level.binding_degradations == ()
    _check(Path("configs/test/token_none_distinct"), "L0_distinct")
    out = capsys.readouterr().out
    assert "Near-twins" not in out
    assert "degraded:" not in out


def test_the_degradations_are_recomputed_on_load_not_trusted(tmp_path):
    universe = _compile(SUMS_ONLY)
    payload = universe.to_dict()
    level = payload["all_levels"]["L0_sums_only"]
    assert len(level["binding_degradations"]) == 2
    assert CompiledUniverse.from_dict(payload).get_level("L0_sums_only").binding_degradations == (
        universe.get_level("L0_sums_only").binding_degradations
    )
    level["binding_degradations"] = level["binding_degradations"][:1]
    with pytest.raises(ValueError, match="binding_degradations"):
        CompiledUniverse.from_dict(payload)


def test_the_brain_declaration_no_longer_decides_slot_identity():
    """Whether `learned` does anything depends on the level, so the declaration accepts every combination."""
    BrainConfig.model_validate(_brain("linear_mean", "none", "learned")["brain"])


@pytest.mark.parametrize("pack", ["token_transfer_a", "token_transfer_b", "token_transfer_c"])
def test_the_transfer_packs_declare_energy_and_health_alike_and_tell_them_apart_by_declaration(pack):
    """No declared parameter is bent to separate the two: their static payloads are bitwise equal,
    and the pack's learned brain compiles them undegraded."""
    universe = _compile(Path("configs/test") / pack)
    level = universe.get_level("L0_transfer")
    variables = level.token_spec.get_type("variable_element")
    assert variables is not None
    payloads = {
        binding.filler_ref: payload
        for binding, payload in zip(variables.slot_bindings, variables.slot_context_payloads, strict=True)
        if binding.filler_ref in ("energy", "health")
    }
    assert set(payloads) == {"energy", "health"}
    assert payloads["energy"] == payloads["health"]
    assert level.binding_degradations == ()
