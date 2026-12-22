"""Traits in the compiled level and the encoder, on the two ship packs.

``test/trait_roles_a`` is aspatial: ``fuel`` and ``hull`` are equal in every declared parameter
and carry different traits; REFUEL and REPAIR are equal in interaction type and duration and only
REPAIR carries a trait; ``shielded`` and ``fatigued`` are equal in scope, duration and reapply
policy and only ``shielded`` carries a trait. Its ``L1_none`` level declares ``slot_identity:
none``, so the traits are all that tells each pair apart. ``test/trait_roles_b`` has ``fuel``
and ``reserve_fuel`` in one role: twins in their traits too.

The probes build the real encoder in float64 with every parameter random, then exchange two
rows: with the trait vectors random the pooled output moves, with them zero it does not.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from tests.test_townlet.helpers.group_declarations import agent_members, group
from townlet.agent.networks import QNetwork, TokenSetEncoder
from townlet.config.brain_config import BrainConfig, TokenSetConfig
from townlet.universe.__main__ import main
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import TokenSpec, identity_keys
from townlet.universe.errors import CompilationError
from townlet.universe.token_hashes import canonical_observation_schema

SHIP_A = Path("configs/test/trait_roles_a")
SHIP_B = Path("configs/test/trait_roles_b")
SUMS_ONLY = Path("configs/test/token_sums_only")

NONE_MLP: dict[str, Any] = {
    "type": "token_set",
    "slot_identity": "none",
    "item_join": "coordinates",
    "row_encoder": {"mode": "interaction_mlp", "hidden_width": 64},
    "token_embed_dim": 8,
    "aggregator": {"type": "mean"},
}


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False, write_cache=False)


def _copy(tmp_path: Path, source: Path, name: str) -> Path:
    pack = tmp_path / name
    shutil.copytree(source, pack, ignore=shutil.ignore_patterns(".compiled"))
    return pack


def _edit(path: Path, edit) -> None:
    payload = yaml.safe_load(path.read_text())
    edit(payload)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))


def _set_traits(path: Path, family: str, traits: dict[str, list[str]]) -> None:
    def edit(payload: dict[str, Any]) -> None:
        payload[family]["traits"] = traits

    _edit(path, edit)


def _set_members(pack: Path, roles: dict[str, list[str]]) -> None:
    _edit(pack / "groups.yaml", lambda data: data["groups"].update(member_traits=roles))


def _strip_traits(pack: Path) -> None:
    """Every trait removed. Without them L1_none's twins refuse, so the copy keeps L0_learned alone."""
    shutil.rmtree(pack / "levels" / "L1_none")
    _set_traits(pack / "variables.yaml", "variables", {})
    _set_members(pack, {})
    _set_traits(pack / "effects.yaml", "effects", {})
    for level in (pack / "levels").iterdir():
        _set_traits(level / "affordances.yaml", "affordances", {})


def _refusal(pack: Path, level: str) -> str:
    with pytest.raises(CompilationError) as excinfo:
        _compile(pack)
    (issue,) = excinfo.value.issues
    assert issue.code == "TOKEN-IDENTITY"
    return issue.message


def _trait_parameters(module: torch.nn.Module) -> set[str]:
    return {name for name, _ in module.named_parameters() if "trait_embeddings" in name}


def _add_unpublished(pack: Path, *, unexposed: bool) -> None:
    """Traits only unpublished things carry: an affordance declared and never enabled (GONE), an
    effect that is not observable (hidden), and with ``unexposed`` a variable not exposed (secret)."""
    _edit(pack / "groups.yaml", lambda payload: payload["groups"]["groups"].append(group("GONE", "affordance", [])))
    for level in (pack / "levels").iterdir():

        def gone(payload: dict[str, Any]) -> None:
            payload["affordances"]["affordances"].append({**payload["affordances"]["affordances"][0], "name": "GONE"})
            payload["affordances"]["traits"]["spendable"] = ["GONE"]

        _edit(level / "affordances.yaml", gone)

    def hidden(payload: dict[str, Any]) -> None:
        payload["effects"]["effect_definitions"].append(
            {**payload["effects"]["effect_definitions"][0], "id": "hidden", "observable": False}
        )
        payload["effects"]["traits"]["secretive"] = ["hidden"]

    _edit(pack / "effects.yaml", hidden)
    if not unexposed:
        return

    def secret(payload: dict[str, Any]) -> None:
        payload["groups"]["member_traits"]["hidden_role"] = ["agent:secret"]
        agent_members(payload).append(
            {
                "id": "secret",
                "readable_by": ["engine"],
                "writable_by": ["engine"],
                "type": "scalar",
                "lifetime": "episode",
                "expression": None,
                "exposed_to": [],
                "initial_value": 0.0,
                "normalization": None,
                "bounds": None,
            }
        )

    _edit(pack / "groups.yaml", secret)


# --------------------------------------------------------------------------- compile outcomes


def test_ship_a_compiles_under_none_because_its_traits_differ():
    level = _compile(SHIP_A).get_level("L1_none")
    assert level.binding_degradations == ()
    assert {name: traits.to_plain() for name, traits in level.token_spec.traits.items()} == {
        "affordance": {"names": ["repairs"], "rows": [[], [0]]},
        "effect": {"names": ["protective"], "rows": [[], [0]]},
        "variable_element": {"names": ["burned_by_moving", "lost_to_hazards"], "rows": [[0], [1]]},
    }


@pytest.mark.parametrize(
    "traits",
    [
        pytest.param({}, id="no-traits"),
        # Equal trait sets: a shared role does not tell two things apart.
        pytest.param({"burned_by_moving": ["agent:fuel", "agent:hull"]}, id="one-role-for-both"),
    ],
)
def test_ship_a_refuses_under_none_when_fuel_and_hull_carry_equal_traits(tmp_path, traits):
    pack = _copy(tmp_path, SHIP_A, "ship")
    _set_members(pack, traits)
    message = _refusal(pack, "L1_none")
    assert message.startswith("Variable 'fuel' and Variable 'hull' are identical as this brain sees them.")
    assert "and its traits, not its name" in message
    assert "Either declare `encoder.slot_identity: learned`" in message
    assert "Or give one of them a trait the other lacks, if they play different roles." in message


def test_ship_a_refuses_twin_affordances_and_effects_under_none_once_their_traits_are_gone(tmp_path):
    pack = _copy(tmp_path, SHIP_A, "ship")
    _set_traits(pack / "levels" / "L1_none" / "affordances.yaml", "affordances", {})
    assert _refusal(pack, "L1_none").startswith("Affordance 'REFUEL' and Affordance 'REPAIR' are identical as this brain sees them.")
    pack = _copy(tmp_path, SHIP_A, "ship_effects")
    _set_traits(pack / "effects.yaml", "effects", {})
    message = _refusal(pack, "L1_none")
    assert "'fatigued'" in message and "'shielded'" in message


def test_ship_b_refuses_under_none_naming_fuel_and_reserve_fuel(tmp_path):
    pack = _copy(tmp_path, SHIP_B, "ship_b")
    shutil.copy(SHIP_A / "levels" / "L1_none" / "brain.yaml", pack / "levels" / "L0_learned" / "brain.yaml")
    message = _refusal(pack, "L0_learned")
    assert message.startswith("Variable 'fuel' and Variable 'reserve_fuel' are identical as this brain sees them.")


def test_both_ships_compile_under_their_learned_pack_brain():
    a = _compile(SHIP_A)
    b = _compile(SHIP_B)
    # Transfer needs equal brain hashes; the two packs declare one brain.
    assert a.get_level("L0_learned").family_hashes["brain_hash"] == b.get_level("L0_learned").family_hashes["brain_hash"]


def test_an_affordance_scope_row_carries_its_variable_traits_never_its_affordances(tmp_path):
    pack = _copy(tmp_path, SHIP_A, "ship")

    def add_stock(payload: dict[str, Any]) -> None:
        payload["groups"]["member_traits"]["stocked"] = ["REFUEL:stock", "REPAIR:stock"]
        initial = {"REFUEL": 0.5, "REPAIR": 0.25}
        for owner in payload["groups"]["groups"]:
            if owner["kind"] != "affordance":
                continue
            owner["members"].append(
                {
                    "id": "stock",
                    "readable_by": ["engine", "agent"],
                    "writable_by": ["engine"],
                    "type": "scalar",
                    "lifetime": "episode",
                    "expression": None,
                    "semantic_type": "custom",
                    "exposed_to": ["agent"],
                    "initial_value": initial[owner["name"]],
                    "normalization": {"kind": "minmax", "min": 0.0, "max": 1.0, "clip": True},
                    "bounds": None,
                }
            )

    _edit(pack / "groups.yaml", add_stock)
    spec = _compile(pack).get_level("L0_learned").token_spec
    variables = spec.traits["variable_element"]
    carried = {
        key.label: tuple(variables.names[index] for index in row)
        for key, row in zip(identity_keys(spec)["variable_element"], variables.rows, strict=True)
    }
    assert carried == {
        "fuel": ("burned_by_moving",),
        "hull": ("lost_to_hazards",),
        "stock@REFUEL": ("stocked",),
        "stock@REPAIR": ("stocked",),
    }


# --------------------------------------------------------------------------- parameters


def test_a_trait_parameter_exists_exactly_for_each_published_type_and_trait(tmp_path):
    pack = _copy(tmp_path, SHIP_A, "ship")
    # A trait only an unexposed variable, an undeployed affordance or an unobservable effect carries
    # is never published: no parameter.
    _add_unpublished(pack, unexposed=True)
    level = _compile(pack).get_level("L1_none")
    network = QNetwork(level.brain, obs_dim=level.token_spec.total_dims, action_dim=3, token_spec=level.token_spec)
    assert {name for name in network.state_dict() if "trait" in name} == {
        "encoder.trait_embeddings.variable_element.trait_burned_by_moving",
        "encoder.trait_embeddings.variable_element.trait_lost_to_hazards",
        "encoder.trait_embeddings.affordance.trait_repairs",
        "encoder.trait_embeddings.effect.trait_protective",
    }
    for name, parameter in network.named_parameters():
        if "trait_embeddings" in name:
            # The pack brain's interaction MLP hidden width, zero-initialised.
            assert parameter.shape == (16,) and not parameter.any()


def test_traits_named_like_parameter_dict_attributes_build_and_train_one_step(tmp_path):
    pack = _copy(tmp_path, SHIP_A, "ship")
    _set_members(pack, {"items": ["agent:fuel"], "type": ["agent:hull"]})
    level = _compile(pack).get_level("L1_none")
    torch.manual_seed(0)
    network = QNetwork(level.brain, obs_dim=level.token_spec.total_dims, action_dim=3, token_spec=level.token_spec)
    names = _trait_parameters(network)
    assert "encoder.trait_embeddings.variable_element.trait_items" in names
    assert "encoder.trait_embeddings.variable_element.trait_type" in names
    optimizer = torch.optim.Adam(network.parameters(), lr=0.1)
    obs = torch.rand(4, level.token_spec.total_dims)
    for layout in level.token_spec.compact_layout().types:
        for slot in range(layout.capacity):
            row = layout.start + slot * layout.compact_row_width
            obs[:, row] = 1.0
            if "context_index" in layout.dynamic_features:
                obs[:, row + layout.dynamic_features.index("context_index")] = 0.0
    network(obs).pow(2).sum().backward()
    optimizer.step()
    trained = dict(network.named_parameters())
    assert trained["encoder.trait_embeddings.variable_element.trait_items"].abs().sum() > 0
    assert trained["encoder.trait_embeddings.variable_element.trait_type"].abs().sum() > 0


def test_a_level_without_traits_builds_the_same_encoder_and_draws_the_same_rng(tmp_path):
    """Nothing else moved: the shared parameters are bitwise equal and the RNG ends equal."""
    stripped = _copy(tmp_path, SHIP_A, "stripped")
    _strip_traits(stripped)
    specs = [_compile(pack).get_level("L0_learned") for pack in (SHIP_A, stripped)]
    assert specs[1].token_spec.traits == {}
    built = []
    for level in specs:
        torch.manual_seed(7)
        network = QNetwork(level.brain, obs_dim=level.token_spec.total_dims, action_dim=3, token_spec=level.token_spec)
        built.append((network.state_dict(), torch.get_rng_state()))
    (traited, traited_rng), (plain, plain_rng) = built
    assert torch.equal(traited_rng, plain_rng)
    assert set(traited) - set(plain) == {name for name in traited if "trait_embeddings" in name}
    assert set(plain) <= set(traited)
    for name, tensor in plain.items():
        assert torch.equal(tensor, traited[name]), name


# --------------------------------------------------------------------------- the schema entry


def _schema_traits(spec: TokenSpec) -> dict[str, tuple[list[str], list[list[int]]]]:
    return {
        entry["type_name"]: (entry["trait_names"], entry["trait_rows"])
        for entry in canonical_observation_schema(spec)["types"]
        if "trait_names" in entry
    }


def test_the_observation_schema_names_traits_only_where_a_published_token_carries_one(tmp_path):
    published = _compile(SHIP_A).get_level("L1_none").token_spec
    assert _schema_traits(published) == {
        "affordance": (["repairs"], [[], [0]]),
        "effect": (["protective"], [[], [0]]),
        "variable_element": (["burned_by_moving", "lost_to_hazards"], [[0], [1]]),
    }
    stripped = _copy(tmp_path, SHIP_A, "stripped")
    _strip_traits(stripped)
    plain = _compile(stripped).get_level("L0_learned")
    assert _schema_traits(plain.token_spec) == {}

    # Traits only unpublished things carry: no entry, and the hash is that of the same pack with
    # no traits at all.
    hidden = _copy(tmp_path, SHIP_A, "hidden")
    _strip_traits(hidden)
    _add_unpublished(hidden, unexposed=True)
    unpublished = _compile(hidden).get_level("L0_learned")
    assert unpublished.token_spec.traits == {}
    assert _schema_traits(unpublished.token_spec) == {}
    bare = _copy(tmp_path, hidden, "bare")
    _set_traits(bare / "variables.yaml", "variables", {})
    _set_members(bare, {})
    _set_traits(bare / "effects.yaml", "effects", {})
    _set_traits(bare / "levels" / "L0_learned" / "affordances.yaml", "affordances", {})
    untraited = _compile(bare).get_level("L0_learned")
    assert unpublished.observation_schema_hash == untraited.observation_schema_hash


# --------------------------------------------------------------------------- the encoder reads traits


def _encoder(spec: TokenSpec, *, traits: str, seed: int) -> TokenSetEncoder:
    config = TokenSetConfig.model_validate(NONE_MLP)
    torch.manual_seed(seed)
    network = TokenSetEncoder(spec, config).double()
    with torch.no_grad():
        for name, parameter in network.named_parameters():
            parameter.normal_()
            if traits == "zero" and name.startswith("trait_embeddings."):
                parameter.zero_()
    return network


def _base(spec: TokenSpec, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1000 + seed)
    base = torch.rand(1, spec.total_dims, generator=generator, dtype=torch.float64)
    for layout in spec.compact_layout().types:
        for slot in range(layout.capacity):
            row = layout.start + slot * layout.compact_row_width
            base[0, row] = 1.0
            if "context_index" in layout.dynamic_features:
                base[0, row + layout.dynamic_features.index("context_index")] = 0.0
    return base


def _exchange_moves(spec: TokenSpec, type_name: str, lanes: tuple[str, ...], *, traits: str, seed: int) -> float:
    """How far the pooled output moves when slots 0 and 1 of a type exchange the given lanes."""
    layout = spec.compact_layout().get_type(type_name)
    assert layout is not None and layout.capacity == 2
    network = _encoder(spec, traits=traits, seed=seed)
    obs = _base(spec, seed)
    first, second = layout.start, layout.start + layout.compact_row_width
    if type_name == "effect":
        # Each effect slot names a different catalog entry, with different dynamic lanes.
        obs[0, first + layout.dynamic_features.index("context_index")] = 0.0
        obs[0, second + layout.dynamic_features.index("context_index")] = 1.0
    exchanged = obs.clone()
    for lane in lanes:
        offset = layout.dynamic_features.index(lane)
        exchanged[0, first + offset], exchanged[0, second + offset] = obs[0, second + offset], obs[0, first + offset]
    with torch.no_grad():
        return float((network(obs) - network(exchanged)).abs().max())


def _ship_spec() -> TokenSpec:
    return _compile(SHIP_A).get_level("L1_none").token_spec


@pytest.mark.parametrize("seed", range(3))
def test_exchanging_fuel_and_hull_values_moves_the_output_only_through_their_traits(seed):
    spec = _ship_spec()
    lanes = ("value_0", "value_1")
    assert _exchange_moves(spec, "variable_element", lanes, traits="random", seed=seed) > 1e-6
    assert _exchange_moves(spec, "variable_element", lanes, traits="zero", seed=seed) < 1e-9


@pytest.mark.parametrize("seed", range(3))
def test_exchanging_which_catalog_entry_each_effect_slot_names_moves_the_output_only_through_traits(seed):
    spec = _ship_spec()
    assert _exchange_moves(spec, "effect", ("context_index",), traits="random", seed=seed) > 1e-6
    assert _exchange_moves(spec, "effect", ("context_index",), traits="zero", seed=seed) < 1e-9


@pytest.mark.parametrize("seed", range(3))
def test_each_trait_vector_lands_on_the_rows_that_carry_it(seed):
    """Only burned_by_moving's vector is nonzero: with fuel hidden no present token carries it, so
    the output is that of all-zero traits; with hull hidden fuel still carries it."""
    spec = _ship_spec()
    zero = _encoder(spec, traits="zero", seed=seed)
    one = _encoder(spec, traits="zero", seed=seed)
    with torch.no_grad():
        one.trait_embeddings["variable_element"]["trait_burned_by_moving"].normal_()
    layout = spec.compact_layout().get_type("variable_element")
    assert layout is not None
    labels = [key.label for key in identity_keys(spec)["variable_element"]]

    def hidden(label: str) -> torch.Tensor:
        obs = _base(spec, seed)
        row = layout.start + labels.index(label) * layout.compact_row_width
        obs[0, row : row + layout.compact_row_width] = 0.0
        return obs

    with torch.no_grad():
        assert float((one(hidden("fuel")) - zero(hidden("fuel"))).abs().max()) < 1e-9
        assert float((one(hidden("hull")) - zero(hidden("hull"))).abs().max()) > 1e-6


def test_telemetry_names_every_trait_parameter_under_its_token_type():
    level = _compile(SHIP_A).get_level("L1_none")
    network = QNetwork(level.brain, obs_dim=level.token_spec.total_dims, action_dim=3, token_spec=level.token_spec)
    grouped = {id(parameter): group for group, parameters in network.telemetry_groups() for parameter in parameters}
    for name, parameter in network.named_parameters():
        if "trait_embeddings" in name:
            type_name = name.split(".")[2]
            assert grouped[id(parameter)] == f"Encoder/{type_name}", name


def _spatial_ship(tmp_path: Path) -> TokenSpec:
    """trait_roles_a on a 5x5 grid, REFUEL and REPAIR placed apart."""
    pack = _copy(tmp_path, SHIP_A, "spatial")
    for name in ("stratum.yaml", "functions.yaml", "movement.yaml"):
        shutil.copy(SUMS_ONLY / name, pack / name)
    arena = {
        "arena": {
            "structure_disclosure": "whole_region",
            "max_structure_regions": 0,
            "blocked": [],
            "axes": [{"size": 5, "boundary": "clamp"}, {"size": 5, "boundary": "clamp"}],
            "zones": {},
            "placement": {
                "resample": "every_episode",
                "affordances": {"REFUEL": {"type": "fixed", "at": [1, 1]}, "REPAIR": {"type": "fixed", "at": [3, 4]}},
            },
            "spawn": {"type": "random", "zone": None, "avoid_affordances": False},
        }
    }
    for level in ("L0_learned", "L1_none"):
        (pack / "levels" / level / "arena.yaml").write_text(yaml.safe_dump(arena, sort_keys=False))
    return _compile(pack).get_level("L1_none").token_spec


@pytest.mark.parametrize("seed", range(3))
def test_exchanging_two_affordances_positions_moves_the_output_only_through_their_traits(tmp_path, seed):
    spec = _spatial_ship(tmp_path)
    layout = spec.compact_layout().get_type("affordance")
    assert layout is not None
    lanes = tuple(lane for lane in layout.dynamic_features if lane != "presence")
    assert _exchange_moves(spec, "affordance", lanes, traits="random", seed=seed) > 1e-6
    assert _exchange_moves(spec, "affordance", lanes, traits="zero", seed=seed) < 1e-9


# --------------------------------------------------------------------------- reports


def _check(pack: Path, level: str, capsys) -> list[str]:
    capsys.readouterr()
    main(["check", str(pack), "--level", level, "--ticks", "2", "--seed", "0"])
    return capsys.readouterr().out.splitlines()


def test_check_names_each_trait_carried_once_and_each_trait_nothing_published_carries(tmp_path, capsys):
    pack = _copy(tmp_path, SHIP_A, "ship")
    _set_traits(pack / "levels" / "L1_none" / "affordances.yaml", "affordances", {"repairs": ["REPAIR"], "spendable": ["GONE"]})

    def gone(payload: dict[str, Any]) -> None:
        payload["affordances"]["affordances"].append({**payload["affordances"]["affordances"][0], "name": "GONE"})

    # GONE is declared in the pack's vocabulary and never enabled: its token is never published.
    for level in ("L0_learned", "L1_none"):
        _edit(pack / "levels" / level / "affordances.yaml", gone)
    _edit(pack / "groups.yaml", lambda payload: payload["groups"]["groups"].append(group("GONE", "affordance", [])))
    lines = _check(pack, "L1_none", capsys)
    trait_lines = [line for line in lines if line.startswith("Trait")]
    assert trait_lines == [
        "Trait carried by one thing: burned_by_moving (fuel). A trait on one thing is a name, not a role; "
        "slot_identity: learned does that without a declaration.",
        "Trait carried by one thing: lost_to_hazards (hull). A trait on one thing is a name, not a role; "
        "slot_identity: learned does that without a declaration.",
        "Trait carried by one thing: repairs (REPAIR). A trait on one thing is a name, not a role; "
        "slot_identity: learned does that without a declaration.",
        "Trait carried by one thing: protective (shielded). A trait on one thing is a name, not a role; "
        "slot_identity: learned does that without a declaration.",
        "Trait nothing published carries: spendable.",
    ]


def test_a_linear_mean_brain_reports_traits_on_always_present_tokens_and_still_compiles(capsys):
    lines = _check(SUMS_ONLY, "L1_sums_only_traits", capsys)
    assert (
        "Traits this brain cannot use: restful (on BED, FOOD). A linear row encoder under aggregator mean reads a trait "
        "only through which tokens are present, and these tokens are always present."
    ) in lines
    assert not any(line.startswith("Traits this brain cannot use") for line in _check(SUMS_ONLY, "L0_sums_only", capsys))


def test_a_flat_brain_reports_the_traits_it_never_reads(tmp_path, capsys):
    pack = _copy(tmp_path, SHIP_A, "flat")
    flat = BrainConfig.model_validate(
        {
            "reward": "reward",
            "description": "flat",
            "encoder": {"type": "flat_mlp", "hidden": [8], "activation": "relu", "dropout": 0.0, "layer_norm": False},
            "memory": {"type": "none"},
            "head": {"type": "q", "hidden": [8], "activation": "relu", "layer_norm": True, "dropout": 0.0},
        }
    )
    (pack / "brain.yaml").write_text(yaml.safe_dump({"brain": flat.model_dump(mode="json")}, sort_keys=False))
    lines = _check(pack, "L0_learned", capsys)
    assert (
        "Traits never read: this level's brain is flat_mlp, which reads slots by position. variables.traits, "
        "effects.traits, affordances.traits are declared."
    ) in lines


# --------------------------------------------------------------------------- the loader


def test_the_loader_rebuilds_traits_from_the_declarations_and_refuses_stored_rows_that_disagree():
    universe = _compile(SHIP_A)
    payload = universe.to_dict()
    assert CompiledUniverse.from_dict(payload).get_level("L1_none").token_spec.traits == universe.get_level("L1_none").token_spec.traits
    stored = payload["all_levels"]["L1_none"]["token_spec"]["traits"]
    # fuel and hull exchange their traits: a valid TypeTraits, but not what the declarations say.
    stored["variable_element"]["rows"] = [[1], [0]]
    with pytest.raises(ValueError, match="TokenSpec traits disagree with the traits rebuilt from the declarations"):
        CompiledUniverse.from_dict(payload)


def test_a_linear_mean_brain_can_use_traits_on_tokens_whose_presence_varies(tmp_path, capsys):
    pack = _copy(tmp_path, SUMS_ONLY, "partial")

    def partial(payload: dict[str, Any]) -> None:
        payload["level"]["active_vision"] = "partial"
        payload["level"]["vision_range"] = 0.5

    _edit(pack / "levels" / "L1_sums_only_traits" / "level.yaml", partial)
    lines = _check(pack, "L1_sums_only_traits", capsys)
    assert any(line.startswith("Brain reads sums only") for line in lines)
    assert not any(line.startswith("Traits this brain cannot use") for line in lines)
