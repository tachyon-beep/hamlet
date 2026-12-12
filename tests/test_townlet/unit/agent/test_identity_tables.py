"""`slot_identity: learned` tables are keyed by the declared thing a token stands for, not its slot.

- A static type's table has one row per identity key; each slot reads its key's row. The rows of
  one item-profile variable share a key, so every owner slot reads one row.
- The effect table has one row per catalog entry; a present effect token reads the row its
  `context_index` lane selects, so an effect is identified wherever the runtime put it.
- Neither table draws RNG: every other parameter is seeded exactly as under `none`.
- `filler_ref` is unchanged; an affordance-scope variable's row is keyed by its affordance's name,
  not by the slot the affordance happens to occupy.
"""

from __future__ import annotations

import shutil
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch
import yaml

from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs, resolve_primary_level
from townlet.agent.networks import TokenSetEncoder
from townlet.config.brain_config import TokenSetConfig
from townlet.environment.token_publishers import parse_filler_ref
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import TokenSpec, identity_keys

EFFECT_TWINS = Path("configs/test/effect_twins")
ITEM_ROWS = Path("configs/test/item_profile_rows")
YIELD = Path("configs/test/affordance_yield")
MLP_MEAN = {"row_encoder": {"mode": "interaction_mlp", "hidden_width": 64}, "aggregator": {"type": "mean"}}


@cache
def _spec(pack: Path, level: str) -> TokenSpec:
    return UniverseCompiler().compile(pack, primary_level=level, use_cache=False, write_cache=False).get_level(level).token_spec


def _encoder(spec: TokenSpec, slot_identity: str, *, seed: int = 0) -> TokenSetEncoder:
    config = TokenSetConfig.model_validate({"type": "token_set", "token_embed_dim": 8, "slot_identity": slot_identity, **MLP_MEAN})
    torch.manual_seed(seed)
    return TokenSetEncoder(spec, config).double()


def _effect_obs(spec: TokenSpec, entries: tuple[int, int]) -> torch.Tensor:
    """Every other token absent; effect slots 0 and 1 present with remaining fractions 0.2 and 0.9,
    naming catalog entries ``entries``."""
    layout = spec.compact_layout().get_type("effect")
    assert layout is not None
    obs = torch.zeros(1, spec.total_dims, dtype=torch.float64)
    lanes = layout.dynamic_features
    for slot, (entry, remaining) in enumerate(zip(entries, (0.2, 0.9), strict=True)):
        row = layout.start + slot * layout.compact_row_width
        obs[0, row + lanes.index("presence")] = 1.0
        obs[0, row + lanes.index("context_index")] = float(entry)
        obs[0, row + lanes.index("remaining_fraction")] = remaining
        obs[0, row + lanes.index("live_intensity")] = 1.0
    return obs


def test_the_effect_table_has_a_row_per_catalog_entry_selected_by_context_index():
    spec = _spec(EFFECT_TWINS, "L0_effects")
    encoder = _encoder(spec, "learned")
    assert encoder.slot_embeddings is not None
    assert tuple(encoder.slot_embeddings["effect"].shape) == (len(identity_keys(spec)["effect"]), 64)
    assert len(identity_keys(spec)["effect"]) == 2
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.normal_(generator=torch.Generator().manual_seed(7))
        encoder.slot_embeddings["effect"].normal_(generator=torch.Generator().manual_seed(8))
        moved = (encoder.pooled_embedding(_effect_obs(spec, (0, 1))) - encoder.pooled_embedding(_effect_obs(spec, (1, 0)))).abs().max()
        assert moved > 1e-6
        encoder.slot_embeddings["effect"].zero_()
        still = (encoder.pooled_embedding(_effect_obs(spec, (0, 1))) - encoder.pooled_embedding(_effect_obs(spec, (1, 0)))).abs().max()
        assert still < 1e-12


def test_effect_identity_follows_the_entry_not_the_slot():
    """One present effect naming entry 0 reads the same embedding in slot 0 as in slot 1."""
    spec = _spec(EFFECT_TWINS, "L0_effects")
    encoder = _encoder(spec, "learned")
    layout = spec.compact_layout().get_type("effect")
    assert layout is not None and encoder.slot_embeddings is not None
    with torch.no_grad():
        for parameter in encoder.parameters():
            parameter.normal_(generator=torch.Generator().manual_seed(3))

    def alone(slot: int, entry: int) -> torch.Tensor:
        obs = torch.zeros(1, spec.total_dims, dtype=torch.float64)
        row = layout.start + slot * layout.compact_row_width
        obs[0, row] = 1.0
        obs[0, row + layout.dynamic_features.index("context_index")] = float(entry)
        obs[0, row + layout.dynamic_features.index("remaining_fraction")] = 0.5
        with torch.no_grad():
            return encoder.pooled_embedding(obs)

    assert torch.equal(alone(0, 1), alone(1, 1))
    assert not torch.allclose(alone(0, 0), alone(0, 1))


@pytest.mark.parametrize("pack, level", [(EFFECT_TWINS, "L0_effects"), (ITEM_ROWS, "L0_items")])
def test_learned_tables_draw_no_rng_and_change_no_other_parameter(pack, level):
    spec = _spec(pack, level)
    none, none_rng = _encoder(spec, "none", seed=11), torch.get_rng_state()
    learned, learned_rng = _encoder(spec, "learned", seed=11), torch.get_rng_state()
    assert torch.equal(none_rng, learned_rng)
    learned_state = learned.state_dict()
    for name, value in none.state_dict().items():
        assert torch.equal(value, learned_state[name]), name
    assert {name for name in learned_state if name not in none.state_dict()} == {
        f"slot_embeddings.{type_name}" for type_name in learned.slot_embeddings or ()
    }


def test_the_rows_of_an_item_profile_variable_share_one_table_row():
    spec = _spec(ITEM_ROWS, "L0_items")
    keys = [key.label for key in identity_keys(spec)["variable_element"]]
    assert keys == ["energy", "cell:charge", "cell:charge"]
    encoder = _encoder(spec, "learned")
    assert encoder.slot_embeddings is not None
    assert tuple(encoder.slot_embeddings["variable_element"].shape) == (2, 64)
    assert encoder._slot_key_index_variable_element.tolist() == [0, 1, 1]


def _yield_pack(tmp_path: Path, order: tuple[str, ...]) -> Path:
    """A copy of the pack with its affordances declared in ``order`` (the slot order follows it)."""
    pack = tmp_path / "pack"
    shutil.copytree(YIELD, pack, ignore=shutil.ignore_patterns(".compiled"))
    path = pack / "affordances.yaml"
    document: dict[str, Any] = yaml.safe_load(path.read_text())
    by_name = {entry["name"]: entry for entry in document["affordances"]["affordances"]}
    document["affordances"]["affordances"] = [by_name[name] for name in order]
    path.write_text(yaml.safe_dump(document, sort_keys=False))
    return pack


def test_affordance_row_keys_name_their_affordance_whatever_its_slot(tmp_path):
    shipped = _spec(YIELD, "L1_partial")
    refs = [binding.filler_ref for binding in shipped.get_type("variable_element").slot_bindings]
    rows = [
        (ref, key.label)
        for ref, key in zip(refs, identity_keys(shipped)["variable_element"], strict=True)
        if ref.startswith("yield_amount")
    ]
    assert rows == [
        ("yield_amount[0]", "yield_amount@SLEEP"),
        ("yield_amount[1]", "yield_amount@WORK"),
        ("yield_amount[2]", "yield_amount@DOCTOR"),
        ("yield_amount[3]", "yield_amount@COOK"),
    ]
    reordered = UniverseCompiler().compile(
        _yield_pack(tmp_path, ("COOK", "WORK", "SLEEP", "DOCTOR")), primary_level="L1_partial", use_cache=False
    )
    spec = reordered.get_level("L1_partial").token_spec
    refs = [binding.filler_ref for binding in spec.get_type("variable_element").slot_bindings]
    rows = [
        (ref, key.label) for ref, key in zip(refs, identity_keys(spec)["variable_element"], strict=True) if ref.startswith("yield_amount")
    ]
    assert rows == [
        ("yield_amount[0]", "yield_amount@COOK"),
        ("yield_amount[1]", "yield_amount@WORK"),
        ("yield_amount[2]", "yield_amount@SLEEP"),
        ("yield_amount[3]", "yield_amount@DOCTOR"),
    ]


def test_every_shipped_variable_ref_parses_and_every_shipped_token_set_table_has_one_row_per_slot():
    """`filler_ref` keeps its `id[n]` form, and on every shipped token_set level but the item-row
    example each static type's keys are distinct, so a learned table has one row per slot (a
    detector, not a target)."""
    for pack in [*iter_config_dirs(CONFIGS_ROOT), CONFIGS_ROOT / "aspatial_test"]:
        if pack.name in EXPECTED_FAIL_DIRS or pack.relative_to(CONFIGS_ROOT).as_posix() == "test/item_profile_rows":
            continue
        universe = UniverseCompiler().compile(pack, primary_level=resolve_primary_level(pack), use_cache=False)
        for name, level in universe.all_levels.items():
            spec = level.token_spec
            element = spec.get_type("variable_element")
            assert element is not None
            for binding in element.slot_bindings:
                base, index = parse_filler_ref(binding.filler_ref)
                assert binding.filler_ref == (base if "[" not in binding.filler_ref else f"{base}[{index}]")
            if level.brain.encoder.type != "token_set":
                continue
            for type_name, keys in identity_keys(spec).items():
                token_type = spec.get_type(type_name)
                assert token_type is not None
                if keys and type_name != "effect":
                    assert len(set(keys)) == token_type.capacity, (pack, name, type_name)
