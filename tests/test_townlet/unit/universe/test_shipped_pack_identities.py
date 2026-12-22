"""Every stamped identity of every shipped pack, pinned.

A change that is meant to preserve identity must leave this file alone. A change that is meant to
move identity updates the digests it moves and says why in its commit.

A stamp is a field a checkpoint, a transfer or a resume is checked against: every ``*_hash``
field of the compiled artifact (the family hashes, the token, action, variable and observation
hashes and ``vfs_hash``), the resume gate, the compiled schema version, the token spec's encoding
and transport versions, and the observation width. Left out is everything that records when,
where and from which bytes a pack was compiled: all of ``metadata``, including ``config_hash``,
the compile cache's fingerprint of the raw files, which a comment edit moves.

The stamps are pinned twice, so that a failure says what moved and not only that something did:
one digest per pack, and one digest per stamp field over all packs. A failure lists the fields
that moved and the packs that moved. It does not say which level, or the value before.

Against 39d876df33f, declaration 6 and artifact 1.98 change all 58 valid packs.
All 83 levels keep their compact widths and layouts. Token 2.2 identifies effect
subjects. Exact ticks change VFS, checked clock operands (including Workshop's
actions), temporal observations and the declarations that expose them. Grid
disclosure and sparse placement change arena identity. Stop order, brain reward
bindings, payment and measure contracts change their families and resume gates.

Against 027b471b57b, artifact 1.100, declaration 7.0.0 and expression semantics
``consumer-snapshot-v2`` move ``compiled_schema_version``, ``vfs_hash`` and
``resume_gate_hash`` in all 58 packs. Declared execution limits also move
``effects_hash`` in every pack with a command program. No shipped pack declares a
parallel group, an occupancy claim or a source affordance, so every action,
transition, token and layout hash stays.

Against 9d6d5e5f4f0, artifact 1.101 and expression semantics ``consumer-snapshot-v3``
move ``compiled_schema_version``, ``vfs_hash`` and ``resume_gate_hash`` in all 58 packs.
Exact effect counters also move ``effects_hash`` in the nine packs with effect hooks.
The spawn attempt rules move ``items_appearance_hash`` in the six packs that declare
appearance rules.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from scripts.validate_compiler_cli import CONFIGS_ROOT, EXPECTED_FAIL_DIRS, iter_config_dirs
from townlet.config import CONFIG_SCHEMA_VERSION
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION
from townlet.universe.compiled import COMPILED_SCHEMA_VERSION, CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import ENCODING_VERSION, TOKEN_TRANSPORT_VERSION

#: Version fields of the artifact that are identity. The versions under ``metadata`` name the
#: interpreter and libraries of the compile and are not.
_STAMPED_VERSIONS = frozenset({"compiled_schema_version", "encoding_version", "transport_version"})

EXPECTED_PACK_DIGESTS: dict[str, str] = {
    "L5_multi_agent": "ee49d160ad5cc6f8c4f51b9fb1a9b530dcb43a24a8416d5890fa446c07dc5987",
    "aspatial_test": "d1a0afdabbdc327109edc5c5ee02abd057b57185e98ca533b16862813ae2c424",
    "default_curriculum": "af675e14a2019330305f9af9eac6d080b45e89318b976e9ab1e81b43c1deaad2",
    "reference/dispatch_a": "c3d9612a1f11f5fdb1bfecd03cb2d8b1ec46c5b73c7b3932981db13aa96069ba",
    "reference/dispatch_b": "a3b5dd856100969067ff57538ace81fe5889da092b4ca1aaae1dba8ee0fd8d43",
    "reference/lunchbox": "058e45814f047995461c4fd69a47a3fe7c9eeb4977bd4a31728564898ee2da6d",
    "reference/model_pack": "22c20648b19aec95c99cb1635a8be979b54cb7af5131856b0e1b5702598b3bec",
    "reference/orbital_foundry": "bc3b5710969ce751324898fb3cc74d28eca921426810b671fd9c10563ce38ce5",
    "reference/workshop": "a5d02acbaf0cfc87974123bd4c035bc844b598bb7cb05865a1b826b3d4f2c691",
    "reference/zyjkl": "e1ae3f53ef55ab639c790b6913746f2d6b6a58fb56b1bd16a5ce373601e23289",
    "simple": "09e4e5bcb1fd82095054914ff3545a3c449d0f40e364958a4ad66897e61760ff",
    "static_epistemic_access": "adf990a319b65084adb419f41530dc62b45a4360aab65aefb3ed0fa93bca0221",
    "test/action_masking": "b0090ffecb4cf56c1c028f190ea37ce63f7d3b98df8eafb973c22660414bdb53",
    "test/action_space/aspatial": "d1a0afdabbdc327109edc5c5ee02abd057b57185e98ca533b16862813ae2c424",
    "test/action_space/continuous1d": "6a1f368bfcc0626b9a7ff8ac17c8457f65396bc6a376b7f48a7dcfe5a53b3f09",
    "test/action_space/grid2d": "a81a4cae18e97d64150c6b43c147136bd7fe24006591c3a5506bee54782e6a12",
    "test/affordance_yield": "948e45cac1f408448971bafc34d4d16f60da5848dc1433c34d04122fe3fec00d",
    "test/bac_remediation/dueling": "d3184c568f5c7ce11d887865da091f0b23810c17efdbd97852c93a464ac11b93",
    "test/bac_remediation/feedforward": "b13220c0efcbba819e8503af001e455f696fd1b7e637fc4be88fdda061a1dc3c",
    "test/bac_remediation/recurrent": "4771d32367f99a998ba443823ee8dbf8387db95abd56f56f86f692c7b3735bc4",
    "test/bac_remediation/token_set": "e39f8935c801581d361e5f89fac2f8181e0077b79b729689cb56aef5649548a1",
    "test/check_wait": "655865a9fb5d22a80280eb31ee1e24a6f61e850d7a03581a36777f1eaddc99be",
    "test/drive_recipes": "d1a8e8db9d9d4b51e23a2fe0ce26ea145ae556637a33a9ef7059570092606074",
    "test/drive_vfs_variable": "8f901f629636d0bf85b4453b1460bb583c31d80050643465f35db5cfbe1f13ab",
    "test/effect_twins": "b5312b53fb09e832addfa69f8b037ed4178f7b028f603e807f32b0d980ce627b",
    "test/effects_smoke": "229a110f3415f5aae8c02d3ad8cf9bb150918ae0c2b1cc71b925c73a1a0ee252",
    "test/episode_lanes": "faf7bcd8fcd85b51c43a8a61a1c973812b972ac95c5aa521d65d90a6c4ca9366",
    "test/gridnd_4d_pack": "dc2bea32539342578d14e3bd4ac6d14765a3e0f63fd6b0f0d060c179a50b39e9",
    "test/item_profile_rows": "e4c3b3882d5a52e941f737fa96046c3d07449e7261bf52d8c641c7165c8b87b8",
    "test/items_smoke": "7eb382a9064404350ea1dea107c4dbbaf37807f1b3d0221038592192c8ed1df4",
    "test/legality_trade": "9a4d721a8586a39c0b493da283778551e688dcb29d483f20514640f56c836dee",
    "test/meters_fixtures/colocated_gate": "2a05638d8aac353097cc35837de588a025f4054f73badc164471a3349ab6e706",
    "test/meters_fixtures/hours_exposed": "c3327c147f2315dca3de4fbf8e89d757eb3b2e7f56a5df319c1ce99e27578c53",
    "test/meters_fixtures/interact_cost_when": "251ff7d73686f0926045f28feccedfcca945c366d878d4a8f033f5f6af72622b",
    "test/meters_fixtures/lethal_tie": "55dad6d15f51f771bdc7cb9ef572b2a99bfcea4f41d49a02ad569ffb28e972a3",
    "test/meters_fixtures/modulated_multitick": "31edcd8d2783b0280dd063060c84d5b473a592ca3cb61685f5dc17a2887dd58f",
    "test/meters_fixtures/wrapping_hours": "4d3b6c2bf72ee97f45aac4df5b743b5416bcc84f9507a9c2d35d089e83594fc1",
    "test/model_config": "814029af3044e6fd6ef612c09797c88e41b88fb7a61a4e3ee38bcecb21e067e7",
    "test/model_config_12meter": "fc9dadac1594ded537b75a559da6e53ea97e411114812fb5e539309336942954",
    "test/model_config_4meter": "ee3f676a3a5fdff21c1f3cba07e0d98df2acebc8972a43b333f96ae3630b4de2",
    "test/substrate_variants/boundary_wrap": "a818f3536414c7ba76be0c9303678cac60a11e7d7e8e7d51e199f5d652491869",
    "test/substrate_variants/cubic_partial": "14baedadbc7d155ca799c70227abfe599986bc037f9a72dd7d1e492e3539f666",
    "test/substrate_variants/rect": "10f292e59ce11a385554f4c482400d828b5dd76afaf42100b5b4dea861df035e",
    "test/terminal_goal": "db794d3013ae264b6370697768f38681c16deb31b745a0868a63d60d9ae2bf38",
    "test/token_none_distinct": "6ae1f0f76c0237aff60b44b235720a750387e96b917c7c50b01fa099a8b22f99",
    "test/token_set_smoke": "65d063112b7a9ac4f9efb92c9bd7b8c67d0fad803d8a1c586152dabed4365ade",
    "test/token_sums_only": "c1e47920763c184335acc1da7a7190c023171398ac1c3d10b45dc8a4bdda5de4",
    "test/token_transfer_a": "83ae566de3134e7dc3e8e001605d3dff6b74da9d9c23260ae67d11ebb40d7141",
    "test/token_transfer_b": "d163757e77b9b3fbacf604d06962bfb1f0aa7197917688bbfa1e5712bf26db0b",
    "test/token_transfer_c": "331c41c8bc1abc371309611fcb4565743c2f4885ba7e30d7efc240edf313e524",
    "test/trait_roles_a": "6fb201dc703fdbc9aa756cde2d340ac90eeca4f8e9e76809a6a25d64ee90a4ad",
    "test/trait_roles_b": "56dd15b7dfa0ddc416f4507d2fcc8b35959ab59f5864c8a2c3fa8428b29b6673",
    "test/two_rooms": "27edbf89c5c37754b4f62e0262c8046ffef894e7ebaf2eb4265d6780660374bc",
    "test/two_zones": "b5c96b893e5546a830d90cc5923d712743a9d225475cf07e8203f83f838f732e",
    "test/vfs_bar_access": "8edaef1ad935a419418aa33d223854b85a06fba606952ea88151433a8c213bf3",
    "test/vfs_dependency_chain": "fc32700fafbd0f927e971d84a4712cd5b3dfe98cecb8dedcf32bab80b1c137d1",
    "trial002_money_log_gdp": "44fc38460867d529134c55f4b952f20214f4e2f64ae904ff9efc07777f3ac828",
    "trial_k_cold": "9784f6660ed8cdc9335c42967b1a8372f906fe79a9180010c99ced202ead57f1",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "a15fc2beb81e0fcfa3c0150bca3010f395cdf8717a4272ceded6419bcc552f6d",
    "actions_hash": "bdff5ad9005ae26e372c57b692e3d350f0f1dc458ab656f62b4c6dae72665738",
    "affordances_hash": "66f48215e4c080f4094673cce5ff1c99a676b64c8802e54f3c8813cc78380856",
    "arena_hash": "ff6026f13552406e1abecc913be6768b659b3caf3b13c6cbd1ce7cd1ddb16c8b",
    "brain_hash": "7c24cf40d46cc90625c7a2909036050e426ee69787b4f0f1632ab77a841c9f91",
    "compiled_schema_version": "637bf1aa940e906b287952c309bd17e4d13ad02882073a92c63f4581eaad2401",
    "drive_hash": "c2c9e0621db6a9cd9ed531d6679da1fc22a198a4f3464acb66142f6b95c84577",
    "effects_hash": "182a958b737090a3f8e80261dd91f000bb842583287edc65c96531015b5addcb",
    "encoding_version": "5219a2ecf3584e4e3cb26324469bd6eb1c933e4c840f63956b196565db4783f2",
    "evaluation_hash": "74cdd833d583143054f43603ccbdd70f948d1acaab64f62ffa5ce7cec08a71a0",
    "evaluation_worlds_hash": "163ee9b07bdda3762c0c52d9cd3fa167659f962366ceb80a31860706695192c0",
    "experiment_hash": "a286aa515555460cc292555e97dd5376b6be094ac63c03018876ed256c874895",
    "groups_hash": "b262ec04c933a784612b58cfe602b6f212d4efb0e1de0d32b18b9fea234aa5b3",
    "items_appearance_hash": "a1edd1e37fc0d9efe443b7ac6ca5c70e13bbcc20a4d21039d2044dd376a528ba",
    "items_hash": "1efdc6a576ae395791ce581806a9cf1baabf13f47f08478ffbe32e3db6f340a3",
    "layout_hash": "7576cfb3e72cd944ed253e1a3c114f93c3f85b714e48a613759ca26d99fff92e",
    "learner_hash": "2b9dda722c1aea88e4ad193d0602362686bc78808ef05242534f4a2ff59a8155",
    "level_hash": "91be8993cca2980761ee4ebee40d62ed60fc312ff98861f0acd55fceb87f899a",
    "measures_hash": "d4ddf7f40af5816dafc3f82d873d037da6c3884222abe99c0a7388880fd31f73",
    "observation_schema_hash": "8206579560e40b77331afbb8757bc3bde75d1b25c552495323db03e784448b57",
    "pack_brain_hash": "6838fcbe16780d46abe5da69e3b1f791f6a8c826cbf0e098c3a1d73d36cd785c",
    "resume_gate_hash": "062e5fbac7964b99282aa4b414f5ae188ce79b7b404b7e7518a950d352a0f62c",
    "rules_hash": "a85483a4299da55a5233742acf95f6493248413e96fb1090de7047ab53fb4b09",
    "run_hash": "127a531f7decc217081d6e97310b438fdcc5264670df0fa257d672671b3717dc",
    "stratum_hash": "42e3cc8825c6555c65f3f7d602bfd88e4557369b9cc22bf4b91a771f0ef4932c",
    "terminals_hash": "2f30d78f6c35099d8fe0abfe0443f1e6ab66454a566a29b3db5b88f725ef3b02",
    "token_type_schema_hash": "bde285b7429ebb1ed8c4ee29270d3be36fdf697b6d0c8ec59ee95f1c1f809647",
    "total_dims": "eff2601e75d6c4ecce8ef680c34a56c4653092ed488e97255706f6befbbcf729",
    "transition_graph_hash": "b22383bf1ce9199e40079c5bb4c1e45b543e1a5adc85cca20ec1552bc458d50c",
    "transport_version": "d69f63ba218ac4f2aaca30d7771de6baa60d3d3348d851ef4d6836529b586481",
    "variable_schema_hash": "246e3ccaaf90a8b4256fca15c215683edf636ec5c08946d046ebec475ce4146f",
    "variables_hash": "fc10230704210e88abd0ffde880304ad1a7eafb74638d43975085d0b7ec11ece",
    "vfs_hash": "125f5c75c5354602be6a73cce484b8a58274bd7479ffdec3ca293577db491001",
}

#: Fields whose name ends in ``_hash`` and are not identity. ``config_hash`` is the compile
#: cache's fingerprint of the raw file bytes: a comment edit moves it and every identity stays,
#: which is why a checkpoint is not stamped with it.
_NOT_IDENTITY = frozenset({"config_hash"})


def _stamps(payload: Any, path: str) -> dict[str, Any]:
    """Every stamped field of a serialized artifact, by its path."""
    found: dict[str, Any] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            where = f"{path}/{key}"
            if isinstance(value, dict | list):
                found.update(_stamps(value, where))
            elif (key.endswith("_hash") and key not in _NOT_IDENTITY) or key in _STAMPED_VERSIONS:
                found[where] = value
    elif isinstance(payload, list):
        for index, value in enumerate(payload):
            found.update(_stamps(value, f"{path}[{index}]"))
    return found


def stamped_identities(universe: CompiledUniverse) -> dict[str, Any]:
    """The identities a checkpoint, a transfer or a resume of this pack is checked against."""
    stamps = _stamps(universe.to_dict(), "")
    for name, level in universe.all_levels.items():
        stamps[f"/all_levels/{name}/resume_gate_hash"] = universe.resume_hash_for_level(name)
        stamps[f"/all_levels/{name}/total_dims"] = level.token_spec.total_dims
    return stamps


def shipped_stamps() -> dict[str, dict[str, Any]]:
    """The stamped identities of every shipped pack that compiles, by pack."""
    stamps: dict[str, dict[str, Any]] = {}
    for pack in iter_config_dirs(CONFIGS_ROOT):
        if pack.name in EXPECTED_FAIL_DIRS:
            continue
        universe = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
        stamps[pack.relative_to(CONFIGS_ROOT).as_posix()] = stamped_identities(universe)
    return stamps


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def pack_digests(stamps: dict[str, dict[str, Any]]) -> dict[str, str]:
    """One digest of all its stamps per pack."""
    return {pack: _digest(fields) for pack, fields in stamps.items()}


def stamp_digests(stamps: dict[str, dict[str, Any]]) -> dict[str, str]:
    """One digest per stamp field over every pack and level that carries it.

    A field is named by the last part of its path, so ``layout_hash`` covers every level's.
    """
    by_field: dict[str, dict[str, Any]] = {}
    for pack, fields in stamps.items():
        for path, value in fields.items():
            by_field.setdefault(path.rsplit("/", 1)[1], {})[f"{pack}:{path}"] = value
    return {field: _digest(values) for field, values in sorted(by_field.items())}


def moved_report(stamps: dict[str, dict[str, Any]], expected_packs: dict[str, str], expected_stamps: dict[str, str]) -> list[str]:
    """What differs from the record: the stamp fields that moved, then the packs, each as a
    line of the dict it replaces. Empty when nothing moved."""
    packs, fields = pack_digests(stamps), stamp_digests(stamps)
    lines: list[str] = []
    for what, found, expected in (("packs that compile", packs, expected_packs), ("stamp fields", fields, expected_stamps)):
        if sorted(found) != sorted(expected):
            lines.append(f"{what}, gone: {sorted(set(expected) - set(found))}, new: {sorted(set(found) - set(expected))}")
    moved_fields = {field: digest for field, digest in fields.items() if field in expected_stamps and digest != expected_stamps[field]}
    moved_packs = {pack: digest for pack, digest in packs.items() if pack in expected_packs and digest != expected_packs[pack]}
    if moved_fields:
        lines.append(f"{len(moved_fields)} of {len(fields)} stamp fields moved (EXPECTED_STAMP_DIGESTS):")
        lines.extend(f'    "{field}": "{digest}",' for field, digest in sorted(moved_fields.items()))
    if moved_packs:
        lines.append(f"{len(moved_packs)} of {len(packs)} shipped packs moved (EXPECTED_PACK_DIGESTS):")
        lines.extend(f'    "{pack}": "{digest}",' for pack, digest in sorted(moved_packs.items()))
    return lines


def test_engine_versions_are_the_recorded_ones() -> None:
    assert {
        "declaration_schema": CONFIG_SCHEMA_VERSION,
        "compiled_schema": COMPILED_SCHEMA_VERSION,
        "checkpoint_format": CHECKPOINT_FORMAT_VERSION,
        "encoding": ENCODING_VERSION,
        "transport": TOKEN_TRANSPORT_VERSION,
    } == {
        "declaration_schema": "7.0.0",
        "compiled_schema": "1.101",
        "checkpoint_format": 40,
        "encoding": "token-2.2",
        "transport": "compact-1",
    }


def test_the_stamp_walk_reads_every_identity_and_no_provenance() -> None:
    universe = UniverseCompiler().compile(CONFIGS_ROOT / "test" / "items_smoke", use_cache=False, write_cache=False)
    stamps = stamped_identities(universe)
    level = "/all_levels/L0_smoke"
    for field in ("layout_hash", "observation_schema_hash", "token_type_schema_hash", "vfs_hash", "variable_schema_hash", "brain_hash"):
        assert f"{level}/{field}" in stamps
    for field in ("items_hash", "variables_hash", "groups_hash", "compiled_schema_version"):
        assert f"/{field}" in stamps
    assert stamps[f"{level}/total_dims"] == 487
    # Nothing under `metadata` is identity: it holds when, where and from which bytes.
    assert universe.to_dict()["metadata"]["config_hash"]
    assert not [path for path in stamps if path.startswith("/metadata/")]


def test_a_moved_stamp_is_reported_by_its_field_and_its_pack() -> None:
    recorded = {
        "one": {"/all_levels/L0/layout_hash": "a", "/all_levels/L0/vfs_hash": "b", "/items_hash": "c"},
        "two": {"/all_levels/L0/layout_hash": "d", "/all_levels/L1/layout_hash": "e", "/items_hash": "f"},
    }
    packs, fields = pack_digests(recorded), stamp_digests(recorded)
    assert sorted(fields) == ["items_hash", "layout_hash", "vfs_hash"]
    assert moved_report(recorded, packs, fields) == []

    moved = {"one": dict(recorded["one"]), "two": dict(recorded["two"], **{"/all_levels/L1/layout_hash": "moved"})}
    report = moved_report(moved, packs, fields)
    assert report[0] == "1 of 3 stamp fields moved (EXPECTED_STAMP_DIGESTS):"
    assert report[1].startswith('    "layout_hash": "')
    assert report[2] == "1 of 2 shipped packs moved (EXPECTED_PACK_DIGESTS):"
    assert report[3].startswith('    "two": "')
    assert len(report) == 4

    fewer = {"one": recorded["one"]}
    assert moved_report(fewer, packs, fields)[0] == "packs that compile, gone: ['two'], new: []"


def test_every_shipped_pack_keeps_its_stamped_identities() -> None:
    report = moved_report(shipped_stamps(), EXPECTED_PACK_DIGESTS, EXPECTED_STAMP_DIGESTS)
    assert not report, (
        "The stamped identities of the shipped packs differ from the record. If that is intended, record the new digests "
        "and say what moved and why:\n" + "\n".join(report)
    )
