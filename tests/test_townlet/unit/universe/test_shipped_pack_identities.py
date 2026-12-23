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

Against 7f4c970f879, artifact 1.102 adds ``practice_hash`` and ``candidate_hash`` to every
level, both null in the 58 packs that declare neither. ``practice`` gates resume, so its
null joins the gate and ``resume_gate_hash`` moves in all 58 with ``compiled_schema_version``.
Their other stamps stay. ``test/practice_counters`` is a new pack. It joins the corpus of
every field, so each field digest is recorded again.

Against 9d548295440, artifact 1.103 can hold a pack's functions. No shipped pack declares any,
so ``compiled_schema_version`` is the only stamp that moves, in all 59 packs.

Against c64a6c2f0b1, artifact 1.104 and declaration 8.0.0 add ``movement_hash`` to every level,
null in the 12 packs without space. The transition schedule gains the move programs, so
``transition_graph_hash``, ``vfs_hash`` and ``resume_gate_hash`` move in all 59 packs with
``compiled_schema_version``. Every other stamp stays, the token and layout hashes included.

Against e54eac8af1d, artifact 1.105 and expression semantics ``consumer-snapshot-v4`` move
``compiled_schema_version``, ``vfs_hash`` and ``resume_gate_hash`` in all 59 packs. ``agent_id``
is an ``agent_ref`` and no longer an ``int``. The names an action or a rule can read are part of
its checked expression, so ``action_schema_hash``, ``actions_hash``, ``rules_hash`` and
``transition_graph_hash`` move with it, though no shipped pack reads ``agent_id``. The token and
layout hashes stay.

Against 76dec224520, artifact 1.106 and declaration 9.0.0 drop ``experiment_name``, which nothing
read. ``experiment_hash`` and ``compiled_schema_version`` move in all 59 packs. No other stamp
moves. ``experiment_hash`` is recorded and never compared, so ``resume_gate_hash`` stays.

On top of that, effect semantics ``creation-order-v1`` move ``effects_hash`` and
``resume_gate_hash`` in the nine packs that define effects. An empty catalog keeps its hash, so the
other 50 packs keep every other stamp.

The field digests cover pack names as well as values. Renaming ``test/bac_remediation`` to
``test/brain_variants`` records all 36 again. No pack digest moved, and the old name reproduces
every earlier field digest.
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
    "L5_multi_agent": "3b54bedce15b696bbe178f665ffe49b8953faf9a6901372e9109a5f31a8cba8b",
    "aspatial_test": "6e09002a785c2d07fd57746b06ad521c9ad02a7c44385924754a18cb9bcb1a31",
    "default_curriculum": "d3927692de44cc54063f974bef1304f1b81b513802984abb2303b42d6316feff",
    "reference/dispatch_a": "a6fe10d6c8d79094b060916d364e3c132a633d8c562f22f6c47a8b99893d368c",
    "reference/dispatch_b": "24b4fa3239588e721c01265f1f866df873afce320000717c4038da369988968a",
    "reference/lunchbox": "caf09116c5311ef5a4572341780c1c4ca0219247df93981ef284d3fc68ae338c",
    "reference/model_pack": "88512617a69db417ec117c1e65bf4b1e19893ab55a22a393ae470000f91c5766",
    "reference/orbital_foundry": "1233229967dc1bd75316b671341cb0ab140f109de0f32ae19429b1b25781c16f",
    "reference/workshop": "0b7e43908301b0de3c135c8a6d0dae9daee03327794cb0fc173dd86fc4470cdb",
    "reference/zyjkl": "3175a8b2e23e5ce71218d57a4a139eb0a8db8fdc739068f7067a4fc8893c490c",
    "simple": "8d339e0e4de623b1c5ab0de6cd6a1ab1c27400837792cc83821de00be8ad7707",
    "static_epistemic_access": "005b1e65fb09df050f3a88d78c99d1007471e2ba09ff085a6fa6d3f9da804877",
    "test/action_masking": "d02d37d4e6e4fed0292f20184121867d503419a6364a72550a2b706f8e537f28",
    "test/action_space/aspatial": "6e09002a785c2d07fd57746b06ad521c9ad02a7c44385924754a18cb9bcb1a31",
    "test/action_space/continuous1d": "53aae28c3ab3d3a78b0190ca1d2b767d8e190aa85eb68f1edc37a3dcc0792220",
    "test/action_space/grid2d": "093b91eff4cbbc466ff0bc365f266a34c9f1298921b8e620afe98409a245c033",
    "test/affordance_yield": "f2adf69206d587a2566a746cf9547e8fac160faefca7a5db38bed9291f3071f5",
    "test/brain_variants/dueling": "0d58ebc06c8820df80cb926fd0390471996b398c4fe09d17c6bbbec12d0de732",
    "test/brain_variants/feedforward": "020a1a741a6a36db97684fc5216a77db7c72b22823bf372a2f527dbf4b3888f2",
    "test/brain_variants/recurrent": "258f04506bd89c5a8a3aac38661f534b9eb8b7a9eda7812bb261834226dd3fb6",
    "test/brain_variants/token_set": "74d811f6b201000e6980fc2185fcad0c07ca4964adbcda2250d004445eca74ad",
    "test/check_wait": "16fede8ac6f4057de7e3585d66c221e72f8498dcbccf8abe7a04a3682f30bec0",
    "test/drive_recipes": "6e456e669d55bd0d84a5ba655df6adcb637a4141a54ddb94c70310848193be40",
    "test/drive_vfs_variable": "077d2d7542d3b43a04120dc6bc9f85321a1a54553c93e6717a30985e6ffabb15",
    "test/effect_twins": "ead534518077bb0d1c01622c529a0d2069e157be81e40e751054cebbf2feb057",
    "test/effects_smoke": "70149e3e97de75c4c889f3f1dffeb97d158fbf1ff6f5d12fd04ee47889039081",
    "test/episode_lanes": "30c8ea647c907126ddaf16fe0f88203447f098523db2e981989a84b0d260445c",
    "test/gridnd_4d_pack": "83cf9cabd9f0f76fdee2ee344bacea6780ca4cf32ea21ce9f23c0551049f9965",
    "test/item_profile_rows": "3a84c70d5221394b39266c47d44e2e50cacf76729ef3512eb7e7fe2a4a440e04",
    "test/items_smoke": "2341b2aae7ea81a60ad1bbf98012482138a5d55b1539dcd1437b0db51cc2d266",
    "test/legality_trade": "7cd350fd1549ed52ed53f5c089b15cee9b725b982e1d08621edc496b33ee7bc6",
    "test/meters_fixtures/colocated_gate": "89f12010b6a9c88da8e04c569b8e3fa00f9b8b90987777ac8d054157a8ec7eb2",
    "test/meters_fixtures/hours_exposed": "8d192fa2c67467a266c70d2301f7ce44b710572dbf39187dd7c937bc836a4547",
    "test/meters_fixtures/interact_cost_when": "7971228102603432c8c4249d425f22fec279d013102095c385358f8f28225837",
    "test/meters_fixtures/lethal_tie": "e6fc63834294a42d96ccc4706a34503376777e253d63a1cee5b0861a6a313509",
    "test/meters_fixtures/modulated_multitick": "6b539d07dc66e8d55d81605dee4a474a910e414d015c410e01e93efbb6549783",
    "test/meters_fixtures/wrapping_hours": "7caae53a9b601dd2f52b20ddcd3fd9b146c0bed24ba949f5e319ae6955f8e489",
    "test/model_config": "b140323fca63fe8a2842034d4ab7a47036e4db966428bcd5f2510ac0158b1df0",
    "test/model_config_12meter": "33c1da556de4fd0dd8a1d1c53144d013a56a3b24222f36c89cdb4c0422dc206a",
    "test/model_config_4meter": "538066ea472bc8d5890ad2436f6ce8ca57c8926deee3907f9f9d724674c3f45d",
    "test/practice_counters": "fe2bdf018ccc636dd9894bee5a46b40202e715cc0e7fdf4a63751358e15507f5",
    "test/substrate_variants/boundary_wrap": "d64c179d889efbdc08196a1be6b5ff2ed5fd06f00d618c68eabcfc869c782172",
    "test/substrate_variants/cubic_partial": "f854963ca495aeab15bed2d133f1f2183e8865649381d5fc6a35dac6f01cca3c",
    "test/substrate_variants/rect": "f3a7a1a1213cd0e40daf126ad8cc199909b8fe244afbfd49c1e2eae1fd193124",
    "test/terminal_goal": "d11800cff8ba4ec3128a524ebca85ee0d3a93254688a78e6b2e0e15a71d22fe7",
    "test/token_none_distinct": "e17463ae8d4d4e97995c615a43a75c98746dbe880197db631b1c0e8024bf7cc8",
    "test/token_set_smoke": "953562cc52f959e1469b18373270e6843502d05f62d31644ced26d699872d748",
    "test/token_sums_only": "be9c0199399c17154655f0c9b65e68bf6c15e993db2f99e5d943d43d917a7f15",
    "test/token_transfer_a": "e956df763ad5496c3086989a31c53e059cd9c15fc30190041c468beafa4f68e0",
    "test/token_transfer_b": "8b5b48fc6e74a7ac7b50baa4c1efacbb86e824dcf234f36e4f304cadeee21756",
    "test/token_transfer_c": "ad54ed8d2714e61a56e82024a552a97b825b3aa0101b050aee96e5e8c01fb8c9",
    "test/trait_roles_a": "0ff67206530ae83d57e33c78f3a5aaa39b8e00d2e27613945c058fa214198bf9",
    "test/trait_roles_b": "ea033683f9a7a49c651f8f07209d8138364c9e8d7f571f84b3e5ad6b041e91a6",
    "test/two_rooms": "b5042b7a5a0ee03b3fe40d3d22e92f170b68593efd6bd49bc55429e8a07c5efa",
    "test/two_zones": "82aab92151a5c030487eea819f44efbff767483a0e522e42b7e36b641add7fcb",
    "test/vfs_bar_access": "18ee4200fc51ea172ccb8d4899d55576a081732743517d75b3e724be82511290",
    "test/vfs_dependency_chain": "da0a328d7b7ff91d93fb29c9f82894bae07358471656718531efa4a18eaeb2e2",
    "trial002_money_log_gdp": "4a9ad56d6a55604bf72c799c9667db7bf212cfc8abffe2ddb0275cca048d9371",
    "trial_k_cold": "58c3afdfff8ec031df503ca309af90d84bdc2793956b17ccf2a567ab1e0d6936",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "d62fbf81bca89e3a4664ad7b695f98eb6d40c0a702ad12823fdbd7583f431266",
    "actions_hash": "ddd7a627afe04ed4d1efaada5f7359bb5047ce4a179058aa4fe27285ee4b1727",
    "affordances_hash": "901d9b0210163f717111bcead73729383596b4981a37e2023533b8078f2afb64",
    "arena_hash": "55a3ed6519a58a4023a219524097880695aacbce1463ddeacb8f92530690ae80",
    "brain_hash": "7c25583642dd3769f462f30f57b65b7a6f952979c61c615ec0ad3dd26f3b0178",
    "candidate_hash": "6ffca2211de3655615089a1d96bcbae16e4c6d3db5ffdba3104de6675aa6123d",
    "compiled_schema_version": "7d5977044637f737ddfa39812aaf57a24cdbb85a5a1d27bf706e414c25f1a522",
    "drive_hash": "2b0b39206269aced25b55e0a8bf146af64a1f0ffd94da9656cce4016e38efbf2",
    "effects_hash": "7b9da43ca57e50c7a7028717b0e6efb4e12518abf7904f34657647113ae191ba",
    "encoding_version": "89fb0566836fc0c4d46c421dd49b47a6d5cad8a9a8d799c4274b476fe6a9c950",
    "evaluation_hash": "2588d01fc2da4f459612043216c4f564fd5307293e5c83445578532589a1a85a",
    "evaluation_worlds_hash": "2bdff8808174b55972afd94f4079b3d575d2ac7d0ebcd21df79d1f289fa9544d",
    "experiment_hash": "2a14fdbde453b9a2d6e189c9fac61e9c3dc94ebddc505bc335be8249163f670f",
    "groups_hash": "b4d44cc067dfd6cba6b682d1cf4f37eda542402f47e45e2d0f50823b8baa0434",
    "items_appearance_hash": "d29371935f0a2d6f989e26456480a306b73f8ba908f9b1a1cb3203a8b7425c71",
    "items_hash": "89555af87265f165eb8857bed0e7dc3ab0b3c3d915a9f830bf61b038a390f993",
    "layout_hash": "a2cded4bd031a7a19d91d58d44ba2c51197c01b7df2cf53deeb976317e18fd83",
    "learner_hash": "8492464ae7dcf1ff98e3f15faf987b346c9b7297c1430ccb04b1aa6fc54b0edf",
    "level_hash": "36b45944bd6f11c04a930d99bb067b62758f41a205670334ffacc62334f3f2c3",
    "measures_hash": "94507320f0ac5d98c4be8e92ccbb380c4310a9b86119ad718c42748b29be0d30",
    "movement_hash": "7213c9e619960611503775f40627330aa5915ded98fc9023b8bc4a513f818ad5",
    "observation_schema_hash": "6aba34014933fa9f8751f88878f84c78d1fc191edf523537d9c4a05bd420b372",
    "pack_brain_hash": "d73644f29a4ba829386cc83f96edd92d65754bf0f4da71a03ba70429e8118302",
    "practice_hash": "b2a04a540f55903a4a08da49798b37dad9ed267ae6fb3fa12a0a4589b1383785",
    "resume_gate_hash": "3d46e61b129d167f5d9426dcfb44217d9143b1b6fb49357abd2c539b51eb9555",
    "rules_hash": "e625b631268facb2d74438855f0abfe47ea05ebe855290587e490e900ee4faff",
    "run_hash": "708c483ebb9ddf6671dae092c6caf86fd2109654a8ddf9dd1c690a0174abb439",
    "stratum_hash": "fb53daf28402cb0df54a1689e73c5f5a56d444e8da7e9a323c934df772d9a00a",
    "terminals_hash": "d89ebad8b6b85155985551aba6d15a643f93c386fa8bc7870e46bbf43fe563c2",
    "token_type_schema_hash": "168f4f11dfd8f8d4281d8b05ec2e3e9261a732518da775aeb889dca47ec21a46",
    "total_dims": "f03237320d3331059260b9a6b2c5a5b38e9103bd2012f2f37c8e8a8b15aa9c96",
    "transition_graph_hash": "8624f2b8cd18c6c0d80118e9c7a30ef58674c29c8a357f7f4732f1973fb90012",
    "transport_version": "08669b9958814cd198a135e5c8c6c22f36ce8469f2d0ebb4763dd3d5c1bc7920",
    "variable_schema_hash": "b8c1d6e4ad6097bdc31889de2cb8a0b17491921f5d185c285288e030ffef8bb4",
    "variables_hash": "947a738db9e4f50e40bd72df21fae705bee4163e6977d8ea48ebb75e05ca54fd",
    "vfs_hash": "354f575bb64e665a00e77c6df3eeb9a50cf5a8d57fc8a82d20e8d786c199f8d3",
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
        "declaration_schema": "9.0.0",
        "compiled_schema": "1.106",
        "checkpoint_format": 42,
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
