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

On top of that, a ``q`` head with no hidden layers declares no ``activation``, ``dropout`` or
``layer_norm``, which no layer used. ``brain_hash``, ``pack_brain_hash`` and ``resume_gate_hash``
move in the 41 packs with such a head. The other 18 packs keep every stamp. The token, layout and
learner hashes stay everywhere.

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
    "aspatial_test": "bea9ef2fedde30bca4cf24a34b94e11484a86d72c5192f11254f93a6a6cfce83",
    "default_curriculum": "c78f8c8ad7d3aa2b5e87146919670507ff6b4506ac2979a19f373e4ae1d9c0ee",
    "reference/dispatch_a": "f0bdc54d37c70c41af66e543cb8e7c13a34430e9affaf93ab8c34667dd995795",
    "reference/dispatch_b": "80aab94b782fa0fe4ba500529271abc3f6501142141ca869cbd822d30280c5a8",
    "reference/lunchbox": "ae3f67e2f15b6aaad96e9f57c082ec649d6964b138428875a82af9dd007eb36f",
    "reference/model_pack": "3c5d2302a4f2bb5e4c670a2083e99c5dd37c3e125b0925f83b94ffe4c35e3d74",
    "reference/orbital_foundry": "058354089d59cc3b33477fd230d877d1777c1bcf14a202ca7a2f003501522ae7",
    "reference/workshop": "cbaaf7b350f977db7bf0f2b2cb835ae6f326cdf550cac1f294fb2da3f4c72ccd",
    "reference/zyjkl": "5b62abe6f7087eaf525f0aa5e627c60061f420ca1cec5507631a3e043c0ef20e",
    "simple": "8d339e0e4de623b1c5ab0de6cd6a1ab1c27400837792cc83821de00be8ad7707",
    "static_epistemic_access": "005b1e65fb09df050f3a88d78c99d1007471e2ba09ff085a6fa6d3f9da804877",
    "test/action_masking": "9f21b95ba84364529b638582370092b0a950f09c6278de27cc7e8e9e9552553e",
    "test/action_space/aspatial": "bea9ef2fedde30bca4cf24a34b94e11484a86d72c5192f11254f93a6a6cfce83",
    "test/action_space/continuous1d": "745bcaf303e712c1c1e5fc860d7ab21d0559b13ac45fc49b4b006cf5dc41c54c",
    "test/action_space/grid2d": "6a195824b712d08be01800f15715bf863deaf63943d065cce8c333caa94f9ce2",
    "test/affordance_yield": "f2adf69206d587a2566a746cf9547e8fac160faefca7a5db38bed9291f3071f5",
    "test/brain_variants/dueling": "0d58ebc06c8820df80cb926fd0390471996b398c4fe09d17c6bbbec12d0de732",
    "test/brain_variants/feedforward": "4de1706016d38ebee94e85b1beeaf5c4dff6ffd8bd980d0996cc0e8d7c343aaa",
    "test/brain_variants/recurrent": "258f04506bd89c5a8a3aac38661f534b9eb8b7a9eda7812bb261834226dd3fb6",
    "test/brain_variants/token_set": "74d811f6b201000e6980fc2185fcad0c07ca4964adbcda2250d004445eca74ad",
    "test/check_wait": "1d9ca328ace9de60a33e4420b11198f45a5a9f7914512a5a1cd752ed17a8a00a",
    "test/drive_recipes": "f9cb68a089c7ee7e514f886e68c147a3661e1e3091aafed8705abb716e3e2d3c",
    "test/drive_vfs_variable": "6b8aef005b36b04f693c73d089aadec9630268e2d903f78d386e7fc803605f76",
    "test/effect_twins": "ead534518077bb0d1c01622c529a0d2069e157be81e40e751054cebbf2feb057",
    "test/effects_smoke": "77f5be7c10648048867859b9e9cb3940635b0caf0d961c8e09c0a9c330f1773f",
    "test/episode_lanes": "49434e382b6016c0012c6e471addb73052d4f18a0d7d3df22a22a8f80dfc0225",
    "test/gridnd_4d_pack": "eeb9546ee02f060392dd3abf34baad44ca82ddc1383c85e81eddfe5872c65a61",
    "test/item_profile_rows": "3a84c70d5221394b39266c47d44e2e50cacf76729ef3512eb7e7fe2a4a440e04",
    "test/items_smoke": "fcbbdc199a71cf50c36e539c54687d7f83f24a0114b074f312b01aae4136d1e1",
    "test/legality_trade": "7c2a62d4f2003f3cc9834d18eb152e02e2e5d7e0b26a927e170e4a38da24ab93",
    "test/meters_fixtures/colocated_gate": "3055820bcbd13f2b8c34d91cd835d16737f848f230f725f590932b65e913bbb7",
    "test/meters_fixtures/hours_exposed": "ba9f9b8608e17f919df2b0fc20471190c70dbc0e9b62f7a775638f47f5b9135a",
    "test/meters_fixtures/interact_cost_when": "cfe5dad90f15641fa356ca1cdc16d404acd869382998e7fd8ef90c8fa719b991",
    "test/meters_fixtures/lethal_tie": "170c244f1641c63fc4454a43727684267711ca970f4d5b6b590680c593099162",
    "test/meters_fixtures/modulated_multitick": "3720fbd23157a928f55e47341ac22bea77771a531eb4e1a4410866dd7f77b69d",
    "test/meters_fixtures/wrapping_hours": "36246b0b86e454e4b352e0361114d15bb696219f22fc4a8e7c8249d259777bbc",
    "test/model_config": "6de51a00d394a7fe13fc8d87edd46bc4141958e00bab87fb134621df9652d71e",
    "test/model_config_12meter": "59a662b48f391973dd47cc271d28190b18f7c7e3a9f8b05b7b3bf8baeec66f9f",
    "test/model_config_4meter": "c62d15e2caaa0b755fbdb582f0cd14e711f6bf71b6d8fe335f4c732e77529586",
    "test/practice_counters": "b879056e454db66f75282a2927597e211dc3c74d3e36f2814e94250a5d945bc4",
    "test/substrate_variants/boundary_wrap": "55d5d6e10f462b105c56f362eadc985b09e2acd845dd20648ffe92a89f4c3339",
    "test/substrate_variants/cubic_partial": "bfe73c9c0b30bac149a661ae7dc1d243021995678c02ba64f78c5662f75c42cb",
    "test/substrate_variants/rect": "b40d908770c1d2cc91f990e72dabc5e9d87a4a1f1246e3ed2b920284ae105ca0",
    "test/terminal_goal": "24fc874d2892df6b19a9a2f961aec1381e5c91a9f1996484fd92c1c6a5518f15",
    "test/token_none_distinct": "e17463ae8d4d4e97995c615a43a75c98746dbe880197db631b1c0e8024bf7cc8",
    "test/token_set_smoke": "953562cc52f959e1469b18373270e6843502d05f62d31644ced26d699872d748",
    "test/token_sums_only": "be9c0199399c17154655f0c9b65e68bf6c15e993db2f99e5d943d43d917a7f15",
    "test/token_transfer_a": "e956df763ad5496c3086989a31c53e059cd9c15fc30190041c468beafa4f68e0",
    "test/token_transfer_b": "8b5b48fc6e74a7ac7b50baa4c1efacbb86e824dcf234f36e4f304cadeee21756",
    "test/token_transfer_c": "ad54ed8d2714e61a56e82024a552a97b825b3aa0101b050aee96e5e8c01fb8c9",
    "test/trait_roles_a": "0ff67206530ae83d57e33c78f3a5aaa39b8e00d2e27613945c058fa214198bf9",
    "test/trait_roles_b": "ea033683f9a7a49c651f8f07209d8138364c9e8d7f571f84b3e5ad6b041e91a6",
    "test/two_rooms": "b1c16ba6a12993038b22a4e3dd75732f6f5d8f3953b40922b86b7376ccc96bd9",
    "test/two_zones": "f3f545d80f94dad689597cc188f3b219f90b69fb717982fb0b56a3f3f47c2e84",
    "test/vfs_bar_access": "9fb38633d6926807c64c8b8f881960fea0ae8c0b6e14dc3b6bbb1c2845fac04a",
    "test/vfs_dependency_chain": "77cd89f0c3b70e2ece9089360e36cba664543c3f2349d33e2ff751bc05c2db21",
    "trial002_money_log_gdp": "4a9ad56d6a55604bf72c799c9667db7bf212cfc8abffe2ddb0275cca048d9371",
    "trial_k_cold": "ec4f66db6efd07751007820458ac490b4e1547cde92d9d52d72957386f6f5338",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "d62fbf81bca89e3a4664ad7b695f98eb6d40c0a702ad12823fdbd7583f431266",
    "actions_hash": "ddd7a627afe04ed4d1efaada5f7359bb5047ce4a179058aa4fe27285ee4b1727",
    "affordances_hash": "901d9b0210163f717111bcead73729383596b4981a37e2023533b8078f2afb64",
    "arena_hash": "55a3ed6519a58a4023a219524097880695aacbce1463ddeacb8f92530690ae80",
    "brain_hash": "bc17213c7884e50e5b7ac83db97a408400097baa20b62e03f110869d69b5d211",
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
    "pack_brain_hash": "bfcfa2d5ec1eebf992a3a4ffcc668a9196f1a3c58dfbcd3e4f229925385a54cb",
    "practice_hash": "b2a04a540f55903a4a08da49798b37dad9ed267ae6fb3fa12a0a4589b1383785",
    "resume_gate_hash": "28a64e1ab938b9c4a4e656a225d26085e6c9596d218330c53ea6203b3bba6bfb",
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
        "checkpoint_format": 43,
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
