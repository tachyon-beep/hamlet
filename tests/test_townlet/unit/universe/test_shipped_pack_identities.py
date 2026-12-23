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
    "L5_multi_agent": "824abe9f6c63d7bdf543daddd96e6a9452ea5e5044be3df592f9f02bffbf6b97",
    "aspatial_test": "49da6317f817c787b45bbd7a5d993c140d205bc4d6a2cceff967cf443d403369",
    "default_curriculum": "d7f1bb70791d95478ec67b94175fe6be257554d53c480c88a4cfff7b918bf6f2",
    "reference/dispatch_a": "91e5280bd64024f99e8036ee4c0981d3b63905d4d1f9657d39cba5332fa6cb0a",
    "reference/dispatch_b": "b5348bcc7845ddf80af04376a79e4ff0f7b27389395f26c585d21a32be10cc1a",
    "reference/lunchbox": "bc71bda1d39e4c85a4f8e42bd4c2407b48954883bda8b5405718e659f483bab7",
    "reference/model_pack": "d0f8e120316f198a5c2afe0fc210eabf9fefd6c4734822eef479a029687957ee",
    "reference/orbital_foundry": "635c1d72c1069f6e1e1086d387100d35ec7b38a845247e037a00addb906d08a2",
    "reference/workshop": "86346d8a3835938d3814e2307074e93bfc56e80cde6c37cae18f796bf0efc769",
    "reference/zyjkl": "0a2b053f285982359e18516a4195d903b7064ca222f8ce5accc86876cb2780db",
    "simple": "14923c44f843cbe97299a330d7326f0753f78f78301383f51a0e4ac2c156a90b",
    "static_epistemic_access": "c0a47017b1396737d5789262f86ffa0e0a338bac39b7c288bd4fa34bcd14ff9d",
    "test/action_masking": "27b61902094b86f9f60dc1fe8762d43b7273404d05d4fc38e1fbddcdb503b7e5",
    "test/action_space/aspatial": "49da6317f817c787b45bbd7a5d993c140d205bc4d6a2cceff967cf443d403369",
    "test/action_space/continuous1d": "87cd885c9e1169048ac0dbfeeec13e9e093b4591b9b33e4a8e62ba895a161ccc",
    "test/action_space/grid2d": "d2997b4220af619ba5b3bfb1261b3cafb110e8a801c7ad119d7e9639a51b681f",
    "test/affordance_yield": "bcec8a7905266ca7c919bfb5fbdeb3662b54b164635def02ca47bb42d584c2c0",
    "test/brain_variants/dueling": "3ca5ca3815336fc548fc8520f8a12d2938e374c15d9fe757945b9ba8d6a55f0d",
    "test/brain_variants/feedforward": "0d20516ffcbea31f7a0b238f42ac49005da47fd3510f17f05a5e489a77a692c1",
    "test/brain_variants/recurrent": "e78a5c476efbb520530f0381714cbf4812b8c55a2e2fd595d2f44438b3d4f42a",
    "test/brain_variants/token_set": "fbccb3378ea21cd4ba14322fa80c5719ce636d369d93e57f301dc669a79d74f4",
    "test/check_wait": "69437c8814d903a75d11c8d6597ff6ff75e1688c4284a0c54d44ce8fbd26586c",
    "test/drive_recipes": "f4a6e1540d48ecbc35ba16fdbf77dfa7ad6a975e2fd3fafcb54a8c758eb5c5f9",
    "test/drive_vfs_variable": "4af8bf6c916700986ac8b01dad616a8bb12773381609f58e45b1d60356b4dba0",
    "test/effect_twins": "05e6e1a013bf9cec580957070f67a3eb8c06b8390b4db0f3d7c189a01f47926f",
    "test/effects_smoke": "a5a215a5b0221f837dc02a081ec17a5fcff25faf4ff6dcea197c17354510e16c",
    "test/episode_lanes": "80b03c5ce75269ed6a97da784fef612c686e3c8b64a7af9dcd3749fab25eade1",
    "test/gridnd_4d_pack": "714ee236e3c6596a0ffc7d418e194e74d044a88a82fd54af0cd56ba72f784c2c",
    "test/item_profile_rows": "2ecc6c7da3036af2bcf61e57133c4d03b0c258ff0373db366187570e1017471f",
    "test/items_smoke": "365cbe960106429e63e5724291313275a7afbd6bd773afc831634b95b09c213e",
    "test/legality_trade": "f97779750a3783ab0f37b62eaa01694f32f11bf4d4234916287e81d08a3d3e42",
    "test/meters_fixtures/colocated_gate": "4f7172e8c8b2fc31b652bdc29e702e281742f6b2653ce6355974578fb33fb14a",
    "test/meters_fixtures/hours_exposed": "081160103094c3358471fa35955bf090aef8fdc6e05183edf2dfb3502ae30d72",
    "test/meters_fixtures/interact_cost_when": "9552115d7422ccc76703391691c4679baacc03453408a9635268f1bfa57bb43e",
    "test/meters_fixtures/lethal_tie": "083b3e5dc61c289ac909aa8691810aece0eeadc402f93a3b8e385bf45d868da6",
    "test/meters_fixtures/modulated_multitick": "740aaf5fbbe39c322e48e34e822f56c0483b65322db61fc5c66c0d078be2d8fd",
    "test/meters_fixtures/wrapping_hours": "68e4189fc14c0708f994da5a97fc2adaf4ac05d42e95f9f78d77696476412c49",
    "test/model_config": "7056ca566d77529e3fac2270e92cc7e9a8f81cfce74a4b67cb023d880540f4f1",
    "test/model_config_12meter": "4939998f06077ce31997c7e88b612bcdfa5b3a809b4d4b34705381ed30b415ab",
    "test/model_config_4meter": "51afb6aa9865dde415a17f7aa4c637e633a05f01f5f2b0e9b3625fa45a47f899",
    "test/practice_counters": "f11770c2e40c2f2f84367bd8a1a7b25870eb00e2937f528751b60fc50a66ce1d",
    "test/substrate_variants/boundary_wrap": "0e3c84330165c05e8ebad50e096f9aa8971cf4bdfbda6ecff77845bae4b81e32",
    "test/substrate_variants/cubic_partial": "3f3f12f3b8c527660a2d77f9417d0aab0d950dfd8549392143f16e482c34b9ff",
    "test/substrate_variants/rect": "6d2e813620b939f44af13c9194ca134d75b387410ead9168204b0457b8f9a382",
    "test/terminal_goal": "1234fd64ead20b7af26dc95c154b460d803a061da0022cb67ba02cbacf145b98",
    "test/token_none_distinct": "aa37302cdfd15e498e7d2e40e523e731fd23cd3432ab2abce151e79554f79941",
    "test/token_set_smoke": "284601ebd2ffe3294773af354fdc29086a5b80ff98d1cd7e4099f60a49d6a335",
    "test/token_sums_only": "6caced6b013bcde4d592cc30f805bd9a0c96243a7eb0b207c5a66c40cce33776",
    "test/token_transfer_a": "ebeee0c30700efaf9b05fcdd4158c08a0a5cb1b9730b8e623ef11eb644a5d12e",
    "test/token_transfer_b": "c1a0c335902c525c94ce56eff191c6795a2ce365f814429604b6f9d9d906329b",
    "test/token_transfer_c": "1121c925ea1f206654c0ad746069c2748d24f3f9685883bc4cd5504f09ce865b",
    "test/trait_roles_a": "e73b9296eeb16199d0e597fabd5ec66d7e9f322518e55a82561c36b167bc667b",
    "test/trait_roles_b": "f1cf3784af8b37faa9ac9fb6a6bbe12ec2681778ec0edf3b9c108084ce3034b0",
    "test/two_rooms": "5515e568a86498807d07e411717cf75ffcadba7c822a76e573b9a134102f2096",
    "test/two_zones": "df90bba08fa808a5241efb613f6dbcccc472c898addc5c7097679d84fdb0670e",
    "test/vfs_bar_access": "96ca02d68e9e44b09cd67e0b7dd4f16d115c3f4c99c2c15725f868882908a360",
    "test/vfs_dependency_chain": "0a0e6dad2b80fe857913f58b764a382ae09b86d804c432da0681e1f0c0c654d1",
    "trial002_money_log_gdp": "cb7230d36f6ae4d57bbd249fa7c694282422bd9125042eef3522106744566f57",
    "trial_k_cold": "497b18edae766f9a5cab3f02907b1ce9a337738c5fe61400d030a40348007315",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "d62fbf81bca89e3a4664ad7b695f98eb6d40c0a702ad12823fdbd7583f431266",
    "actions_hash": "ddd7a627afe04ed4d1efaada5f7359bb5047ce4a179058aa4fe27285ee4b1727",
    "affordances_hash": "901d9b0210163f717111bcead73729383596b4981a37e2023533b8078f2afb64",
    "arena_hash": "55a3ed6519a58a4023a219524097880695aacbce1463ddeacb8f92530690ae80",
    "brain_hash": "7c25583642dd3769f462f30f57b65b7a6f952979c61c615ec0ad3dd26f3b0178",
    "candidate_hash": "6ffca2211de3655615089a1d96bcbae16e4c6d3db5ffdba3104de6675aa6123d",
    "compiled_schema_version": "e2fb523784843d663aa64eaf01c1c4fb358f6aeab47156da112c59dee6ee5f43",
    "drive_hash": "2b0b39206269aced25b55e0a8bf146af64a1f0ffd94da9656cce4016e38efbf2",
    "effects_hash": "2f6542aec3d55f89f93c884900ea54384f616c7f4c1bae9954c5b365c67747fb",
    "encoding_version": "89fb0566836fc0c4d46c421dd49b47a6d5cad8a9a8d799c4274b476fe6a9c950",
    "evaluation_hash": "2588d01fc2da4f459612043216c4f564fd5307293e5c83445578532589a1a85a",
    "evaluation_worlds_hash": "2bdff8808174b55972afd94f4079b3d575d2ac7d0ebcd21df79d1f289fa9544d",
    "experiment_hash": "80cfff715bd3be541077f922210dcbde99086372f7bc3fcc49c91056cfec69fc",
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
    "resume_gate_hash": "4bdc4f435f569f64bc943de4a1d8ed51425f0fe36e9d8cdf0fcc4ed24e6b1459",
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
        "declaration_schema": "8.0.0",
        "compiled_schema": "1.105",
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
