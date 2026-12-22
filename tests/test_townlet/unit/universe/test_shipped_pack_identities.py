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

Against 027b471b57b, artifact 1.99 and expression semantics ``consumer-snapshot-v2``
move ``compiled_schema_version``, ``vfs_hash`` and ``resume_gate_hash`` in all 58
packs. No shipped pack declares a parallel group, an occupancy claim or a source
affordance, so every action, transition, declaration, token and layout hash stays.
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
    "L5_multi_agent": "9a7530a1ded9ce6e8bef3e74fb77e00a35599498374d01c96603accc7b33f127",
    "aspatial_test": "1bb83ac47ea8c04baef5756f7fa83ea4979b241ce311fd11a8f98b21253afb8c",
    "default_curriculum": "b836dda1ea4a1d4863b6c8642e9037cc55e6f72085ab29342a8344815c4e95de",
    "reference/dispatch_a": "922f4fef1bafc3390c49761b977ac9abf6bca1f83384ebf3a50304552db6421a",
    "reference/dispatch_b": "bbb87dbc6a86868d1f2e8160b0d4deb7e528159010672ea6238312af6bd7ef50",
    "reference/lunchbox": "530d1df81e8221558d054fb0dd132ee51a66ba09eb011402e5bdb901b54a1ac9",
    "reference/model_pack": "888de4be1f34bbcd1f9d49b912182a3b7c0c8f4db5beeb21291ab71b090e103b",
    "reference/orbital_foundry": "1ed3ace6f1a3e5b6ce13b2e44fb830c9b22ba22aac162c1862c6952b36ed8cc7",
    "reference/workshop": "799445196a270a3d5ec7f4fbcad7a118f07d54394ae39b137f26179296fa8bc2",
    "reference/zyjkl": "ee4d0359d238db5bed52c30f4409d1b16e72acc897f6171d4e91d6119b0606be",
    "simple": "df8f0c635c33a607a34536b9d114cb1e6015510b441586c6ed2f18cfa7e9cbfd",
    "static_epistemic_access": "36a4adeb3c660b2df82a1054a7e790151f6dcd5aaf59c7ebf305c4fb7c6ea4f3",
    "test/action_masking": "a961490cf079ece6dfc5de4b065c34a88687649aea665d6c47aea69c9387b390",
    "test/action_space/aspatial": "1bb83ac47ea8c04baef5756f7fa83ea4979b241ce311fd11a8f98b21253afb8c",
    "test/action_space/continuous1d": "647d190bb23f001c438522d5fdef28daceff7faee5185943e498e4185e397ea7",
    "test/action_space/grid2d": "1627f487fc23791ccb892ba6baf0a193f0440a8099c1c43d76621c3e0dfe06c2",
    "test/affordance_yield": "e372a1711f79e27bfb87d0f2ffc362a14a3d4d2fbf61cb1e1d02bd029461e860",
    "test/bac_remediation/dueling": "8fef64020a8a86bb50803a25b35c7e7b5cb7d56fe16efa471d7880ef545575f3",
    "test/bac_remediation/feedforward": "faa3a6c8b47647df9b577536fd9560b491f09268f664baa6c0b315939e64d394",
    "test/bac_remediation/recurrent": "a7d828f909de32060b0c286a03819b9bafa48137953d7f18174f9e0488bdc7eb",
    "test/bac_remediation/token_set": "71c8536388324d7111df5da19d56c51ab251e1e5c839206f79986792f449d1ab",
    "test/check_wait": "1b596d8f24cdef180230071797d2b28d1decb63ba665c174e27ff8241a6887db",
    "test/drive_recipes": "8e41f576bf3ecbb759b4b5023034aca153bb129c2fc44e0c9915865620d19ce7",
    "test/drive_vfs_variable": "d7e290bbd4d89e66319edd8053f44de3ce0b635fd3e780ab993d3c4349189a35",
    "test/effect_twins": "0b6699b21500ed1bec7c790db8397327e0f30cfe290bd1dc14362612f4a3e1e1",
    "test/effects_smoke": "a48707beb3f4fe4b72357d7da509492cc94c4776ba8ecc90fd8aeef9bedeb4eb",
    "test/episode_lanes": "e4329904f727b97b0b0e1ea1b5741ddf44494afb7925e45814e9984204100d18",
    "test/gridnd_4d_pack": "d333e1655e947a848be119de55a67d7f37d3c86f64473d9cb972b6fa39a27178",
    "test/item_profile_rows": "1796d6f3c3859e4a5b9d683124257cc117b273a296648381b952abda236c5c0d",
    "test/items_smoke": "23c72ea758104ae93b053656d0af257f144073f3b728c23dd413291d0c583c9b",
    "test/legality_trade": "86c358fbf0c14c5a8daec84fdd4371788c1fb2a1fe2933e60dd96e3c1644d22e",
    "test/meters_fixtures/colocated_gate": "b730e3e35a459e585e7a47f2ab1a03d306237805089bded33c5ec0f79339ba4e",
    "test/meters_fixtures/hours_exposed": "b1d29f1ff05630bac83f51bc63a6016221480f96f5acf9057704eaa4cdf9afc8",
    "test/meters_fixtures/interact_cost_when": "24da8ebd5fb2eb3342212bfa9b5768777afd1347b51c267b6eb5468cca8b1073",
    "test/meters_fixtures/lethal_tie": "b4566ccd4a3791f655dec283610a5ef606de154197443b32cee352b6318a7a36",
    "test/meters_fixtures/modulated_multitick": "df87e26f87627595ea806a93c6e61f4f041887ee95ee7e6a0114946d42497f9b",
    "test/meters_fixtures/wrapping_hours": "a53854ecbc33bf114c3f141f6c166d3c8009dce94aefea4a5e0b49651527f3d5",
    "test/model_config": "f1d0e2bb684d958e8a9eb8a93c2802e87c07244abdeaafea2052ecaff5c0787a",
    "test/model_config_12meter": "01e72d6e45285646ae7589a936913366de982f9bea7903b5396e7afab4de77f9",
    "test/model_config_4meter": "7430944c24f599e674ea6ab3595814f863c08762c5ce2760c7dcbc0fb3d5fc65",
    "test/substrate_variants/boundary_wrap": "9db6af9a0ba53617fea6fa2268ce3e7a541cc52f1cb2478c80152bdbe79b7936",
    "test/substrate_variants/cubic_partial": "adc31bdd72046b5ecafb0a465d3db65958151f7599ed6390f8f1eeceda7e553f",
    "test/substrate_variants/rect": "e64f615246ff58af25920b1405e4008fa6546154dec8dac02751c6e5fdc26fec",
    "test/terminal_goal": "feee636053fe41e8282e0f795be3778d62d0c0fb9e34dc8bfddc68448ed8a68c",
    "test/token_none_distinct": "7ef25e78715c41c1997055197937d44fb4ee5e4e5aa4f438c5c4cdb45549f70e",
    "test/token_set_smoke": "d7ca38ca7f009c3fb6222e68d624c3ea3bdc6f449f5ec61120aa6a58fbd4e3f7",
    "test/token_sums_only": "9ef7c717c289dfef30f2860243112c2db33cfd9a198e50b85aae09843ea7329b",
    "test/token_transfer_a": "f71d8be1d65e0bf981a4406379d490fd08726ba0a734a46170099c0edd9b83aa",
    "test/token_transfer_b": "e26d1498215a67cda741ce0742b2ef97fcf4291c95a67366f1bb309c012a9b57",
    "test/token_transfer_c": "8d75c9e9b5d57bc827b13adea3863759c164b2fbcc4a0575aa6d28549a22b562",
    "test/trait_roles_a": "4f77e8ec0f525f211a0f44ecc1cc6ab417a092e6c60ce9802a62d39a8c23083b",
    "test/trait_roles_b": "107a072010459181ec8d511ea536a9404f149c4a30d86279380bdbb5af78d99d",
    "test/two_rooms": "588d7d61b42be8a003dafbc084ba09674651d52dd7aef6a7c3c3a1265aa272be",
    "test/two_zones": "4955fae8490c38a76d0714ad363e1a52a1fd632f35cc71b37865d031e35b1ba5",
    "test/vfs_bar_access": "b4ef8b93f440aec713616df35aff17efe56def18aef1d3cd564331999367aacb",
    "test/vfs_dependency_chain": "63338df770eec88c53f397d75c68ee578d1dfdae9d6c6e7d41630c4cc02b528b",
    "trial002_money_log_gdp": "71daf1a4a688ff46bd9bb66365d3f9245c79357fc9caef54b51603986f8b8941",
    "trial_k_cold": "dba75d909bad7f70a15664381267cae529ec2fe63b00d71b7d87ae7dfbb381b2",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "a15fc2beb81e0fcfa3c0150bca3010f395cdf8717a4272ceded6419bcc552f6d",
    "actions_hash": "bdff5ad9005ae26e372c57b692e3d350f0f1dc458ab656f62b4c6dae72665738",
    "affordances_hash": "66f48215e4c080f4094673cce5ff1c99a676b64c8802e54f3c8813cc78380856",
    "arena_hash": "ff6026f13552406e1abecc913be6768b659b3caf3b13c6cbd1ce7cd1ddb16c8b",
    "brain_hash": "7c24cf40d46cc90625c7a2909036050e426ee69787b4f0f1632ab77a841c9f91",
    "compiled_schema_version": "746808ba242fe6bc7c4583652a58544bc18eb55ce02952a14cb62b46b5a75074",
    "drive_hash": "c2c9e0621db6a9cd9ed531d6679da1fc22a198a4f3464acb66142f6b95c84577",
    "effects_hash": "12f3ad518f071c8d378c5d61851c14ae64824ffb66fd914a6e89b3fe4c2f049a",
    "encoding_version": "5219a2ecf3584e4e3cb26324469bd6eb1c933e4c840f63956b196565db4783f2",
    "evaluation_hash": "74cdd833d583143054f43603ccbdd70f948d1acaab64f62ffa5ce7cec08a71a0",
    "evaluation_worlds_hash": "163ee9b07bdda3762c0c52d9cd3fa167659f962366ceb80a31860706695192c0",
    "experiment_hash": "a286aa515555460cc292555e97dd5376b6be094ac63c03018876ed256c874895",
    "groups_hash": "b262ec04c933a784612b58cfe602b6f212d4efb0e1de0d32b18b9fea234aa5b3",
    "items_appearance_hash": "ef366c1bb85d75656cbc2f4ea1cf6846a01b7160a41508908145d6d91377925b",
    "items_hash": "1efdc6a576ae395791ce581806a9cf1baabf13f47f08478ffbe32e3db6f340a3",
    "layout_hash": "7576cfb3e72cd944ed253e1a3c114f93c3f85b714e48a613759ca26d99fff92e",
    "learner_hash": "2b9dda722c1aea88e4ad193d0602362686bc78808ef05242534f4a2ff59a8155",
    "level_hash": "91be8993cca2980761ee4ebee40d62ed60fc312ff98861f0acd55fceb87f899a",
    "measures_hash": "d4ddf7f40af5816dafc3f82d873d037da6c3884222abe99c0a7388880fd31f73",
    "observation_schema_hash": "8206579560e40b77331afbb8757bc3bde75d1b25c552495323db03e784448b57",
    "pack_brain_hash": "6838fcbe16780d46abe5da69e3b1f791f6a8c826cbf0e098c3a1d73d36cd785c",
    "resume_gate_hash": "68c8e22d44e7ae5da51d6a63d409d090d9818d82123c16d4b7eaabea7e484db8",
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
    "vfs_hash": "06ff00b188afa7ad96acefa34efa448e144c39e83e8bf1251ead08f7df5ebc1d",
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
        "declaration_schema": "6.0.0",
        "compiled_schema": "1.99",
        "checkpoint_format": 39,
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
