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
    "L5_multi_agent": "03bbcc90fff159fed7b6469890dcc275c805062ebd3a5a95e7c200bea6aafdf5",
    "aspatial_test": "c44af778fd2f0b77943e72107b85a6ede99b77a50f610bd7565908f38130435f",
    "default_curriculum": "6ee632d375744f28085cace9a615ad40337665b170799b3068a47e38143d4165",
    "reference/dispatch_a": "4f41201c07d2954534d3c51bbf108a31f493622dd33a057e7184b5cf0d24d920",
    "reference/dispatch_b": "1bc1f90f283183617432accfc039563a5caef0b745226ce5f8521756641c451f",
    "reference/lunchbox": "35d1679bb6d4056fd1485376b3577fb34cfcc37086d3a230750385d7cd889fa0",
    "reference/model_pack": "f90f47ad3b527395666337926ec1b1983e216946c1c036202008f3e1b6713396",
    "reference/orbital_foundry": "658a84901f4bf830e7bb074ca1c8f6aff6c83b825051caa299dafb7980f0396c",
    "reference/workshop": "9bed1bc73030226f4491a44854560de348a0024c4a6b25216bd5316cb245fe91",
    "reference/zyjkl": "f2bda00a74a819eba84b8085f03f5cf325b2d9f2742dab5e41297624fa9aa1ec",
    "simple": "333a484812734b681efaedbe0ae5250880896d49429134f547b4f120d0f83860",
    "static_epistemic_access": "7301d4e601d739b0bc657c9c0c11284511364f854ae1745e9353d5d6a61ac1d1",
    "test/action_masking": "41bd2984c28d5e384fa986686f747cd4b3d31971b1de17cbd1e4d8ef3ddcb5fe",
    "test/action_space/aspatial": "c44af778fd2f0b77943e72107b85a6ede99b77a50f610bd7565908f38130435f",
    "test/action_space/continuous1d": "6ffef73ecab56e868544a1afc77085c6506ac5810501c6875eb064397feba0f1",
    "test/action_space/grid2d": "3f727c155f49ce30998c27594d5d982367f216f30048cf98635c02366922703a",
    "test/affordance_yield": "9b4af2ef4404492ad04c2fe7bc66d315178b0ab2d439b0a3babefc24fe547980",
    "test/bac_remediation/dueling": "7baf4bfc0823309dfe76c5b6daeb37ac5fc54480000624fa15e635e13454b53b",
    "test/bac_remediation/feedforward": "c72e69d8141928cfaf869c1ff013c23a65c0bca26ce928d211f56dd812b284f0",
    "test/bac_remediation/recurrent": "035c815c56ba01daa926757578b6de921acb1929c0b0fe16ed45b1b3c8bf9a8b",
    "test/bac_remediation/token_set": "de020ecca5acc96e8344930907bc84afbd36c42cbdeab60fec5a5998c0315463",
    "test/check_wait": "ee8ffdae56ddfa2943ebbc7d448fa3e3d06bd2a26288afc2dd958a9d80f49c28",
    "test/drive_recipes": "4c6b434a615e8fc3a0e3bc7bbefde98216cb68c16e6fe983e65ddc4e348a9b74",
    "test/drive_vfs_variable": "00e961dcdf911c6d2405c138bb3d8c81f7abad2e86ed2e47ed582e44f40206a4",
    "test/effect_twins": "de7ac53f69319af3dd2eb658e9ed0b397da3c435359d677e860e2d61b1b4f2ce",
    "test/effects_smoke": "17f3f40057994fd38038cdd157524f3b1a8ec95258d7810cbe8c77ec953cb481",
    "test/episode_lanes": "2caeb4d41c6fa32fb3091af177971e5b388cd266e2533956a90721ae78dc0da1",
    "test/gridnd_4d_pack": "060612af3ab5a7a91fac9f2b1bdaba1ee10643cff7b753850108d611bc7e0bcb",
    "test/item_profile_rows": "7b3367dc3f3bf26a367b2b4d5b4532c81d76c18b86d0d2374b3ad0bb1e9936c5",
    "test/items_smoke": "cf1fa05e7869287a4ad32484431631397f5093c5bac0ed7f5682237ed5bbc752",
    "test/legality_trade": "ccc4ca5ef79ee283a5c786c5da0cdbd7978ff57c2af6e8f1d23af4ce89a8c166",
    "test/meters_fixtures/colocated_gate": "62a9e225f491eed94d7cf3c8b1a4b708a441263725607a6de71aff5d8a97738f",
    "test/meters_fixtures/hours_exposed": "3a45cddd3088972b20d10d58877d71e11f2ab74b2d7b4d0f148d3638abe244cd",
    "test/meters_fixtures/interact_cost_when": "267d02d8369ee69fd63c561ec0779a49e17a254d379d0c61f86b5b12ec248c86",
    "test/meters_fixtures/lethal_tie": "a1bf49a152d3768f9be42fa5878dc57f03e33d6d35faca9cdeadbb9a53766fd7",
    "test/meters_fixtures/modulated_multitick": "4e8a9e1e9e9404086bf53d3e1f2e4d51ed1472ec679c322835fc683e169caff9",
    "test/meters_fixtures/wrapping_hours": "44d1fa2c4ae927f7c3cec7d536681adad275e903bb85d96b32c8aa0f176d8df6",
    "test/model_config": "b903e474a3b17fb8208c045e66e8ff220139f9921dbcea0450b509eac4a2f39d",
    "test/model_config_12meter": "66fe579ad32962d95216fb80fee05ec892447f2975fa0e61d6ba298cb0af2844",
    "test/model_config_4meter": "ab743e8060149b5851080b191ba43d92599ea8704a4a52f2505bde7965ae359d",
    "test/substrate_variants/boundary_wrap": "3e460e3f274def2d2fe665007c8c035769c536d80505f35d9d7536f8b967eb6d",
    "test/substrate_variants/cubic_partial": "1f4eaab36e131ef86e652f81ba5c01d1637738b5efb7992aecb4a9d87d73915e",
    "test/substrate_variants/rect": "42173c9f8f82d8b07d675e094f0ed5fa356eba8a86a5a0ecdbeacba74163fe02",
    "test/terminal_goal": "8e97be88f91a6bb6b80cbe79262abf1f0b66e5ac68e26462a184aca68a27170c",
    "test/token_none_distinct": "3e7c595ac383a2f40a6eb1e73b596fa1703cf7b5c31eecb6268228c0e64c7c20",
    "test/token_set_smoke": "443db2359227ebb0428325aa61d4dd75b43f627a82ba9cfe8cd5fccf68dde536",
    "test/token_sums_only": "586c24ff6f27fa9268349cbc1d7a58e66b42fcd5aa700585841870ae353ab01d",
    "test/token_transfer_a": "5937759c230ef59177d721259d71842074ea30c7a8ec553450756af8679f3c04",
    "test/token_transfer_b": "a7c067ba8502edb9e46b5d71732c1bf2f9fc3ec548fae07bc18bc8b3c7b52ead",
    "test/token_transfer_c": "9c7a9a1b5c6b07c76e6ac23b3593cda41d6ed6b8df63a7e709434a862e737168",
    "test/trait_roles_a": "c67b51e8437843829f240bb639c28b34e13d507afc7dc086b71ee04436d7b307",
    "test/trait_roles_b": "f9e4a90a287d88aa55287807ce7a41acb4bb9f1c1d066d93d461144209ba8cf2",
    "test/two_rooms": "2173074d134b334cb2dd11744b7e36141e822f6d3e610f268a9a77ef72a5e39d",
    "test/two_zones": "26e2700de19a8afeb3004e876079089e7894172fa1e2f0a2ca3f16e5ee4ddeab",
    "test/vfs_bar_access": "00e34746a84ab73278d53b585e44c4708e1ee30fb4dfec6c4f4e9e114200d975",
    "test/vfs_dependency_chain": "0893f494e2a4df0b1a7a25a6941b45c45e40229bce7461ca16e84c5617806e87",
    "trial002_money_log_gdp": "d42bf9d39ca2c354b391d91977ea4f66967d26558cd1384bab06b2da3c4a4a41",
    "trial_k_cold": "45489738f4ec40309925591d3f4152dfd9412255527165e800f871ec25f98985",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "a15fc2beb81e0fcfa3c0150bca3010f395cdf8717a4272ceded6419bcc552f6d",
    "actions_hash": "bdff5ad9005ae26e372c57b692e3d350f0f1dc458ab656f62b4c6dae72665738",
    "affordances_hash": "66f48215e4c080f4094673cce5ff1c99a676b64c8802e54f3c8813cc78380856",
    "arena_hash": "ff6026f13552406e1abecc913be6768b659b3caf3b13c6cbd1ce7cd1ddb16c8b",
    "brain_hash": "7c24cf40d46cc90625c7a2909036050e426ee69787b4f0f1632ab77a841c9f91",
    "compiled_schema_version": "d633c219f59f9f155ed7d6e0b35672fafc9eac7a3795fe49553ac75f4158ac3f",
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
    "resume_gate_hash": "5d8efdb20a464b0b100e0ba171dbe97c6aa4bc7201bd8ddc93854c6d919a8ccf",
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
    "vfs_hash": "2b96e0600f06a65bd714261cdcc1bc0f937c4d33b8f03f98783981ec22d341bf",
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
        "compiled_schema": "1.98",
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
