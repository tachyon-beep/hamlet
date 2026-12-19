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

The digests were recorded after the A44 schema migration. The comparison with schema 4
covers every pre-migration pack, including the three deliberately invalid packs.
Compared with the intermediate single-collection format, 1.96 moves the compiled version
on all 58 valid packs and the items and resume hashes on six. The layouts stay identical.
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
    "L5_multi_agent": "ea898c18ecbc0debf4136d829e3c5f750a65193343b572ac9d2db681432738c9",
    "aspatial_test": "f1e4d362a1dc3eb2b0ff3ea3a0bffb6af53cfe05a52ada8bbf611e447235035d",
    "default_curriculum": "052b47e37af75e2a3b629a0a0f72a644f3f6098df81c515080ed9a1755c72ab2",
    "reference/dispatch_a": "2665346e636f9db16f412f5f7d0ae3ad6faa9d57feeb9633e791fa3eecd83150",
    "reference/dispatch_b": "c802ae91c5f6dc95575061a63a89f9c8333274fa8b453b739092e1b20008d8dd",
    "reference/lunchbox": "3e8ea9e2ee2c6b9f75e3e565e63772f0b602f4ed66a5e0839a3c13bbfd9f9007",
    "reference/model_pack": "7546553737dcddc099089d8a3f9c64825a5dfa9a0a2e5fcba3d77cd40f8816db",
    "reference/orbital_foundry": "58caf588d5168adfbf67c177923159a3e0bbc2d972cfe415f4e016cbb17c0bed",
    "reference/workshop": "0eca9bb6f36b1db783e4dae116824ba81d1aabd718c66c138e5512a7a641bcbc",
    "reference/zyjkl": "357c58bfd6b7fc5ee2ca39e0a1a80fba3f70da915c7a30c11bb3bcc43b93b733",
    "simple": "168d9dd59313458b5aab0508e456fd3bea03beade1daaec4a8546b69def2f766",
    "static_epistemic_access": "b10240cea230fa411408fea31c241c286e103bf5b3b8608829a0e71358184149",
    "test/action_masking": "a888734c6f7a214ba1b2d235c4f5a33d5878f8c7b1bc26f7b77f657383de4ace",
    "test/action_space/aspatial": "f1e4d362a1dc3eb2b0ff3ea3a0bffb6af53cfe05a52ada8bbf611e447235035d",
    "test/action_space/continuous1d": "10539f7f68f99a413ec42619ef679eba9e9cf41f9cd9c19a6069bbaf9d2870ce",
    "test/action_space/grid2d": "61439d90cadee601b217574aa706d0e9b46951611e43e91a91357a0f0d3ea384",
    "test/affordance_yield": "c7745ddfb0287cae04a77c2a0e705948ce0c33a8b3e5c5fc59ae142a5de274bc",
    "test/bac_remediation/dueling": "8b36048c4fc69a46924bef0eadbe9912cccf223c2a9e6c2ae0a504e54a8db7ca",
    "test/bac_remediation/feedforward": "d2c7aabc577717710c52d35bc9e960b1a1a6b1b4600d1318ce133cb0183cee99",
    "test/bac_remediation/recurrent": "f99d2818c6cd4569357c19206e7aa3ed7ee6e6861d69c192a93893430ddf3d80",
    "test/bac_remediation/token_set": "f64ecf5b0c320169c3b3aaa9fd28b13d56256ec55da59e8f5b5d1decb63e1607",
    "test/check_wait": "5b2d94fbb31a5462392c16778d322b96e386002aa90853d7a75f95206ab2d678",
    "test/drive_recipes": "b0794b1a08e58b2c0463e6c796c93c0996c5f95a7be7266def55e0353af7b25f",
    "test/drive_vfs_variable": "8aef5571b154ae5bc0a31973de2a68d41f50da68c39ede3b224d1c89b4efbf43",
    "test/effect_twins": "34b80951c23f5e6c1b1098940230a6adcf6e11c1b695ada46846b16693d9f106",
    "test/effects_smoke": "270da9736d642176a1493923e330cc1b47653a120a19089935b6fec28b0a44dd",
    "test/episode_lanes": "4c6c857c0b3058655192aa0d76662989846f51503ec4438d942b74a60e2993fb",
    "test/gridnd_4d_pack": "8c67418a556889e0f33968e2759a0c5d25b6edbd8e69cd6e45da914ba810086d",
    "test/item_profile_rows": "a57ae93515a0015905a1fcbedb63d2ab94d33c3b2541e3238b554e5b9a168507",
    "test/items_smoke": "8ffab2093f82abd94bb7fac297bc5b99d7182b0a91fc62a1b5c7a958526e49e1",
    "test/legality_trade": "b44d37e52fc5fb8255850cd40dd1e84ef2140073b33d23cc329565d5c32702ef",
    "test/meters_fixtures/colocated_gate": "ed8dd4f5296e2f7438b321fe2bd156249be1d39485f90208190ae6a10da28fa1",
    "test/meters_fixtures/hours_exposed": "d7328cdde6cbdd69c3f4f843d8f74fb6d69faddff5bb685c134c890478b58df5",
    "test/meters_fixtures/interact_cost_when": "d0f575746a1e24c70881871ed8387cdf5f7c5d991d225d0b48fd18356e16abe0",
    "test/meters_fixtures/lethal_tie": "78e41e2e708c89a6224e6a34ba28965b8730c0c9c7ddabaf73c17e097b885b0c",
    "test/meters_fixtures/modulated_multitick": "423ff062df390c8b776d78794fba8bdbe1196985557ae2b4e3b47231efe6bfd0",
    "test/meters_fixtures/wrapping_hours": "b2d8df695f20db785d6c6573f6bacc37acf05992a225f70ba183d8cae1d3b254",
    "test/model_config": "c65006b4c0e3045ec29a7cbf67b93b346d14b124d9440910a293acb62c8d87ad",
    "test/model_config_12meter": "55a5106820126a78cc2bd5d534a120ce2b8df352e7f250bf55ac497e308eb9d0",
    "test/model_config_4meter": "c65cdcf6f02ef5cf49dcf9b77b8a2b7fa80e4227011642f193e9dcdc9fd0e0e3",
    "test/substrate_variants/boundary_wrap": "7cc90b878dc58154b594207c803e10468704253581c5513a212a609590aa19f6",
    "test/substrate_variants/cubic_partial": "ac18c2cbbc70a776437de72aefa7a4528e5d765a59d4c575db28c0dc73be685d",
    "test/substrate_variants/rect": "738db00a3bf2d50f7939e57370e8d258314304fed710b6d244e3099ea3596b2f",
    "test/terminal_goal": "6245db2e701e25f22ae70a2393a48a50dedc1110e08b2053fa05a92d9ad215ef",
    "test/token_none_distinct": "39c919c4caa5d88421705f25a42428635ef5494933dcfa906ffc57c7ca8ea69d",
    "test/token_set_smoke": "dcede9eeed849ea835cd5d53767f067eb88a00361820782d0fac8c6e0c267880",
    "test/token_sums_only": "bfccfccf580c50655413d89d0dcdf9750bbc60612b936954500f682d7b084827",
    "test/token_transfer_a": "2b2d5e8d25b810ee4fd555f8292505d350007eaadb5ea55c439e5086912b4311",
    "test/token_transfer_b": "ffd1e5bd4abbb5ad968dd96736f69cd4253cc6c1bd057c50f024d9e8378c8d32",
    "test/token_transfer_c": "347fd6058d3edf1ff71203dadf4056bd357576eca5162735c51c760cb18b0a96",
    "test/trait_roles_a": "294248006409cffc09996fa352da52c08faa38bbbbd13e6698a487289360a892",
    "test/trait_roles_b": "f11a7b1bdd48ebbe0f1b80978c9710086337f19d37b78a6325276b70a444acc5",
    "test/two_rooms": "2d2e33c68cfe9b8b589287997857bfe0b1ab7570c752941e209c1bf551c387e1",
    "test/two_zones": "5d51ed65cc368e1135591e6bae675e074e6ca74cd4461120686fb2cd92a20951",
    "test/vfs_bar_access": "1fe32b84f79af9fb938dfc6b53e315e5ace7c6547e0dd4f285cb186365a27b06",
    "test/vfs_dependency_chain": "8b66bea1567adf7f13704f4f05f36d1d7df1e19e58334ee2019b40641de0c21d",
    "trial002_money_log_gdp": "497bef66d12f95508a44682c1804f6adc00fa50f14da19138e095197b1f34048",
    "trial_k_cold": "cced5a4fce8f31caea8c63ed600a5a9eae597d4db6e4d3c81f638262d02fd9d2",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "0f44b3a1d62153e3adeb2bc09b9d5f34a61e5c42cbf10468f3e085f492ced756",
    "actions_hash": "0b5cde1bbb4696bfb2fc944756aca18daeaf84ed946eccb3c285793ed8ecfbc6",
    "affordances_hash": "e095f1ce322f0f460d341e7a889c0a3888318ca8d7c37baeb7dc4dcb9eb964cf",
    "arena_hash": "b11db49a525c64fb1a4215e6ec493a2a801fc40c6aef52dbbf3732b6c1ba71d9",
    "brain_hash": "a2d0113631eac890c3bf3cb56cd97e76e2c2963d42bf76bbbbe63fd0e49ef7e2",
    "compiled_schema_version": "a0ca78e33ad6dddcee12236525d778c3d3ab72628d5ecf29dd1cd2d21164651b",
    "drive_hash": "b513923b0cf3dac47a3be8b2464c593cccf4744e30fcabfa2ef6586247a4bbeb",
    "effects_hash": "c8f687b12413e45c4aa58cfdfb903ea7682ee4b7d0fe74c766ef038e4ee74de3",
    "encoding_version": "2404a6ca5f38dc633862a3c6e317de4aa05d49d0c2d4b9879ae5bed0c49280c1",
    "evaluation_hash": "74cdd833d583143054f43603ccbdd70f948d1acaab64f62ffa5ce7cec08a71a0",
    "evaluation_worlds_hash": "163ee9b07bdda3762c0c52d9cd3fa167659f962366ceb80a31860706695192c0",
    "experiment_hash": "a286aa515555460cc292555e97dd5376b6be094ac63c03018876ed256c874895",
    "groups_hash": "b262ec04c933a784612b58cfe602b6f212d4efb0e1de0d32b18b9fea234aa5b3",
    "items_appearance_hash": "ef366c1bb85d75656cbc2f4ea1cf6846a01b7160a41508908145d6d91377925b",
    "items_hash": "1efdc6a576ae395791ce581806a9cf1baabf13f47f08478ffbe32e3db6f340a3",
    "layout_hash": "7576cfb3e72cd944ed253e1a3c114f93c3f85b714e48a613759ca26d99fff92e",
    "learner_hash": "2b9dda722c1aea88e4ad193d0602362686bc78808ef05242534f4a2ff59a8155",
    "level_hash": "9cbeed35c5ca38ff18f9135dd65fcd81098eb8f631bd27e07535807d1eeb5fba",
    "measures_hash": "3847d94e47eb05c1df1d2825e3db7f484f667db8fb03b181e3255d867c835773",
    "observation_schema_hash": "966eccb5ed8292c519baf4e8decf305ab8c6fb86abb3baa271ed925efc058b33",
    "pack_brain_hash": "8ac9e8c0402ae86c5cc408138ef951d9642c833b1d53db9036e2df5b422bb54e",
    "resume_gate_hash": "0d9c9f911801b2102c1c4b33e2d3402ddedd67bb8175498d4ad0cd5dfe13b5f9",
    "rules_hash": "a85483a4299da55a5233742acf95f6493248413e96fb1090de7047ab53fb4b09",
    "run_hash": "127a531f7decc217081d6e97310b438fdcc5264670df0fa257d672671b3717dc",
    "stratum_hash": "42e3cc8825c6555c65f3f7d602bfd88e4557369b9cc22bf4b91a771f0ef4932c",
    "terminals_hash": "d1421c622d88e1c495a36f7839f88217bd43039ad1c03155139ab52bba4eb1a5",
    "token_type_schema_hash": "395dc527d3fc95ea91efedd8ecf1497739dc4d2a40653839738178dcaebcb5c2",
    "total_dims": "eff2601e75d6c4ecce8ef680c34a56c4653092ed488e97255706f6befbbcf729",
    "transition_graph_hash": "b22383bf1ce9199e40079c5bb4c1e45b543e1a5adc85cca20ec1552bc458d50c",
    "transport_version": "d69f63ba218ac4f2aaca30d7771de6baa60d3d3348d851ef4d6836529b586481",
    "variable_schema_hash": "85962c5cca6352f6b952aa2284099743de70f31257951dbaa35d468fa77dddc6",
    "variables_hash": "c6126d46ee819daef99d849ef78c41134a340d5ddbfa912b4f2d3f10fb490d03",
    "vfs_hash": "ecb5b7dd77e117f0c6d201fcc4299b260c96d2810c83e77127c4b14b5dcf7d6d",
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
        "declaration_schema": "5.0.0",
        "compiled_schema": "1.96",
        "checkpoint_format": 37,
        "encoding": "token-2.1",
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
