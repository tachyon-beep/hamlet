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
Against 0.2.1, the new source evidence moves the compiled version for all 58 valid packs.
The VFS read contract moves vfs_hash. Read timing and command sampling move resume_gate_hash.
All 83 levels keep their token, layout and brain identities.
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
    "L5_multi_agent": "03097a22acb11271a75aef83a63d9b958544b7cc5d341cd7e283551d2b69350a",
    "aspatial_test": "01c510f363c94012efd770f9c02ff5e4362c1cb011885e49fae947e596ed14de",
    "default_curriculum": "66efdc02b6ded303e29ce91f02b33a5e0639214dd0baa28f8866bee7cc5f1500",
    "reference/dispatch_a": "48316590f69c7153083d21bafd3e4b2fdae8f3e3f64eee5d2fa09ab6507e7084",
    "reference/dispatch_b": "8675ef75cba112589e28a1f7dda192d1f7ffbecf66b24d13f97e12f0de3ad724",
    "reference/lunchbox": "94456328434b52fafb861f19dfe0c620119f808687044a4723d002794f96d090",
    "reference/model_pack": "044975bae013f20214a3287acc1165d7badb71a6e51c44c1f161aae0c7672394",
    "reference/orbital_foundry": "eaf308e02b58709137cc781819bb27ab22a8f0248ee857adcb78aa52690fdb00",
    "reference/workshop": "eb217c3ed33e69af60cbd40d132e01277022ecd9356fc345b86f615d03644a56",
    "reference/zyjkl": "2c3269f8afb75dfaa1b5603e735eaa0db12ef71034cb4c5a26cc328b1243843f",
    "simple": "8a121fe9e3daf3db71e66bcfd90f77ae76d478942e31af3b86926db72012a9b4",
    "static_epistemic_access": "384eea5c773acdd1175d4b629105a075b1fb6697c9c3bf96193c8868c60181ad",
    "test/action_masking": "5fbf50bae88af22eb2235a925669295ab3a97b9f748dbbf0ed478e46de13072e",
    "test/action_space/aspatial": "01c510f363c94012efd770f9c02ff5e4362c1cb011885e49fae947e596ed14de",
    "test/action_space/continuous1d": "7501eee71c66852ba8ef63ca62da5cef94c23446d0372eb05d8b2f76d5034fed",
    "test/action_space/grid2d": "d836a4c00ce61c01725736f15996c96f8eb5486d202557976362d42f6e1fad69",
    "test/affordance_yield": "4e601bc95fdbe5d8ba271c34ffaee6b1b8971ece9d46c2b0436cd0ee50a83e83",
    "test/bac_remediation/dueling": "cea3f93b627559639e27cc7cf0d18bcae714f564f0f4d44b97f80188dd865388",
    "test/bac_remediation/feedforward": "cea8b21ffcce8643d4d31859c66617c8d64339c1a44f9133b3d5cadc6525df7d",
    "test/bac_remediation/recurrent": "ee2f4d87f7c83e91b619104a4613b4e4776ff16fb95fe08547c539c908c89e73",
    "test/bac_remediation/token_set": "4bd196c2c92ede2defba6e8435f1b1fe2e897a614a22394a440d5be1435b1de3",
    "test/check_wait": "e5221f3dfcf9a7a00d412721d76852925375a2ae4cf722a895e1c44b3ce004b5",
    "test/drive_recipes": "d6fffcf6140f0f2546e3d39950edf81bcf53c2dc75db80ba355079cb81220dd8",
    "test/drive_vfs_variable": "48fe412256fcd5ca522e3f3cd1e61c4692716118fe14466433ff07b396e68d1d",
    "test/effect_twins": "9c974f5607aea670ecec19256f108d7ba8f80ffcfe00045e5711c8af28f7ce61",
    "test/effects_smoke": "5676bd93a65c716ab8248faa8a365f6185ca764ffa8a57a08300ce1e95603af9",
    "test/episode_lanes": "edf95e0ea2ff858e251f7e6c3c83c13df473501911a4eacec46918e9380e2ce6",
    "test/gridnd_4d_pack": "6fcc115b56c063ccc8b846a1649878f5f7710dd87a2966025ccf5144fe9987a7",
    "test/item_profile_rows": "0f65bc2818a87da52ef0d8e9b1ee3c4f6cc42410614218793f7fde2ff1fb1791",
    "test/items_smoke": "daef083f99c16c64ef19b88af6da3a853af525b58bc93da5ca474ecd289c9965",
    "test/legality_trade": "a3b53e578aadfe4a568f144a124b1d2cef3869c8185fff5ab524ffd45bca1226",
    "test/meters_fixtures/colocated_gate": "9f2b2d062dd4c950a091406d6091b4552b1dd0f8604502fd02d3c73e0f0489b0",
    "test/meters_fixtures/hours_exposed": "4bf6cbc5abf79b5710d5443e134f492f9c0f3c2b64e757e8151b2eaef5188293",
    "test/meters_fixtures/interact_cost_when": "e6f5c653de3b03e3779b1c4242206316b528f2b71c1bb599a63209fd1aaa91c1",
    "test/meters_fixtures/lethal_tie": "0a101fef69218170a9582eeed0a4c823589d0208dfaa549e41bc244c6c7b93ae",
    "test/meters_fixtures/modulated_multitick": "071a68446ee3ddaa002d318020e2120afd59440c3f4608854f6324fe302d3adb",
    "test/meters_fixtures/wrapping_hours": "0edab4bcfedebd98c04cc12cf9eb71562522e445e617d1f95b2d85c09c84448c",
    "test/model_config": "b6b1ef03e043a81b4a5ed63bab3e68c4f16a698d2b7cd4c1dfe6f2ac2853c089",
    "test/model_config_12meter": "68632b3c559bb342cfe6aa02ae081a2e3f5c01ed9a3da919e05d18666a6e2c5e",
    "test/model_config_4meter": "5ab8c28b54cfaefc27664c5c727acf146f5907c47a62a0740840e0fcad11dfeb",
    "test/substrate_variants/boundary_wrap": "8297e86f7b6e896e00a8b4125aa38bb82fd947fa8d3d618a8288a9d23c9e0a8d",
    "test/substrate_variants/cubic_partial": "dbfa861a4bd0788182c0838846f888982d80c48b415cb3a9271584b13e29f323",
    "test/substrate_variants/rect": "0bfb7aa07fd6438ab3e34d331ccc3744d2059799a683e609a5f8c3c68ae5ed2c",
    "test/terminal_goal": "46048aea5bd32060919b40b5f58e9ff326bd4f1c9e85c7aa72abff9634d30b4a",
    "test/token_none_distinct": "c6fc6124df24a87babd27b9cdce91d54dda6c6cf9f5aa37c3be87b416b0888f3",
    "test/token_set_smoke": "c1adef3eec255b438e77e7e7661c58d2e57df69924d8febe2f750e013d50c331",
    "test/token_sums_only": "5b9883afa88cb186bcfebd83f771fcee3617f5a09ea978111e4d133dbe876524",
    "test/token_transfer_a": "a9c1462cd9a9c362f7e379d3389c60335aebf8eb9632e4306889a79644974c4e",
    "test/token_transfer_b": "93d4a8cb44110a921bd4ed31551b8f4778d1b4a06e3ad966c7199d9a98747f88",
    "test/token_transfer_c": "2fb06bfcfb5ffe95c2d513e119aac41c5afcabbe0a537d357fb9d83a69c05c3b",
    "test/trait_roles_a": "080b7b99b39e75a8f4ad2b7a0040b09fa63797da5e076949ff5cb65d1ad3919f",
    "test/trait_roles_b": "420a2d17786fe5b6132ec472b195de15f7666fed87b4e80d6c00ce48d7f66e12",
    "test/two_rooms": "f88a69de9c6cf828b8b483f98c99f012f1e25527a24b2268bd64961aba55a810",
    "test/two_zones": "ad4424eab48583acd0f79e9324243054900d1c2b1c139ed8dc7a673c9eb71cce",
    "test/vfs_bar_access": "7355ee4e87a6f39bb09e2a85e7e17520827944d8cf434b838ffd1bdf55ede785",
    "test/vfs_dependency_chain": "d172bf724300a12a95a45b96d8c533a15eeecf60fe8864d5f4685a558a18acd9",
    "trial002_money_log_gdp": "d6a0dac84e23f843f734f97f7cb649f8faece469c24f50fca3124330daa82557",
    "trial_k_cold": "8ed63e50a205a28aa87981c2b159455329d8609233167a01a30c9ee7e4eef3f0",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "0f44b3a1d62153e3adeb2bc09b9d5f34a61e5c42cbf10468f3e085f492ced756",
    "actions_hash": "0b5cde1bbb4696bfb2fc944756aca18daeaf84ed946eccb3c285793ed8ecfbc6",
    "affordances_hash": "e095f1ce322f0f460d341e7a889c0a3888318ca8d7c37baeb7dc4dcb9eb964cf",
    "arena_hash": "b11db49a525c64fb1a4215e6ec493a2a801fc40c6aef52dbbf3732b6c1ba71d9",
    "brain_hash": "a2d0113631eac890c3bf3cb56cd97e76e2c2963d42bf76bbbbe63fd0e49ef7e2",
    "compiled_schema_version": "d6118b0fecb77eea75a99382a216e959bda4639860bec1f63c0212d717562ec3",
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
    "resume_gate_hash": "78352d134927a91ec5511260b306d1bedd3437e1d7576fa442d6c800fb0c703b",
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
    "vfs_hash": "3ed51195fbea4ab6443728f51c935429a2529cdea9b102373644f64c4a240690",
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
        "declaration_schema": "5.1.0",
        "compiled_schema": "1.97",
        "checkpoint_format": 38,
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
