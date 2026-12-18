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

The digests were recorded at the commit before the group table was introduced, by running
``shipped_stamps`` on that tree.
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
    "L5_multi_agent": "364d74f0bcf15c7f46c61c74fd5ed08305b54fce6b45530570b6613c802262fd",
    "aspatial_test": "d4d8ab708bfa6de5bfeee026b86acfaca83a11dd804412731e8ed98320650c32",
    "default_curriculum": "f82c6ddfcb7388abc95c90a29d90f7255ee209a5fe68c3f6e03f953ba058a427",
    "reference/dispatch_a": "204824e19c26c64133eecdcb09d6166bed444b29816f7077381763faed355772",
    "reference/dispatch_b": "0ba8d4942a092ef4a489d5292f81e223c5efb38c2a9d45f2f59daea0e8d26ea1",
    "reference/lunchbox": "71a14c8181fbcaf4c473409eb0a736af0bfa39aba0cc3f31593b0f15d28fe48c",
    "reference/model_pack": "62bd022ca203b1ae1350ffe392f6ac7f4d9fc98da803ad655c8c6c56ac5a06f1",
    "reference/orbital_foundry": "82b97e7fff6d64e82407fae8116a0fbd00b17f9fe4954f13fd6b4e5e4fef7ad4",
    "reference/workshop": "5d409b0b9d78392e1398a9e1ce23baea984879b15d5dbeba3836494590718e64",
    "reference/zyjkl": "6281b9af6586d7ad34b28a66600bc446581fa0134b07558f9b1e38dbe7c4aa44",
    "simple": "6d607fc14f40abe4b0cc9227de3699beac67354c8c58b4f4747d8143171ce240",
    "static_epistemic_access": "b0e34bf39e64b0dde9922d662ac7f935b1bf6ddae96e6efe6793457971c4e65f",
    "test/action_masking": "df3a320b315e125751c3a0ff5fea90e97a488ee894b453f4e6afb2d7e6ebe3e1",
    "test/action_space/aspatial": "d4d8ab708bfa6de5bfeee026b86acfaca83a11dd804412731e8ed98320650c32",
    "test/action_space/continuous1d": "008cfdce2efaf26b78f407eb18ced0a53c8470ca88a97017cb9f29adb87eec29",
    "test/action_space/grid2d": "7ca1a73b0e10ccf7286db335241dac426e84ad8f43dc65ba987b9ab98f2aa59f",
    "test/affordance_yield": "e05aa22f3d807da5a7597fa0cd73e623d891d04a66aebfcb22f53950ef66da4e",
    "test/bac_remediation/dueling": "c1e3692627f4bc8cccc8e0c1846bfcf68b632a5a91a71473c64bc6d9801545ab",
    "test/bac_remediation/feedforward": "096a77ca5ac77a38394f53900e2d07a0e2379afb0be10f92a22c7bc1d9b1d6f3",
    "test/bac_remediation/recurrent": "e7aa12e18450f393843e9de276343e504b24c5fe767e634dc4e6cb9b027ebea7",
    "test/bac_remediation/token_set": "95acc3729e2fc4ecff084c2b1fa6bc1d2ec70bf758931d3f814fa841613b4426",
    "test/check_wait": "3bb5c677cbb53c3822518337f0585fc582a307ecdede1cec4450e23c4d2daf08",
    "test/drive_recipes": "89c5b51e85025c45faa29fc64f526ada70f7aa12db03a3f3ba36d43d95e5c6b9",
    "test/drive_vfs_variable": "b3fb570c0bd20e104819f9c456200d8a46c3afaa16e87e792b1c6de8b2ffbffa",
    "test/effect_twins": "ad78e7f1d91ffecd3111643d069e20a1baa9aab70b11d1588a18d8b41151021e",
    "test/effects_smoke": "f22e2393f5452ceac107d4538ea5d76a06038a98dfcf4b9b3bdd5325a9107d9d",
    "test/episode_lanes": "2ea0f2da19d24c8344a1ad2a36f581107ae7e92dc93d9e8d7ff9fd3caac70670",
    "test/gridnd_4d_pack": "61039d04739ac2f42002afb1b700d7ccb7763333e23f89fcc90b77a427bb8532",
    "test/item_profile_rows": "1c0ae697da314bb5d7bc7cbc8559e58c540121c38b8802ab2caa7aabf6cb3440",
    "test/items_smoke": "6ad7278f28b03409f9f2dbf77e1426eacda6eee6892cc7dd3f11ad67daceba6b",
    "test/legality_trade": "456f8a21fc4288adbfe56a373cb97df7d238eb94496c1d42112cf457ff034f19",
    "test/meters_fixtures/colocated_gate": "39ea105e1f934a107cab5d58e003eb40e8ef96235c67b32c0b0a032260d3daa5",
    "test/meters_fixtures/hours_exposed": "412f1b13797186ec8f75ad7a344c440f0e187674310afc3fab6c47b53284f6f7",
    "test/meters_fixtures/interact_cost_when": "ee178869d73e9a148c10f8f373c0d353b09fe04ec09cb265d2643bdb51c546e6",
    "test/meters_fixtures/lethal_tie": "8f29be230bc30784b65ce82f5359e8f62e95284f516a89fd8cc07036071720b1",
    "test/meters_fixtures/modulated_multitick": "12a128ed9d9641680965c00f100743b25b7e04e1fc86eaef894c6559ceb3ed9d",
    "test/meters_fixtures/wrapping_hours": "d6a0b3f28572189622379cf59e0fc95ed4f7fff81f08b2c064534fdb0f11440a",
    "test/model_config": "ac22f022b602e01d5e8fc272c2e12c3c2960ce786165bf8564d6210dd9afb2ad",
    "test/model_config_12meter": "215de6e2ba2070610598b3cbbceac69fc345cae451cffeab3ded80de266970f5",
    "test/model_config_4meter": "e0dea44a5c6b52a35449cd17371be108a518058fadb4cb556ceab85e57d7a920",
    "test/substrate_variants/boundary_wrap": "47decb2c59c0d305beac817f13fc6e26032005f774f129912189b71881d2910a",
    "test/substrate_variants/cubic_partial": "96d5c5ffa10c9dad1f2a66498a656769a5f16c783777bb20daf7279d00610281",
    "test/substrate_variants/rect": "64adf666707b38e85be7fe9fea6c9319560f3e5e61ee96b6870204f1d82352e2",
    "test/terminal_goal": "3c6c0f7465d94303ba8a19368ec832de948baeddf27ae73d316f74decd353afa",
    "test/token_none_distinct": "51256d21ca3e2e706a8afcfdb9beb8b1b25495b15ce512db4a5fe98f2e40f0ac",
    "test/token_set_smoke": "7a9f2e6c09de4ac18d9f51c6cae54481ad3d6cbfea2f03c6f7dbc4b96c10e3dd",
    "test/token_sums_only": "d423e8e19aff0efa26d8465a742c628c10c99928a16ada619bbe5aac7d6e8b43",
    "test/token_transfer_a": "7807947234911b4cfe04ef54b824668afd47562b23ce53b5cf605edce2fd56d3",
    "test/token_transfer_b": "a1d8d5a8a4cfd69b9c38c0730d5ea6b80ff8806798ec7dcd431ccebddcfc125f",
    "test/token_transfer_c": "2b33140b2db9452231e1e519686522d18c61687a01486191f2321763f9753260",
    "test/trait_roles_a": "82621cd986ede061b19f7582cf4ef3c91e34d446e93355e2fd0a181dff5c9b8a",
    "test/trait_roles_b": "2007194632df0e95c471b0bedb56da81efe9a420b811e4b7b20b8fc25a0eac87",
    "test/two_rooms": "f0fd611f60687a693aacf997539488d0576866c35c85e655f17b27ee9ddf214f",
    "test/two_zones": "0003e559bbc5aab22efe630dea6e354b766fb7313f9ec5b88991c9d3bd0d1358",
    "test/vfs_bar_access": "c14ff2df0c4c72ca72d48955f67a0f14d88feff4cf2da2ce6688c96d17f94e31",
    "test/vfs_dependency_chain": "3b06ab7bee2def8834ca522477e81e18d60c7097c5982859849c0c4c66641d5c",
    "trial002_money_log_gdp": "67a5164f0f60a9d36a0cc4c4f7c40413c16859d9e39ec3b065de217bc886716f",
    "trial_k_cold": "517d0c4245a17ee42b5a5cab56206d5162b4e5e6854284a5ab68b1dfd938b9a7",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "0f44b3a1d62153e3adeb2bc09b9d5f34a61e5c42cbf10468f3e085f492ced756",
    "actions_hash": "0b5cde1bbb4696bfb2fc944756aca18daeaf84ed946eccb3c285793ed8ecfbc6",
    "affordances_hash": "e095f1ce322f0f460d341e7a889c0a3888318ca8d7c37baeb7dc4dcb9eb964cf",
    "arena_hash": "b11db49a525c64fb1a4215e6ec493a2a801fc40c6aef52dbbf3732b6c1ba71d9",
    "brain_hash": "ae9fb88d154ea0f4d7a563611c55556b7ebda22317f4c592103a09648479c1a3",
    "compiled_schema_version": "905beb01ac8182e669b228ccb821c3ffc40589cc74d41382a762f17ac9e8d5c0",
    "drive_hash": "b513923b0cf3dac47a3be8b2464c593cccf4744e30fcabfa2ef6586247a4bbeb",
    "effects_hash": "c8f687b12413e45c4aa58cfdfb903ea7682ee4b7d0fe74c766ef038e4ee74de3",
    "encoding_version": "2404a6ca5f38dc633862a3c6e317de4aa05d49d0c2d4b9879ae5bed0c49280c1",
    "environment_hash": "e732f1198123fea5d4f2327a94410b356948ca3ebad513f1f603be915a4c253d",
    "evaluation_hash": "74cdd833d583143054f43603ccbdd70f948d1acaab64f62ffa5ce7cec08a71a0",
    "evaluation_worlds_hash": "163ee9b07bdda3762c0c52d9cd3fa167659f962366ceb80a31860706695192c0",
    "experiment_hash": "a286aa515555460cc292555e97dd5376b6be094ac63c03018876ed256c874895",
    "items_appearance_hash": "ef366c1bb85d75656cbc2f4ea1cf6846a01b7160a41508908145d6d91377925b",
    "items_hash": "d40c19c31ad275eae642f0781478e58498a8d59e3b83f6efd359f8fceabfc8c5",
    "layout_hash": "528d0714dc0fa44731dccd0ae909984980b77f2f69ef37a7405944041504c5f3",
    "learner_hash": "2b9dda722c1aea88e4ad193d0602362686bc78808ef05242534f4a2ff59a8155",
    "level_hash": "9cbeed35c5ca38ff18f9135dd65fcd81098eb8f631bd27e07535807d1eeb5fba",
    "measures_hash": "3847d94e47eb05c1df1d2825e3db7f484f667db8fb03b181e3255d867c835773",
    "observation_schema_hash": "ce79ca771b650357f40331f3130b4491f880843d6b4d8bb5114471050e94ad7b",
    "pack_brain_hash": "db9acb8f4d95b45c76840eeb530715f797acc0eed3d59a1ef497c85831c8ea9e",
    "resume_gate_hash": "a61a8dd5f58c90ee084a7aac1395e7beda98c98bc6916ec22b1b5e93608bb225",
    "rules_hash": "a85483a4299da55a5233742acf95f6493248413e96fb1090de7047ab53fb4b09",
    "run_hash": "127a531f7decc217081d6e97310b438fdcc5264670df0fa257d672671b3717dc",
    "stratum_hash": "42e3cc8825c6555c65f3f7d602bfd88e4557369b9cc22bf4b91a771f0ef4932c",
    "terminals_hash": "d1421c622d88e1c495a36f7839f88217bd43039ad1c03155139ab52bba4eb1a5",
    "token_type_schema_hash": "395dc527d3fc95ea91efedd8ecf1497739dc4d2a40653839738178dcaebcb5c2",
    "total_dims": "eff2601e75d6c4ecce8ef680c34a56c4653092ed488e97255706f6befbbcf729",
    "transition_graph_hash": "b22383bf1ce9199e40079c5bb4c1e45b543e1a5adc85cca20ec1552bc458d50c",
    "transport_version": "d69f63ba218ac4f2aaca30d7771de6baa60d3d3348d851ef4d6836529b586481",
    "variable_schema_hash": "05f6c7298cab9760cca16d824437c29c0d5eb75404ff16d6af72efb0feed9a64",
    "variables_hash": "c45ce1ae6bc19cf38c10881f4d0b3bab3aa6d30cc710a689028a2e8a70da686e",
    "vfs_hash": "f9d32ec815e97264f2d74bd1c869d6b406cc01f9dac1c544e7bde22c06d44683",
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
        "declaration_schema": "4.0.0",
        "compiled_schema": "1.94",
        "checkpoint_format": 36,
        "encoding": "token-2.1",
        "transport": "compact-1",
    }


def test_the_stamp_walk_reads_every_identity_and_no_provenance() -> None:
    universe = UniverseCompiler().compile(CONFIGS_ROOT / "test" / "items_smoke", use_cache=False, write_cache=False)
    stamps = stamped_identities(universe)
    level = "/all_levels/L0_smoke"
    for field in ("layout_hash", "observation_schema_hash", "token_type_schema_hash", "vfs_hash", "variable_schema_hash", "brain_hash"):
        assert f"{level}/{field}" in stamps
    for field in ("items_hash", "variables_hash", "environment_hash", "compiled_schema_version"):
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
