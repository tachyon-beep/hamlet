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
    "L5_multi_agent": "6a3ecdf1007d0f339e7bd26a22ddc8302bc1d95e6a547a1156e42717fc65a9f1",
    "aspatial_test": "0e0999602bc9244adfd7969faff19bf4b62440170962664b0a7ef8e2eb66b77b",
    "default_curriculum": "a12cece251b5dde939e06fc4e2cd55cd04b12575abc4f85b20cfbca2c2c581fd",
    "reference/dispatch_a": "e50a4c212480a1cafd7a18de3fc0c9990bb1f937a65df043970f4f65b954e4e3",
    "reference/dispatch_b": "203baf3369c102f4a43f5df3b7cfd784a2b9bcc4afa8912ebb53bb9e69e0715c",
    "reference/lunchbox": "4938e01579ea8f30224d10c62fd51211e98bf9dfe8d45a5fa8df2c5cc2656aa6",
    "reference/model_pack": "eb62edfe64e42ac095922ee508dff1600cf903cf228eb17eec92f4eecbaae246",
    "reference/orbital_foundry": "0d12cb1c369cba9ba0ae21f717e8e57b7f7957738e920b09462a4e859a5df161",
    "reference/workshop": "dce349629526b97054a91584187bdc6fc633ef36c5f00b7207bb726db1347d9a",
    "reference/zyjkl": "c1e3595e0040f92cff968c412c043c32cc73a5154c69b7340b5c04fbef3c7f0b",
    "simple": "a15b90a52bc202f1dd76f95da040a1520b622b53d8315c6a069f04fe32ecbb6c",
    "static_epistemic_access": "e6e1ad96a91985ea8fb437e622fbddb94d07ec596b17e38bbc1a1493f3485cad",
    "test/action_masking": "107870fd5a3aeedf5e2e4c95880d1b0ff6eedff6d277292164168fd908523453",
    "test/action_space/aspatial": "0e0999602bc9244adfd7969faff19bf4b62440170962664b0a7ef8e2eb66b77b",
    "test/action_space/continuous1d": "23fc79732b20f200f5cae344c6a87db843257ee71e4f3dd62cf3989ec7f47248",
    "test/action_space/grid2d": "8ea1398fed14e374d086c8051d37d7458d8b9d309b6c5014647cf8039b2eac77",
    "test/affordance_yield": "366fd62c6b42f3be28617081cbd84168a192b83a74bbe0a2c44e0f42d9046b11",
    "test/bac_remediation/dueling": "c4711fe37ba2dfb44c054a4a2a02826894b80b98c61c29bd3dbaf4d3c02f873d",
    "test/bac_remediation/feedforward": "43b74ed66753a74c41931980b0816bc2ecfbb739304348780d2067a040319398",
    "test/bac_remediation/recurrent": "4e2e67760fb2f499822c99eb5324232a11dadb869f00204ee5c29fdbd8a52c4b",
    "test/bac_remediation/token_set": "6c048db1ee86ca8e9ca51502d65eb440de81bd522cd131f9de706c6a378c7131",
    "test/check_wait": "f671b32a9c89f8a986a49203b01869d51e90b308b37aedbe744bf1cbb16101cb",
    "test/drive_recipes": "5127d793d9774520c21f046e68e5d2a5d9ff38b46016bb32bcfd6f581ba5ed0e",
    "test/drive_vfs_variable": "7e10cfdc9de75f5b2e9917b362199555e971c2a2873768310f314aa01665ca2c",
    "test/effect_twins": "3605167d986ba456d94140978489e11c95403e04002de08cf3bf64c32d9304a3",
    "test/effects_smoke": "4e39e4a1240ce8b00594363935218a535effdf8c0063b529b54b785d8419b36e",
    "test/episode_lanes": "bdffc65eff6f26b67b465786fda2ad790b63f06686391fdc2968889ed020a186",
    "test/gridnd_4d_pack": "c47e6c8f0900469e18059adcf022193ed17326a2fd3e439bce06f63131f32527",
    "test/item_profile_rows": "4523b1006eef45ab8adc4716fe4f89d76ead690aac02010f000038768f5659ce",
    "test/items_smoke": "d34a937e865943e889851061f2c6211e9e69e1372a2a272f05c4111a276e157d",
    "test/legality_trade": "b34187a886ca63b8454bc995bd7e1418236e907c69ffee05f7e13cb3368f8534",
    "test/meters_fixtures/colocated_gate": "f29e37c9c0a5cb9ec17baf5311638d51d6bcc011eb0206149065775e641f796d",
    "test/meters_fixtures/hours_exposed": "775671408c18e3e3dae837f37ccab5db9f3bcbea2bc72554a6911a53a43ec69b",
    "test/meters_fixtures/interact_cost_when": "2c021c33ba8cbd3ab9e4a04291f24b93e2e8c30e70cc2be092df029aed90d93d",
    "test/meters_fixtures/lethal_tie": "88804345404f3f9df517ba4b37805dfa5df14b809562a13129bf4170fcefb1ac",
    "test/meters_fixtures/modulated_multitick": "c44a46154666bac9255aa22050cfdf9e6fe2e89f13be58b1a5ec66a02f10b611",
    "test/meters_fixtures/wrapping_hours": "f8f248e333922c059abafde4c1e8bbe1c36e70fd6ebcf48d7990ac6871f66988",
    "test/model_config": "fb1aa72a06855086532015c65ad04c9ef53a0e98905b415d4ebbdc93ceadbdd7",
    "test/model_config_12meter": "8b4a4f42d99429ac547bbe37c3ddc90a3765c89e61bf2ea9dbce4b195789a207",
    "test/model_config_4meter": "d43941652b9e01163a978f796ceef2ef596628ab0d8dd24a06f340edc553c11d",
    "test/substrate_variants/boundary_wrap": "3b08003e21135ca4243237d4c179aebb033e2aad90298b1caf0833b95b4f87ce",
    "test/substrate_variants/cubic_partial": "52c11195421d780421f9da3c4f7745168cbcecb91b2f77815846fc33f2cb3073",
    "test/substrate_variants/rect": "8ad304a6684c2d6a5d2ddb159cc61b69f340cbec40927e1b97e4665cfea7af63",
    "test/terminal_goal": "b92570498e13a9ced2a8c74cd562921fd8497c77501586fafca13d28a74295a2",
    "test/token_none_distinct": "af9f32618530378fe62eb3f9adabb3ec0868e470acb5a194274b246d73a506d8",
    "test/token_set_smoke": "b15df59fc2ca78538e35913d0b4328ea19813a6b0b0618a9d21012eb5e49e7f1",
    "test/token_sums_only": "638b33cab8ef7e4b5ab89a60f7f936f97e938385df92ca99d26e9ca7f8028f00",
    "test/token_transfer_a": "cc8b4d8e7e8dd31e4a0a1b422655454191594e083495b7fcb0b0f3de0934aac1",
    "test/token_transfer_b": "00e7912ccc329023ae8ce84da37150b5f26e81a8cde6f2901ca59642f85e9495",
    "test/token_transfer_c": "86fa0012ce0ea4a0a605be78ed475599fe6ed1352aea1098a1a9eabb2603927b",
    "test/trait_roles_a": "6a777e166a295ee6e90c55a8011b350091a454f4146dae7597b26be510899260",
    "test/trait_roles_b": "e6980acb871cc80387b6df2365141c35f794ab5e01d49785226865e8c71c2c2a",
    "test/two_rooms": "b29e2ed8418c3162810aaa175f664f289e1e029c39720e00bfc0ae7bbadba7cc",
    "test/two_zones": "52fc5360d11371167086e8fb9f3840258beae15728e0c40e224841a7c8a4ddb3",
    "test/vfs_bar_access": "013ad4ec83ec9ce716ec628fb11e80137a2c401e1d00a45285446e36c064e754",
    "test/vfs_dependency_chain": "7b84bc52dc4bc46449d3adccd231eec81ff4be530e49110b5640752f86603634",
    "trial002_money_log_gdp": "ec78d3e56baf7e499678ceb43df61d578052fc2ad1d32141dc75000e0f13d050",
    "trial_k_cold": "3beaffdb2c3faeb8d2931b185a6300414b50fdb9e73c0a22a55ba2a505306cf3",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "a15fc2beb81e0fcfa3c0150bca3010f395cdf8717a4272ceded6419bcc552f6d",
    "actions_hash": "bdff5ad9005ae26e372c57b692e3d350f0f1dc458ab656f62b4c6dae72665738",
    "affordances_hash": "66f48215e4c080f4094673cce5ff1c99a676b64c8802e54f3c8813cc78380856",
    "arena_hash": "ff6026f13552406e1abecc913be6768b659b3caf3b13c6cbd1ce7cd1ddb16c8b",
    "brain_hash": "7c24cf40d46cc90625c7a2909036050e426ee69787b4f0f1632ab77a841c9f91",
    "compiled_schema_version": "59bf51da8fc24a66c8815f5a19bf58edc43595bcc0bd3300b649444687b823ac",
    "drive_hash": "c2c9e0621db6a9cd9ed531d6679da1fc22a198a4f3464acb66142f6b95c84577",
    "effects_hash": "27ccb369530059e872cb5687d1d65fb60e1061ea327c9368020eb891a5cc9c32",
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
    "resume_gate_hash": "4031c5f4688073bb881a63b7b5808ab2e1fd4cc04be32765c5e6781d9e039a1c",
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
        "declaration_schema": "7.0.0",
        "compiled_schema": "1.100",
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
