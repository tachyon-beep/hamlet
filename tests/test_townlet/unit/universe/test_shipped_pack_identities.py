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
    "L5_multi_agent": "3ba588d2bf5e8cd30b6cf686cb50be0900a9952f1e958198fbe7c95f4ad1c0c7",
    "aspatial_test": "98f4fbfbdf20372108b41c500911df87cdebf3c486cc65bdab038ec8e2ed9f0d",
    "default_curriculum": "8311639b45e4f48344b6f7be0ef3a6dde2dde1a12c4b3916579579af618a2e96",
    "reference/dispatch_a": "a577510adb6702d1a3d054ff9cff003c3ca9942795b1f8907e8f0e7d6c5a975c",
    "reference/dispatch_b": "01401d2f86bce11afa9fb472ce0ba187a53ca50fb50f3d53643f50f612c9e20d",
    "reference/lunchbox": "bf89563f204fc680652b5c52da94261753c618100fc441c9f73d44fee1858401",
    "reference/model_pack": "5bcc472c398f5808504b1da495e9c8500c51267a8efa25052199cbdf1910c482",
    "reference/orbital_foundry": "f27a0e744aa9e961346490beb874162a3b1ab27c5f7b2c467c2a3470b6bbae0a",
    "reference/workshop": "72cf27e8e0e85b861f3e7af03b95390637b799829ddee1646b2a48e3b45a27b8",
    "reference/zyjkl": "6e906fcaa3018823a79f15509ce153e5090351ce3265d0dde97954ace4250ee6",
    "simple": "184b1eb5c833734cc3e9fc7183d971ffb552330f7da80f10d4d5c36cda478da8",
    "static_epistemic_access": "2128effffdf973f82b44ec54241ec7e554169c199301f539d50d89357a1bfb08",
    "test/action_masking": "5ef519d245c2e4102854f4a62d6ff1ae3d325d8b34d6931371d110f7bf6d603e",
    "test/action_space/aspatial": "98f4fbfbdf20372108b41c500911df87cdebf3c486cc65bdab038ec8e2ed9f0d",
    "test/action_space/continuous1d": "b04b97a7df7d1f4eb4f5508777ef30fbba3832debd318e2e34c933de8e74ba5e",
    "test/action_space/grid2d": "a52d04f2d122b852ceb164b96b3de1a17e9aead641a17d8c5f550c2c78aa102b",
    "test/affordance_yield": "6372c9f0f0722d3ad797b59609d60a086e0c87c32e1f28750c215a4eb3cbbe33",
    "test/bac_remediation/dueling": "560656c64d40126562f9059df9816b0895cd84acc2acc14f5186e5d60612ac7d",
    "test/bac_remediation/feedforward": "7e41dcde7bd5d73defef422073b6fab08898089f1d375f059f3b21fc715818d3",
    "test/bac_remediation/recurrent": "83c3dd7e04c50829cf7e33d98071a6c0150fda8dcd3b2f0dc83b406fcf97e81d",
    "test/bac_remediation/token_set": "593827cef114fdbd305b515c94d6caafd2891aa1d199c74ec5f80bd3fc0dd13d",
    "test/check_wait": "ff6d5fbdbf5767bfd90bff0a7d32db3bb77cfbfbd46b70ec5407c031e979e4c3",
    "test/drive_recipes": "854d6466f624bc5b1d77b17b043de2165b7898c02bc969dddb368450954a0d37",
    "test/drive_vfs_variable": "6e4bcbe3b3866e210beffa0c88b236f0eb456c821cf4aede026736e189c5a28c",
    "test/effect_twins": "76ff05132456fc40f9db2c0ab73598c16d0b7ec8ede384468f7505bd8cce6b6e",
    "test/effects_smoke": "3e095d6d7afeb8bb192e2d0eacb0f844942ac8bafc6d2b6f27f34d1ffb560b83",
    "test/episode_lanes": "8151eb0d3f2fd9bf49748814e6161a4f1654bf1062acf3aba2e03a0d46aa06f2",
    "test/gridnd_4d_pack": "d5a868c6cacd98b8449d3eb90e1282fea641d64ddb969691b0c8a52f6d944774",
    "test/item_profile_rows": "9a4891ec0800e328177872e9b67f3d6d682f32364dba8f2343f1e706e8fb76ff",
    "test/items_smoke": "4d1aba20c9de5c51761bcafa0c8870f518c499c795fc071761dfa026d86b40d0",
    "test/legality_trade": "4e976643788ffb785f04566c505ade2df97e365f25d4c43254fcd2618fa3c1b6",
    "test/meters_fixtures/colocated_gate": "0c7f21c62e9acdcd1eb0a3aa934b679853ffbdda524a8308d1acb4360e7436ca",
    "test/meters_fixtures/hours_exposed": "6670d96fb75e29fc046db562456e14b252c7721dfcc7097a169eb3f19bba8083",
    "test/meters_fixtures/interact_cost_when": "b2acbf48197486ea90b2c9e9fc286b6c3d26dae14f9d781b2b09725509c7fd0b",
    "test/meters_fixtures/lethal_tie": "5e2193d15437b2cd36bb5a34185bc3b5fcb60c21b739c253e25016eebe879780",
    "test/meters_fixtures/modulated_multitick": "7aa48ea6095a8c31d1a6798717be6725aece93685551f99178f2c55444468b9b",
    "test/meters_fixtures/wrapping_hours": "586ba8e091846014ecf3e8793568534bacc8d0f2aa6d765612459d0d6628db85",
    "test/model_config": "9ad65e4335369dbad4363e98e685d3a55d29172f249d7b8e1487985a723cf50d",
    "test/model_config_12meter": "2b800bdea91fd85192647deb1bb2d395139519aa1ece9a0adb4e6a63239bc5d4",
    "test/model_config_4meter": "62b85886d9abd2e1e093f32521c1e368c0f2acfa13d43d4a7befd0caceb64dff",
    "test/practice_counters": "8024d23a3b5376f1cea3fa0b0c75a18f3a2b4a333c6b4db32c166d0ca4cbff40",
    "test/substrate_variants/boundary_wrap": "1479f46e20d3605014f825fdf55fb8306346375edf8187ca8c379a999deddb1f",
    "test/substrate_variants/cubic_partial": "9a64beeeff53d937d61a7ecc97ec77b8fb4a7339f26e40351a49a27d4b12e68b",
    "test/substrate_variants/rect": "f70210dc6a6be5dd583871f76b658c37cb3f3e322feb8240a7cfcea9a76fffed",
    "test/terminal_goal": "5a955877273363c26014ac6f0d97e4c94a706609707f9fa6d9602e3ae0130235",
    "test/token_none_distinct": "a288da792e6fba935609c52ebbb7f0a3eaa7f816227b67754bf6fc7e1a55c458",
    "test/token_set_smoke": "f3450d72b90038c67bf548c8de00427918872c088973fb2c7510f9fb56df4071",
    "test/token_sums_only": "f484e25f2e1f0d0729664f090763d99e174f34640048d0ca788190d7869348f5",
    "test/token_transfer_a": "56033c8a26809274f9286778056aaf019041d37c1174a747417e515611138418",
    "test/token_transfer_b": "3a442973edeced0a345fb4a4f7ba315f8fd102d8e54b90f3f02e5ea93bbbd7f6",
    "test/token_transfer_c": "1077c428b48e6dd282207afaf576d0e35f599190ac568e810928edfed94d7a0b",
    "test/trait_roles_a": "5570237566e41c17be34bf91d86aa4dcea4f77a5f6a79e5fa0ff7ea2a4af8a25",
    "test/trait_roles_b": "360d9b25bd7e4d7bfed0dd4764dddb3999dd893172a19dadd9d403941c16d7c1",
    "test/two_rooms": "0cd16c5b97e8857fcc0578325578d8a4a75b8678cf041a35cd7a8ea55aaad06b",
    "test/two_zones": "b59dc389c77ce04fa43d13e50525458484cef6773e65847d3a8a0c1f991dc462",
    "test/vfs_bar_access": "a2536ff13fc80d94b3607edc875ddb98151ad5d17a75c4dd8e3ef1e356fe1963",
    "test/vfs_dependency_chain": "8673d2b157f995285f49f67334051e19583f35532ce2e503ab131392400a6a4c",
    "trial002_money_log_gdp": "b072a82520dbbb1f516831fef79d37d6e6b5bdc7c99ba35e9c69823bbe71f997",
    "trial_k_cold": "1f78869090a2961b2218926bc5eadb5bbbc1bd6b6d1b2511b50ca1d55705fb42",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "abda4b6a5adbf4e8aac665185335df704faaf8b194f9d3cfbe3ca173ba462ca7",
    "actions_hash": "8f90a9eba1589ff9457638c4cb632dec9f2a91458dac0f4c83c04562b2afcf37",
    "affordances_hash": "0178925e70fad7283ac72c9f72cb6277d72d80e70c4e88a0be3fffe21e96abe4",
    "arena_hash": "ba7e6e1a02ee5b5c01ecba806bbfeed5aab7221a1afb0934e22878b59fc9a81e",
    "brain_hash": "1bef23cda5b2b1790bb4bc8242805bb493c7af7b733c7be348121e072419a541",
    "candidate_hash": "345a49e6afb47a299028bc57d4bf2455893b5d326ab5d8e4d26efb6974ea83da",
    "compiled_schema_version": "674c6866e88fff2e3d3f80624a4c750c2d923efecae0efe134fa773dd6ddba7b",
    "drive_hash": "698820030f14d7475c29d454eb95d00001fa7056d58ef6cf8d77f693d4dffb1b",
    "effects_hash": "b9230ed3ce420ca7180f8d643ebf7ed08ad81c9fa86e13e6d1713ec930397c35",
    "encoding_version": "3b42feca2839cb55fe47c1fe8d416f17fc2a516afe2ac37c67a21880992db054",
    "evaluation_hash": "0d87db1c278e7ed2b3eb07d00f43cfcdaa889b3b55a33d146077b4d01e6eda7b",
    "evaluation_worlds_hash": "a182ce5b285a88726c9b80bbda07383506edd2ca806987f8bb757b8d96f89549",
    "experiment_hash": "91688bbb6cce381076322236ef50a3ad656e06ce7d6b5b0f5e04c12d90f7da0d",
    "groups_hash": "e4fb54493646d6d32d51d65cea9a5644c53665808e3a2610acbd573850096c20",
    "items_appearance_hash": "d39714d207244ab2abbca83f72d9e093202e49f4e00e23923e9e518a16352d0f",
    "items_hash": "c01786770741791c0d6fd9d988233593a37b73e22513c1030171626b4ec5139a",
    "layout_hash": "9ed5e26fefd4e9d96c69632dfd099084a944e16977b1b7217bd49c1cd0867407",
    "learner_hash": "e1f2dd8881b8e8717613e2d93c6f7c6d3096b85e1e7505ef1c538869d7558e6a",
    "level_hash": "6b1f0a6f73f5c491932f97994e94596421b06af33976e292d91a04a85e703d28",
    "measures_hash": "d559a1eb8e32878f34ecd55060b45f89e0149f9372bc26aaf9047cff3000b7b4",
    "observation_schema_hash": "e47c1ef4e86a3c13a8f2b8c154388a152023c6526dbb56a9b3e9fd275ae2f104",
    "pack_brain_hash": "2712668741486b7db02ee606f77d3c44b98203c39e20ef781ff15056937bc319",
    "practice_hash": "f66ba9a3839c7ce2bbe32f05d9842e4bba25e6f09dd94b507e9c176b276c4842",
    "resume_gate_hash": "6da369d3bf6996ae6149b1bb827dd9825e50a92866edb57fd7209061d963ca70",
    "rules_hash": "2b8ce94d54bca496f7e7fc69848fc4d2e9d5a253391347d59af9f0c19a284ae1",
    "run_hash": "7ff76a6ac99ad9ce8b5e976abeb25a8cbd8dc6e2f9f54ecd8ee15f294513312d",
    "stratum_hash": "742d47572872cacd30f9dcbdbf1818a5cfa38561eaa4bdafccf80c4067d7931d",
    "terminals_hash": "93bde5c3c5c7070a4766392675a0185ac6ca4eba50a16c193fcac28920978384",
    "token_type_schema_hash": "7a974fdaba886ca1e5b042e92ef9d2b1c3547ae1016d5ab8ec622ac52dbdef06",
    "total_dims": "8d4f18953e74e3d47d6fe0b0fddbcd1ba30896de00c806fe710c2458a5394eb1",
    "transition_graph_hash": "18310eb9726e3427ad851bd722b7683775d54d53acb8176acd3c2a8c6d6a6f14",
    "transport_version": "6328773828fa74c98805b598683045b6aaff3501751e32f08ae12974047412eb",
    "variable_schema_hash": "b4da06e71d77d9e39b5c375d3766310262bb4ebe42c49baee4a12aed276179cb",
    "variables_hash": "51c8cea752db272ae5a02dcfcf5f09f030964761fafb919c78a606420a2fdbb2",
    "vfs_hash": "056149e15166960ff2a17a6331f95b396f3a0d34c6cc3152378e47045e513f30",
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
        "compiled_schema": "1.102",
        "checkpoint_format": 41,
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
