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
    "test/bac_remediation/dueling": "3ca5ca3815336fc548fc8520f8a12d2938e374c15d9fe757945b9ba8d6a55f0d",
    "test/bac_remediation/feedforward": "0d20516ffcbea31f7a0b238f42ac49005da47fd3510f17f05a5e489a77a692c1",
    "test/bac_remediation/recurrent": "e78a5c476efbb520530f0381714cbf4812b8c55a2e2fd595d2f44438b3d4f42a",
    "test/bac_remediation/token_set": "fbccb3378ea21cd4ba14322fa80c5719ce636d369d93e57f301dc669a79d74f4",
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
    "action_schema_hash": "9cadedf26a0516ae01ea81c6a386e94ae7c5afa5264cfc9e6901a937c86acf55",
    "actions_hash": "541a14e589d2c9df5479dfb94e87d01af257c0a562b15052ead8ff1b5365e638",
    "affordances_hash": "0178925e70fad7283ac72c9f72cb6277d72d80e70c4e88a0be3fffe21e96abe4",
    "arena_hash": "ba7e6e1a02ee5b5c01ecba806bbfeed5aab7221a1afb0934e22878b59fc9a81e",
    "brain_hash": "1bef23cda5b2b1790bb4bc8242805bb493c7af7b733c7be348121e072419a541",
    "candidate_hash": "345a49e6afb47a299028bc57d4bf2455893b5d326ab5d8e4d26efb6974ea83da",
    "compiled_schema_version": "0f5eec047ab02f6ce6d546fc551ddffdedb6f104d9c530d9da81bd9a7d87be52",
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
    "movement_hash": "63d3411a7e90ac60802f5f67571145d4dec0001600b23c3133278f83ca86825b",
    "observation_schema_hash": "e47c1ef4e86a3c13a8f2b8c154388a152023c6526dbb56a9b3e9fd275ae2f104",
    "pack_brain_hash": "2712668741486b7db02ee606f77d3c44b98203c39e20ef781ff15056937bc319",
    "practice_hash": "f66ba9a3839c7ce2bbe32f05d9842e4bba25e6f09dd94b507e9c176b276c4842",
    "resume_gate_hash": "7ac004033b16558cc4d4c5777b35f9f1863f60f58d0d30593ef76d037592ac87",
    "rules_hash": "408feeb8d4a9f0a7dce444a25485c0dbc95559336eaa0e5028bcff758d357dc9",
    "run_hash": "7ff76a6ac99ad9ce8b5e976abeb25a8cbd8dc6e2f9f54ecd8ee15f294513312d",
    "stratum_hash": "742d47572872cacd30f9dcbdbf1818a5cfa38561eaa4bdafccf80c4067d7931d",
    "terminals_hash": "93bde5c3c5c7070a4766392675a0185ac6ca4eba50a16c193fcac28920978384",
    "token_type_schema_hash": "7a974fdaba886ca1e5b042e92ef9d2b1c3547ae1016d5ab8ec622ac52dbdef06",
    "total_dims": "8d4f18953e74e3d47d6fe0b0fddbcd1ba30896de00c806fe710c2458a5394eb1",
    "transition_graph_hash": "48bda649c44126c8f711ff6493ab42e734f9054661c9b2675c806f40369e7ae3",
    "transport_version": "6328773828fa74c98805b598683045b6aaff3501751e32f08ae12974047412eb",
    "variable_schema_hash": "b4da06e71d77d9e39b5c375d3766310262bb4ebe42c49baee4a12aed276179cb",
    "variables_hash": "51c8cea752db272ae5a02dcfcf5f09f030964761fafb919c78a606420a2fdbb2",
    "vfs_hash": "594f892098d4b2cf57976265c309ef77cb5d279bf4f4d3c417e1cb1e9265a14a",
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
