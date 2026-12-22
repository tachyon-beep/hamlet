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
    "L5_multi_agent": "163766a1e9bb67de780a7a6f5dc4f40f18f4be85b245f5ddc65f426f14c96919",
    "aspatial_test": "043241dc6b48a96bf8a7932a286892e366272aa643a0814b8308deefffbc9f3a",
    "default_curriculum": "34d5a957cfdceafe20ef57ae882d119c2e6ff7358ac6784c0bda3213ab68ae34",
    "reference/dispatch_a": "fcf19de1b35b1a160adee0500405512f7b2f8994e5f2f58dfd6aaaf2d88f87ea",
    "reference/dispatch_b": "04835bd47303fa4b990c0395ee0a968b13b731ebfc2fd6081501a61fb9b1ef1a",
    "reference/lunchbox": "0414d1f218f081799cf3a1b5830eefb3290f79aca872c3346a24e27290f30288",
    "reference/model_pack": "2fae94f01b4b9affdf326adfe355fba01b80bbddc8aec106c2354be4f39391f7",
    "reference/orbital_foundry": "de500a6c699c08535a415dd7ddbc282b8836ae264030d8b899bc63475a89fa72",
    "reference/workshop": "007fe2d45824e3bc3773f2a53a069f21d6bc8ce91945db4080a1d9120490c301",
    "reference/zyjkl": "39c52940d87527085e24108b43f1a5f6065acb484ef003e44888efe8d58d82df",
    "simple": "38abb58e96c60ef114d21c9d0c1be9f60401b683ced59a13ed87d37befe0425c",
    "static_epistemic_access": "512f2717340b088adcb948f0ab7da1581dd71270df42fbd42e6bc89866345525",
    "test/action_masking": "a4c1024c0496931eaccaa8c570b0ce7dc9a15728b17e0194ee0de73594460e45",
    "test/action_space/aspatial": "043241dc6b48a96bf8a7932a286892e366272aa643a0814b8308deefffbc9f3a",
    "test/action_space/continuous1d": "6384911b87df5992141a042608de64d023d0005032912b602952046476dddb89",
    "test/action_space/grid2d": "29a100386bcdc77ae9e5f5e5b73e3492bb86a8328bfc5cd4741e2b451f14118b",
    "test/affordance_yield": "3815889b845d18206db79ae09c11d67436d6dc4e8a37898983c010fc61740c9e",
    "test/bac_remediation/dueling": "63eb78e07c2b7779c4e8f474de6458169dfcecaeef3bba8b5880a5f1d6917459",
    "test/bac_remediation/feedforward": "4b2e7961188f4c984b538e284da629c9811a8a25a7af161f386c0715fad0e96f",
    "test/bac_remediation/recurrent": "f4a07d5e8b0036598cedc1d2afc4754aed36b179db81220253ebf7287a9aa398",
    "test/bac_remediation/token_set": "029ba7d120bc9b3c4eb2a692c57f6799f4f2fb7261a985b34fc62a86a79e20eb",
    "test/check_wait": "e1a4f32b4be8104ef2d7187db15f36d521bdbae6590bf14479972aeeb9ccde25",
    "test/drive_recipes": "0038746a1a6ba75027a2757dda5340e165ded1ab9daa0d41889e5477ce5bcb04",
    "test/drive_vfs_variable": "57ef4124b26233f987bb69f248c90fff5d340ae2d3e8eb1e8341ca2703f765f6",
    "test/effect_twins": "365508fa3ab57904c7d1c8cdb47ee508f9c77464a784e2afa5eb8c8ac6772ffd",
    "test/effects_smoke": "caa967886c1a39f7b33aef9da4bb61bcdd783143dcdda0f240cebfaf312cf50f",
    "test/episode_lanes": "0c74ea66aa332081fe4ca3607dc8c0bf3e8716a59b7adb2c101f5e0dbcd839b3",
    "test/gridnd_4d_pack": "5ff42dcb6be6e76f11fce83b44320fa6455a378db16ed38e372135b8f25e1399",
    "test/item_profile_rows": "8b3040af93b671b814f43f7b499b9e33fd260010cdf1f6747c04fd88b1088894",
    "test/items_smoke": "1142cc3dbb17472be6bf95dd7c5b72e2b46168f385f59f4849adcdad3857d97e",
    "test/legality_trade": "71894aa6688c83568c0fafa9d95c71aea200f78655472c3ef3030aa6ddcbbf5b",
    "test/meters_fixtures/colocated_gate": "357ca16688e1a3c9b40c2902048e94a04ebc76637c5817f01b30b9d2e16a8d2c",
    "test/meters_fixtures/hours_exposed": "c031b7a196b2de948e37a1d9f61abfb0fafb7f418b256af08f5b1b312c96a0f0",
    "test/meters_fixtures/interact_cost_when": "9dc1118b186285f9be4e7829fc447abfab678cc55edd03d5e031717da5950c5b",
    "test/meters_fixtures/lethal_tie": "66c96e001bd364b4e11159c3560ad75ecf004d36a4712e56d2c1bbd3ab580dfd",
    "test/meters_fixtures/modulated_multitick": "cd68f50770b9d63e848fcfb91f6b23ef8f4e8179881f2dd88998cdfe5a94921e",
    "test/meters_fixtures/wrapping_hours": "ccc8a9ce21f0d6c157179f232e16a99a523727a26501dd78a2afcdbfc94c2a89",
    "test/model_config": "124727a9d1a6d71b58ff6635fa06801585581f3c4d622d5b5fb2e8de14185289",
    "test/model_config_12meter": "8983e8ec820499487c47f69b95acb6f61643efc9379e433488739f886115296f",
    "test/model_config_4meter": "4f3ee5bd38c98bfbef89d006431cdfebc74988e7a66e6d4010adc955d2b8c6d3",
    "test/practice_counters": "9bdce65179f9e47b4c80a0a48b3cda041f1695e5c9a964980aab9e4150af291b",
    "test/substrate_variants/boundary_wrap": "1310376143ea9d8e3d9cde5313e76aca3acea82283916045b416e3ce8f5a83bc",
    "test/substrate_variants/cubic_partial": "cef3a57f5c579276b475d8f26a07215c00254d0d82e0af9b36a22fa5c6abf047",
    "test/substrate_variants/rect": "0a21ddbf786e65da090f8ba2cf9522af584554507ab4a153b2a32581351a3473",
    "test/terminal_goal": "a89c2de6f37f60d2e22bb8dbfe31c88cdd36117911c244f52aeb4cea7cc75e21",
    "test/token_none_distinct": "ea3a0d6545175187167f27e1308cfb73f2ee73f140817bd71aec51bc82cfcf5e",
    "test/token_set_smoke": "ab7a0b5cd6fa0003aed906e9013d3fcf17d1c4dfe3757e8ff46ce4de9f675488",
    "test/token_sums_only": "b6e27d5cfb44a7d4d9fd84eddeb97b8a4f6f73da8e07b91b8bf9eac631c43197",
    "test/token_transfer_a": "168b46a238ed81c54894c7987fd414acf1f720a9a9d2d3683de103c273d8d31b",
    "test/token_transfer_b": "fcedb63bdc023368f30d1021449d30f3b42e660fae67e37072d88c19e53cb793",
    "test/token_transfer_c": "fd37061cffaf54f75280daa4ce465d2a0d5c3ce9bb7143a0a67943f7574f975b",
    "test/trait_roles_a": "8a79e5feb97f6a9fc288d49689f2e32633a7d87a527a83cc8a79be894f1c27bd",
    "test/trait_roles_b": "18c7ddf5358b8c95a116a9031e7b993fa4d6b6abdd575ee553797991ac592164",
    "test/two_rooms": "c74f6ba25b92d61af65e5f64dbaef77126b0acde83f98a81d00ede54f1fdc875",
    "test/two_zones": "07f707b1d7bdeecff88164686f4a7a16bfe59c1feb5231e6370d562723342bf3",
    "test/vfs_bar_access": "9da937391c2b7a77453835512894c74c30e8cc277f2e80697267a68545e44ad7",
    "test/vfs_dependency_chain": "94cddfd6ba5618b59ff54fa1988fd33dc1ab9bd2672e9cbc52a77920d2ce6364",
    "trial002_money_log_gdp": "fab5a422c705d9aa7d2b127f5412c79dfe8d242430932eb4bf4861513ceb2aae",
    "trial_k_cold": "e10b067f16ec8a308f1027651dc31e4ffc1c523ebcd69abd64fa78c0305d7d59",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "abda4b6a5adbf4e8aac665185335df704faaf8b194f9d3cfbe3ca173ba462ca7",
    "actions_hash": "8f90a9eba1589ff9457638c4cb632dec9f2a91458dac0f4c83c04562b2afcf37",
    "affordances_hash": "0178925e70fad7283ac72c9f72cb6277d72d80e70c4e88a0be3fffe21e96abe4",
    "arena_hash": "ba7e6e1a02ee5b5c01ecba806bbfeed5aab7221a1afb0934e22878b59fc9a81e",
    "brain_hash": "1bef23cda5b2b1790bb4bc8242805bb493c7af7b733c7be348121e072419a541",
    "candidate_hash": "345a49e6afb47a299028bc57d4bf2455893b5d326ab5d8e4d26efb6974ea83da",
    "compiled_schema_version": "c6f87f4bec911bb51b84f48c9c21e74dbcf56bf9108a884c803b83b4c00c2eed",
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
        "compiled_schema": "1.103",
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
