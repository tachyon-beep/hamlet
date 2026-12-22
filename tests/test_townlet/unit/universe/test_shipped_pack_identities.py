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
    "L5_multi_agent": "a1317c6b494ebf09ac4716bba6c60f97105e1b0403a71a131a28cb237efa411b",
    "aspatial_test": "fe822a1897b30d2b090288e5f97d7751323a5828a9e233caa04584cf8e9caf73",
    "default_curriculum": "874e4e2c8656e4ed6238bab0b53271b261940481bbc1bdcf85b88de36b9d34f5",
    "reference/dispatch_a": "5c9613cdd8b21828d3ebabc0431df7ed5f2af82bf3ce6c26d233d1f254ddb631",
    "reference/dispatch_b": "05ab5bcca7f0e2105ee185cbcb7d7588ff009108c8a1433521bf3bab17082b7c",
    "reference/lunchbox": "c7e123de319418a6ea1f29184ae007debd4052ee586a5474c120b7b1cc074418",
    "reference/model_pack": "799ed868fe4aaee86671d7b0d56443aee3198627455ca6e24efe7315fea1d327",
    "reference/orbital_foundry": "a26fe234b04590620f6779661c4322eb657f0c3f0ce2e8424eec37ff7d2a2135",
    "reference/workshop": "dccc9621c0a2a66545a9ad333bd7c2506daf6fccec6f01f35f589b5882f212cd",
    "reference/zyjkl": "75cacc32c569e2d8c9dfc1697e3d7f8ecb0fa34419c3bcbda0b3647f91ed2e3d",
    "simple": "e1a0f35f523a64e4e4e94c1d7a50e3f7cf0e35e57f44db65c4bb8459faaf9215",
    "static_epistemic_access": "643ab7e43275835af0fa66d033b165d454adbce8be53e0b45847fb0e2ac0a863",
    "test/action_masking": "b4879165fd93b4e93a00720cda0b533597bcf6799f662b2aaf9b0bddf0ff6184",
    "test/action_space/aspatial": "fe822a1897b30d2b090288e5f97d7751323a5828a9e233caa04584cf8e9caf73",
    "test/action_space/continuous1d": "d78a02eaecaa13a13cb6415f41f4436ec31cda729ce5b05df3be3d1ffe4f26db",
    "test/action_space/grid2d": "b910e6d01dafabbd235b67ec7748cc230bd35fffdb7875ee76383b2308eb0d7b",
    "test/affordance_yield": "433353b58a7e6d0b4f470cf08e88d20f515a0f0c0a3d461494d55acdefdd62ed",
    "test/bac_remediation/dueling": "b6a77eee6104d8e1ce106b1d322fffbb9b0cfa8674b54032c9519e705452a834",
    "test/bac_remediation/feedforward": "a99f7f45b5cf3c642336df5dadc1b0b0d5ccd9e38aabe52865e66d5894ba370b",
    "test/bac_remediation/recurrent": "7223d8f470368f17d35b2c252a94a1fead16b20121a03987cf6d1a0f89dd76a9",
    "test/bac_remediation/token_set": "f56cc6bbf653e7f2cbaa7c961afb2e4636f451fb154c92347e819e20e7c3f042",
    "test/check_wait": "c33c4ea59c252bbf91a07f14e4c7280f96f2f089602f3a71110a2995818534be",
    "test/drive_recipes": "52a1f398d801b26fbf682f22bfd55731bc9c83ecefa5e791bfbfcb9f0c846d2d",
    "test/drive_vfs_variable": "3fa23223c993df1d3c8718e46aa480c8f3bdf5cdd92ce8f7dad288c6c621a5ad",
    "test/effect_twins": "89ef33e6d1f9d453f3456246a400426e068c81862be9c87f121ee955f365e842",
    "test/effects_smoke": "cd8c3e4dbf6a9b989de0a388ae37efb1ca69c57b17dc049b994aa00399b1fdfc",
    "test/episode_lanes": "2053086264e46f18f30b8b68dd5de46ec55f1af1370aa205f9706b86b16ba5a3",
    "test/gridnd_4d_pack": "3176a14b75c30a1de4233cedb3a000e34f677877e07fa1519361bc8bc540e620",
    "test/item_profile_rows": "ea208a209eed5db12219d9c6ce7c9533b55b27f3040c2bbbe94dbe18c1707fb2",
    "test/items_smoke": "b74dc3a4517b99cb6939afd759f6b00105c047ede38ded2546f225f7ae78bb77",
    "test/legality_trade": "2f1892aacc60cfd00c0413eef4f7b503c6ce8f041366b22a8c05278ee73e2832",
    "test/meters_fixtures/colocated_gate": "9db83e6d8c991430197442a6f2ef54ad76481c2d3475a8dcb88ee50df935f9c4",
    "test/meters_fixtures/hours_exposed": "2dc9cf78b423a9182515fbc81442d21b3097d0d09be18e4179321b32cf01b11b",
    "test/meters_fixtures/interact_cost_when": "cf12ab9269e540e075a336554393d3bf61788c20dc83ca689764c6ac12aaaaeb",
    "test/meters_fixtures/lethal_tie": "846fa60df8593519fa2b404b5934b6812ab7fb92ce297b065673f33cec769371",
    "test/meters_fixtures/modulated_multitick": "3e9840610f5c62bf8833db9cf233ba211a215eed66b84e6fdd46290590f2644e",
    "test/meters_fixtures/wrapping_hours": "6e724026476007bc27d3d84d45a964eaed8dd386e4c22b26700cde3afcc5131c",
    "test/model_config": "b7272489b49cccbf216aaa39699b26306ad7ddd9c965b8c156949cf69d381393",
    "test/model_config_12meter": "725126be4f00c79f33a27b805c1d2417bc90abe204d310b04e545d6deec62d4b",
    "test/model_config_4meter": "79c870909596afbcd1ad686116909e038a7bd3efb7ce1a138f7aa8576f54d622",
    "test/practice_counters": "5b235c55e200860ccc52b889b5c4fe8380ebac5ce4649d6fd1fe64b95cf04a1b",
    "test/substrate_variants/boundary_wrap": "80c165d7c289d92615d5ffca030a8adf55682dfc880ad22ca12aed546ae5c1e4",
    "test/substrate_variants/cubic_partial": "cbadc46b3f586c835aab79501a673b427ff8b1cebaf3765176d238c2cd766c42",
    "test/substrate_variants/rect": "9777e289202543b3cf34a3344f0eaf5cf375d281b4ea9674e308b9d0674051a2",
    "test/terminal_goal": "672456f67bd79e6f83646946f31268f896feb5df011da84f1799efb4e3ac45e3",
    "test/token_none_distinct": "dbb70565fe63936918c725655a1322b618843d0c20ec3c53542796f87910128e",
    "test/token_set_smoke": "652ba7179463e1d9e2e3b9378a411af2f787c4676b4a0bbf6ba78b4ea43eeabd",
    "test/token_sums_only": "c0f396d4955f7a588314b7d26bd7f96e3ecf27c5ea53f1535f72cf9ca65f4dd9",
    "test/token_transfer_a": "e9ac2e89a842dc329e936f1d372662cde9a644ff2c35cf35e8102c04a619947f",
    "test/token_transfer_b": "2fe44e69efbd1015af9c7af56e6782d7c99df6e588aee099af50ad0cca2b950a",
    "test/token_transfer_c": "d0fd26cd3b7e538c63be9c8992a4c2fdbfc3b5265e4ea0e5054e636fe5eacafe",
    "test/trait_roles_a": "cef5e36cb089c4c1e5cffed6fedb74bdf93995d6dd8fd76feb2683bede0b4430",
    "test/trait_roles_b": "333e488b8ac3254b6efeb1cf41cf1da8e0becdbf0e096c9db54a35fdab8114f0",
    "test/two_rooms": "0aedead0f7c63a043214ebfa9252f4b659588fee0381ee43126ecc53b5dd6163",
    "test/two_zones": "c36838439c07d31acce1d9956937d99c7c7782663ea4875c8a07fbe49f5d1e17",
    "test/vfs_bar_access": "3ede51609c8d0d201beb2908fca254e8b1da56e09f964343b14598b9b1eb2250",
    "test/vfs_dependency_chain": "c47ad2cee4cdb801aa5ff310792898aa9584252a4d6ec0609b0f775aa1e112d3",
    "trial002_money_log_gdp": "facd66ac6fe81f29b6d979d840ee6525d3cde8a9e2d6cbf7fd8d39c1d0e4deb8",
    "trial_k_cold": "bd62e61d7bb1b2e947e0a7471b96671ae482c45330da25f89760486ea4390cdb",
}

#: One digest per stamp field, over every pack and level that carries the field.
EXPECTED_STAMP_DIGESTS: dict[str, str] = {
    "action_schema_hash": "abda4b6a5adbf4e8aac665185335df704faaf8b194f9d3cfbe3ca173ba462ca7",
    "actions_hash": "8f90a9eba1589ff9457638c4cb632dec9f2a91458dac0f4c83c04562b2afcf37",
    "affordances_hash": "0178925e70fad7283ac72c9f72cb6277d72d80e70c4e88a0be3fffe21e96abe4",
    "arena_hash": "ba7e6e1a02ee5b5c01ecba806bbfeed5aab7221a1afb0934e22878b59fc9a81e",
    "brain_hash": "1bef23cda5b2b1790bb4bc8242805bb493c7af7b733c7be348121e072419a541",
    "candidate_hash": "345a49e6afb47a299028bc57d4bf2455893b5d326ab5d8e4d26efb6974ea83da",
    "compiled_schema_version": "d5378a3e9054158a1ff447815b1dd78d0dea0cd77a560531adb6aad4791d7b27",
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
    "resume_gate_hash": "16cbe9f22d5a99539d70e063d4496500416ea863c0f7ca7115317afe8ecf7b7a",
    "rules_hash": "2b8ce94d54bca496f7e7fc69848fc4d2e9d5a253391347d59af9f0c19a284ae1",
    "run_hash": "7ff76a6ac99ad9ce8b5e976abeb25a8cbd8dc6e2f9f54ecd8ee15f294513312d",
    "stratum_hash": "742d47572872cacd30f9dcbdbf1818a5cfa38561eaa4bdafccf80c4067d7931d",
    "terminals_hash": "93bde5c3c5c7070a4766392675a0185ac6ca4eba50a16c193fcac28920978384",
    "token_type_schema_hash": "7a974fdaba886ca1e5b042e92ef9d2b1c3547ae1016d5ab8ec622ac52dbdef06",
    "total_dims": "8d4f18953e74e3d47d6fe0b0fddbcd1ba30896de00c806fe710c2458a5394eb1",
    "transition_graph_hash": "7560742c7ed74d546db09d0bdd1eb3cded69ede4248bfbd7a7147b0fe406232f",
    "transport_version": "6328773828fa74c98805b598683045b6aaff3501751e32f08ae12974047412eb",
    "variable_schema_hash": "b4da06e71d77d9e39b5c375d3766310262bb4ebe42c49baee4a12aed276179cb",
    "variables_hash": "51c8cea752db272ae5a02dcfcf5f09f030964761fafb919c78a606420a2fdbb2",
    "vfs_hash": "6da7b3e90877f1d443bbc4da6cd5c075ef247acc0716290c5948d80f9a7cb592",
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
        "compiled_schema": "1.104",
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
