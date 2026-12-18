"""Every stamped identity of every shipped pack, pinned.

A change that is meant to preserve identity must leave this file alone. A change that is meant to
move identity updates the digests of exactly the packs it moves and says why in its commit.

One digest per pack covers, for the pack and each of its levels: every ``*_hash`` field of the
compiled artifact (the family hashes, the token, action, variable and observation hashes and
``vfs_hash``), the pack's content hash, the resume gate, the compiled schema version, the token
spec's encoding and transport versions, and the observation width. Fields that record when,
where and by which source bytes a pack was compiled are provenance and are left out.

The digests were recorded at the commit before the group table was introduced, by running
``pack_digests`` on that tree.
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
    "L5_multi_agent": "8b013523a6a6685d86d4bfccccebb4c74866c7140485fc433e9b9a810627ef8f",
    "aspatial_test": "2272cbc1dbd4906a13ae3f449464e393ca9c2a0658a441bbfdc114e2ae1affe0",
    "default_curriculum": "a0357e4e2738f404d082f61d22b74673e7ce70bf2001a30e9e6b27f41a630ce5",
    "reference/dispatch_a": "9a99b1c9b88c0f6b636b5fb30e60af1733e8f8c6d459d954681f0f6581ce14ef",
    "reference/dispatch_b": "e3104b286de6cc665383e976560500cadf6ae62f2b952b573c42dcfbd7b22e96",
    "reference/lunchbox": "970ff95f3000ca69be77ee43102fdc7e63f63814d48e868e4a9d572f0dd714fb",
    "reference/model_pack": "02f892aa4c82806646a02c227aad72758ef4cf40f9b77b4db8b470e56bf84db5",
    "reference/orbital_foundry": "39cb8b605052200a2360760cb929691be719d844a3b643a2bcbca738a6d049ad",
    "reference/workshop": "fe3a0418234688f9aeb8df2edf5ebc49e593676b731a8b5e238c49d8a754bc97",
    "reference/zyjkl": "d9319644abe0838bb404c31f9a6f59be965066873ab749c4ecb4ecd5cce3359e",
    "simple": "d8143b49529188ea6b637bdd9d1a325d1127619e18fc4ca21fd1726b93d4f3d9",
    "static_epistemic_access": "ca99db28685f97e3a9795aafac875fe9e3e3156b8723e38dbdbb6a8e4b3a4a2a",
    "test/action_masking": "c12d15af31646166f52bc6718914d31603b5b2ca1472e4e8649b80f71f94032f",
    "test/action_space/aspatial": "038d2d9083dfc8cf23c8f377628434fdb97ac9c4f281e3c1bb91ceaa098091b1",
    "test/action_space/continuous1d": "7bb0f5e0e26cd77c1cc9bf0b887748e46423f4de41aea7924217b2889f61bbc0",
    "test/action_space/grid2d": "691b2ea0139790aa32f0d1a6cba0b95bf7581190300c2903572cfcd44f157027",
    "test/affordance_yield": "1bdb03504dc573078861f06f59d41b440d5e88f93c70a555668682505992ea99",
    "test/bac_remediation/dueling": "80bf21eaeb07ffc96763f6eaf67d00c2314e314c5af92937b0782090b85b084e",
    "test/bac_remediation/feedforward": "6f47c6f32d6e79e141f74441de16157f0331c29eb7c26af3f1117c77dc106e18",
    "test/bac_remediation/recurrent": "fdd70560aa0474be6e7950175af6c47593e57ebea38368df8af1de028ed8cd35",
    "test/bac_remediation/token_set": "06ef19356ac389992e256aa9b9b273bbf3b7b8744078820e201ad606afbeb74d",
    "test/check_wait": "794f121a0b7c08f7c25d908c90d10df98be9414ac671afdfd5f91ec43488fb8a",
    "test/drive_recipes": "83dbacba20cb3863ee9387e9def17e71b8ff21db89294ecd3db2d67031f875a2",
    "test/drive_vfs_variable": "cc12bec4865a51961abd7e8a1e758507d019b307ff68f9d5f61632e8e9ce685a",
    "test/effect_twins": "7b94918c8ec263df55d5560075cd8be0a1f1ac6605f67f564ac55b5042089871",
    "test/effects_smoke": "56360784a93b0166fb4d8fbe3a6530d8910544b1124deb08c7c0f58187df4bcd",
    "test/episode_lanes": "ea005312176cfb47820fcd738323a9e28be62e441edc818d737e6433493bd0a5",
    "test/gridnd_4d_pack": "0b7a4f65e78c62be04dca39a7cac74b60c35498794491a9dd97df4784818d7ef",
    "test/item_profile_rows": "65fabcc26b25dfe70ac2535618b9ea3d5bdd95c9a0d4227a919fad8631adc76e",
    "test/items_smoke": "56c4e0a76df116b43547004a7230f17b011f546a9ace9adde2531f20e8eea448",
    "test/legality_trade": "a156f01785a4a5223e7f1720d1ef24d473e02f3f2637621263f094f9f2f4bdbb",
    "test/meters_fixtures/colocated_gate": "85b1051f0b858dfbaa3b9a0a7cc9cb177d5ef56f179ebb12ce0120800299fb83",
    "test/meters_fixtures/hours_exposed": "1ecd6cb36b10e401676e2c1c2e3c879a165a971d023e7e625997bab7d0d7e05c",
    "test/meters_fixtures/interact_cost_when": "aac5ac080dd831df2c3e75f4e420e738b49311638f8dcf3d72bb6ec5a8a243fb",
    "test/meters_fixtures/lethal_tie": "96368be520140abb2421cffb3ffb590d35a3e5c408614f6ad07fd718d35e8c3d",
    "test/meters_fixtures/modulated_multitick": "1f0ce42973b0925ca4a94991c37af075665311ee0891b885a5432baa28df78aa",
    "test/meters_fixtures/wrapping_hours": "20b33297b27e1250f1f47864b33b479c75fdd6cedebf810f7377886db6399a24",
    "test/model_config": "8c4796358ef8c5a8d345de93e6e0212db743bcbf8413a394c0c9e49f0497d36e",
    "test/model_config_12meter": "f34be4a363ef0b7c7efa03524885d431f70160eb62d83d86612f4e5533121f7a",
    "test/model_config_4meter": "75d824c8e1103fb22889cfd9bd7de609888227fcd9a12b454d6310a173a79589",
    "test/substrate_variants/boundary_wrap": "a40c5b0bb385347d0375decfbf032358f62a0f30ba0ece4e4b38ecddf09900ab",
    "test/substrate_variants/cubic_partial": "005c7e75731707ed9e6b8eeecb8868462774ab787b8fa797c917a70db7f135ea",
    "test/substrate_variants/rect": "e757be858700257961bec770b11d63f19e47d48401ec7fe24349e85e14b7338b",
    "test/terminal_goal": "eaa305945baeb7302249acc21d341ac11949e118a8a48bdab73a4efd7ff6f17e",
    "test/token_none_distinct": "e7a69d82f183a2ca654c38bbe7a8d5969e6fb60791ee79b6d20207735cc4063f",
    "test/token_set_smoke": "da2060f123a4438b7270f58f3a802ad69a224015fab3269a96c0f4f6ec97ffd1",
    "test/token_sums_only": "8be54936b4bfb205a6e21d69c15728176b72b38b81a52d27eae31174e374116c",
    "test/token_transfer_a": "d9e61480ee2159c6fa3f1b8d4c2f0ba07da60bb306ac29c497033eaaaea935c9",
    "test/token_transfer_b": "b3af4eee7d0a03b6dfd4243911374debd7c062548394996f2bdb6cf535805535",
    "test/token_transfer_c": "b10106b345cef3f1a09b7783a7ec6eb1f5378ac2cc7aab4e225922ae83a7ad39",
    "test/trait_roles_a": "b8afd2604e4fe86718b3d33b1e2c38a6105eb33402d10a076ddd7a4830ebe1eb",
    "test/trait_roles_b": "de1a81e9ae9a82d2154d51e7a8a1d15c08c5059edbb4e04832f7ba32e4cea772",
    "test/two_rooms": "379dbc98c2192bd0421a06f80c9160dc7005820db1a1b5e7d2df704cbbd47ec4",
    "test/two_zones": "51257bf461e9f1c208d44afaa325d1ca1f13abcdf192007290c93d04a32938e3",
    "test/vfs_bar_access": "4ae7cf206e5b420444ead0c09928b75e7fcec438803ad65cf633bb777de94a50",
    "test/vfs_dependency_chain": "8f9d27bfac8b009e466a33eeb3c322220bba71cdc08d8eefa45b87005ee7e6ce",
    "trial002_money_log_gdp": "2200fda48c99a318b086310c232110020c86e5d33a09a407c0db6b0c3b59f102",
    "trial_k_cold": "2ad5d6cd35a5bf2444c876b3f76f6cd1fee8471a19b8ad42c22e2c3a4e35573e",
}


def _stamps(payload: Any, path: str) -> dict[str, Any]:
    """Every stamped field of a serialized artifact, by its path."""
    found: dict[str, Any] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            where = f"{path}/{key}"
            if isinstance(value, dict | list):
                found.update(_stamps(value, where))
            elif key.endswith("_hash") or key in _STAMPED_VERSIONS:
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


def pack_digests() -> dict[str, str]:
    """One digest of the stamped identities per shipped pack that compiles."""
    digests: dict[str, str] = {}
    for pack in iter_config_dirs(CONFIGS_ROOT):
        if pack.name in EXPECTED_FAIL_DIRS:
            continue
        universe = UniverseCompiler().compile(pack, use_cache=False, write_cache=False)
        stamps = stamped_identities(universe)
        digests[pack.relative_to(CONFIGS_ROOT).as_posix()] = hashlib.sha256(json.dumps(stamps, sort_keys=True).encode()).hexdigest()
    return digests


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


def test_the_stamp_walk_reads_every_hash_and_no_provenance() -> None:
    universe = UniverseCompiler().compile(CONFIGS_ROOT / "test" / "items_smoke", use_cache=False, write_cache=False)
    stamps = stamped_identities(universe)
    level = "/all_levels/L0_smoke"
    for field in ("layout_hash", "observation_schema_hash", "token_type_schema_hash", "vfs_hash", "variable_schema_hash", "brain_hash"):
        assert f"{level}/{field}" in stamps
    for field in ("items_hash", "variables_hash", "environment_hash", "compiled_schema_version", "metadata/config_hash"):
        assert f"/{field}" in stamps
    assert stamps[f"{level}/total_dims"] == 487
    assert not [path for path in stamps if path.startswith("/metadata/") and path != "/metadata/config_hash"]


def test_every_shipped_pack_keeps_its_stamped_identities() -> None:
    digests = pack_digests()
    assert sorted(digests) == sorted(EXPECTED_PACK_DIGESTS), "the set of shipped packs that compile changed"
    moved = {pack: digest for pack, digest in digests.items() if digest != EXPECTED_PACK_DIGESTS[pack]}
    assert not moved, (
        f"{len(moved)} of {len(digests)} shipped packs changed a stamped identity. If that is intended, record the new "
        "digests and say what moved and why:\n" + "\n".join(f'    "{pack}": "{digest}",' for pack, digest in sorted(moved.items()))
    )
