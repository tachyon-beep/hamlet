"""Level arenas are complete, independently instantiated resume declarations."""

import shutil
from pathlib import Path

import pytest
import torch
import yaml

from tests.test_townlet._fixtures.declaration_docs import geometry_only_arena
from tests.test_townlet.helpers.manual_episode import create_world_environment
from townlet.substrate.factory import SubstrateFactory
from townlet.training.checkpoint_utils import CHECKPOINT_FORMAT_VERSION, assert_checkpoint_identity, attach_universe_metadata
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.errors import CompilationError

CONFIGS = Path(__file__).resolve().parents[3] / "configs"
LEVEL = "L0_simple"


def _copy(tmp_path: Path, pack: str) -> Path:
    return shutil.copytree(CONFIGS / pack, tmp_path / pack, ignore=shutil.ignore_patterns(".compiled"))


def _resize_arena(pack: Path, level: str, *axes: tuple[int, str]) -> Path:
    path = pack / "levels" / level / "arena.yaml"
    document = yaml.safe_load(path.read_text())
    document["arena"]["axes"] = [{"size": size, "boundary": boundary} for size, boundary in axes]
    path.write_text(yaml.safe_dump(document))
    return path


def _compile(pack: Path) -> CompiledUniverse:
    return UniverseCompiler().compile(pack, use_cache=False)


def test_wrong_axis_count_is_refused_at_arena(tmp_path: Path) -> None:
    pack = _copy(tmp_path, "simple")
    path = _resize_arena(pack, LEVEL, (8, "clamp"))
    with pytest.raises(CompilationError, match=r"arena\.yaml[^\n]*2 axes") as exc:
        _compile(pack)
    assert any(issue.location and str(path) in issue.location for issue in exc.value.issues)


def test_aspatial_arena_is_refused(tmp_path: Path) -> None:
    pack = _copy(tmp_path, "aspatial_test")
    arena = geometry_only_arena(axes=[{"size": 8, "boundary": "clamp"}] * 2)
    (pack / "levels/L0/arena.yaml").write_text(yaml.safe_dump(arena.model_dump(mode="json")))
    with pytest.raises(CompilationError, match=r"ARENA_INVALID[^\n]*arena\.yaml[^\n]*aspatial"):
        _compile(pack)


def test_spatial_level_requires_arena(tmp_path: Path) -> None:
    pack = _copy(tmp_path, "simple")
    (pack / "levels" / LEVEL / "arena.yaml").unlink(missing_ok=True)
    with pytest.raises(CompilationError, match=r"(?i)arena[^\n]*required|required[^\n]*arena"):
        _compile(pack)


def test_levels_own_distinct_substrates_and_per_axis_boundaries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pack = _copy(tmp_path, "default_curriculum")
    first, second = "L0_0_minimal", "L0_5_dual_resource"
    _resize_arena(pack, first, (10, "wrap"), (8, "clamp"))
    _resize_arena(pack, second, (12, "clamp"), (8, "clamp"))
    build = SubstrateFactory.build
    instances = []

    def counted_build(config, arena):
        instance = build(config, arena)
        instances.append(instance)
        return instance

    monkeypatch.setattr(SubstrateFactory, "build", staticmethod(counted_build))
    compiled = _compile(pack)
    assert len(instances) == len(compiled.all_levels)
    assert len({id(instance) for instance in instances}) == len(instances)
    for level in compiled.all_levels.values():
        assert all(level.substrate is not instance for instance in instances)
        assert any(vars(level.substrate) == vars(instance) for instance in instances)
    restored = CompiledUniverse.from_dict(compiled.to_dict())
    assert len(instances) == 2 * len(compiled.all_levels)
    for universe in (compiled, restored):
        one, two = universe.get_level(first), universe.get_level(second)
        assert one.substrate is not two.substrate
        assert one.substrate.get_capacity() == 80
        assert two.substrate.get_capacity() == 96
        assert one.arena_hash != two.arena_hash
        for left, right in zip(one.runtime_action_space.actions, two.runtime_action_space.actions, strict=True):
            assert (left.id, left.name, left.delta) == (right.id, right.name, right.delta)
        env = create_world_environment(universe, level=second, worlds=("arena-world",), device="cpu")
        assert env.substrate is env.level.substrate
        assert env.substrate is not two.substrate
        assert vars(env.substrate) == vars(two.substrate)
        assert env.metadata.grid_cells == 96
        pos, delta = torch.tensor([[9, 7]]), torch.tensor([[1, 1]])
        assert one.substrate.apply_movement(pos, delta).tolist() == [[0, 7]]
        assert two.substrate.apply_movement(pos, delta).tolist() == [[10, 7]]
        origin = torch.tensor([[0, 0]])
        assert one.substrate.compute_distance(origin, pos).item() == 8
        assert one.substrate.visible(origin, torch.tensor([[9, 0], [0, 7]]), vision_range=0.1).tolist() == [[True, False]]
        torch.testing.assert_close(one.substrate.egocentric_delta(origin, pos), torch.tensor([[[-1 / 9, 1.0]]]))
        mask = torch.ones(1, 3, dtype=torch.bool)
        one.substrate.mask_blocked_moves(mask, pos, torch.tensor([[1, 0], [0, 1], [1, 1]]))
        assert mask.tolist() == [[True, False, False]]
    assert len(instances) == 2 * len(compiled.all_levels)


def test_arena_change_refuses_resume_on_arena_hash(tmp_path: Path) -> None:
    pack = _copy(tmp_path, "simple")
    base = _compile(pack)
    checkpoint = {"version": CHECKPOINT_FORMAT_VERSION}
    attach_universe_metadata(checkpoint, base, LEVEL)
    assert assert_checkpoint_identity(checkpoint, base, LEVEL)
    _resize_arena(pack, LEVEL, (8, "wrap"), (8, "clamp"))
    changed = _compile(pack)
    assert base.stratum_hash == changed.stratum_hash
    assert base.resume_hash_for_level(LEVEL) != changed.resume_hash_for_level(LEVEL)
    base_env = create_world_environment(base, level=LEVEL, worlds=("arena-world",), device="cpu")
    changed_env = create_world_environment(changed, level=LEVEL, worlds=("arena-world",), device="cpu")
    assert base_env.semantic_execution_identity != changed_env.semantic_execution_identity
    assert base.get_level(LEVEL).layout_hash == changed.get_level(LEVEL).layout_hash
    with pytest.raises(ValueError, match="arena_hash mismatch"):
        assert_checkpoint_identity(checkpoint, changed, LEVEL)


def test_compiled_cache_stores_no_capacity_apart_from_the_arena(tmp_path: Path) -> None:
    """Cell count is derived from each level's arena; an artifact carrying a stored copy is stale."""
    compiled = _compile(_copy(tmp_path, "simple"))
    assert compiled.level_summary(LEVEL).grid_cells == compiled.get_level(LEVEL).substrate.get_capacity()
    payload = compiled.to_dict()
    assert "grid_cells" not in payload["metadata"]
    payload["metadata"]["grid_cells"] = compiled.level_summary(LEVEL).grid_cells
    with pytest.raises(ValueError, match=r"'metadata' must carry exactly .* unknown \['grid_cells'\]"):
        CompiledUniverse.from_dict(payload)


def test_partial_vision_on_an_aspatial_space_is_refused(tmp_path: Path) -> None:
    """Aspatial has nothing to filter: partial vision would be a silent no-op."""
    pack = _copy(tmp_path, "aspatial_test")
    settings_path = pack / "levels" / "L0" / "level.yaml"
    text = settings_path.read_text().replace("active_vision: global", "active_vision: partial")
    settings_path.write_text(text.replace("vision_range: null", "vision_range: 0.5"))
    with pytest.raises(CompilationError, match=r"active_vision.*partial.*aspatial"):
        _compile(pack)
