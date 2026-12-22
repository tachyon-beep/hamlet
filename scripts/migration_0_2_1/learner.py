"""Move curiosity from drive to learner, resolving inheritance in both families first."""

from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from scripts.validate_compiler_cli import iter_config_dirs
from townlet.config.level_config import EpisodeConfig
from townlet.universe.declarations import DeclarationStore, config_documents, is_hidden

from .yaml_edit import extract_mapping, insert_fields


@dataclass(frozen=True)
class _Block:
    path: Path
    node: yaml.MappingNode
    data: dict[str, Any]


def _blocks(pack: Path) -> dict[tuple[Path, str], _Block]:
    """Index declaration wrappers independently of file names and YAML document boundaries."""
    blocks: dict[tuple[Path, str], _Block] = {}
    for path in config_documents(pack):
        text = path.read_text(encoding="utf-8", newline="")
        scope = pack
        if path.is_relative_to(pack / "levels"):
            scope = pack / "levels" / path.relative_to(pack).parts[1]
        for document, data in zip(yaml.compose_all(text, Loader=yaml.SafeLoader), yaml.safe_load_all(text), strict=True):
            if not isinstance(document, yaml.MappingNode):
                continue
            for key, node in document.value:
                family = key.value
                if family not in ("drive", "learner", "level", "measures"):
                    continue
                if (scope, family) in blocks or not isinstance(node, yaml.MappingNode):
                    raise ValueError(f"{path}: expected a single {family} mapping per scope")
                if node.start_mark.index < key.end_mark.index:
                    raise ValueError(f"{path}: expand the {family} alias before migrating the learner")
                blocks[scope, family] = _Block(path, node, data[family])
    return blocks


def _policy(drive: _Block, level: _Block) -> dict[str, Any]:
    """Express the old absolute trigger in the units of an explicit duration measure."""
    policy = deepcopy(drive.data.get("intrinsic"))
    if not isinstance(policy, dict):
        raise ValueError(f"{drive.path}: expected the original drive.intrinsic mapping")
    if not isinstance(policy.get("strategy"), str):
        raise ValueError(f"{drive.path}: expected an explicit drive.intrinsic.strategy")
    if policy["strategy"] == "adaptive_rnd":
        try:
            adaptive = policy["adaptive_config"]
            if not isinstance(adaptive, dict):
                raise ValueError("expected a mapping")
            if "target" in adaptive or "measure_window" in adaptive:
                raise ValueError("mixed adaptive settings")
            fraction = adaptive.pop("min_survival_fraction")
            # This explicit 0.2.1 conversion must measure the original horizon,
            # including quoted integers accepted by that release. Leave its YAML intact.
            horizon = EpisodeConfig.model_validate(level.data["episode"], strict=False).time_limit
            if type(fraction) not in (int, float) or not 0 < fraction < 1:
                raise ValueError("invalid fraction")
            adaptive["target"] = int(fraction * horizon)
            adaptive["measure_window"] = adaptive.pop("survival_window")
        except (KeyError, TypeError, OverflowError, ValueError) as exc:
            raise ValueError(f"{drive.path}: cannot convert adaptive_config using {level.path}: {exc}") from exc
    return policy


def _create(scope: Path, family: str, data: dict[str, Any]) -> None:
    path = scope / f"{family}.yaml"
    # File names have no semantic force. Another declaration or a directory
    # can legitimately occupy the conventional path.
    suffix = 1
    while path.exists():
        path = scope / f"{family}_{suffix}.yaml"
        suffix += 1
    path.write_text(yaml.safe_dump({family: data}, sort_keys=False, width=120), encoding="utf-8")


def _migrate_pack(pack: Path) -> None:
    blocks = _blocks(pack)
    old = [block for (_, name), block in blocks.items() if name == "drive" and "intrinsic" in block.data]
    if not old:
        return
    edits: dict[Path, list[tuple[yaml.MappingNode, dict[str, Any] | None]]] = defaultdict(list)
    for (_, name), block in blocks.items():
        if name == "learner" and ("intrinsic" in block.data or "reward_transform" in block.data):
            raise ValueError(f"{block.path}: learner fields conflict with the drive.intrinsic migration")
    for old_drive in old:
        edits[old_drive.path].append((old_drive.node, None))

    # The levels can inherit different pairs. Keep a pack learner for the common
    # case and materialise a replacement only for a different resolved strategy.
    levels = [pack / "levels" / name for name in DeclarationStore(pack).level_names]
    levels.sort(key=lambda p: ((p, "drive") in blocks, (p, "learner") in blocks))
    if not levels:
        raise ValueError(f"{pack}: no levels to receive drive.intrinsic")
    inherited: dict[str, Any] | None = None
    policies = []
    for scope in levels:
        settings = blocks.get((scope, "level"))
        drive = blocks.get((scope, "drive"), blocks.get((pack, "drive")))
        learner = blocks.get((scope, "learner"), blocks.get((pack, "learner")))
        if settings is None or drive is None or learner is None:
            raise ValueError(f"{scope}: moving drive.intrinsic requires a level, drive and learner")
        if "progress_measure" in settings.data:
            raise ValueError(f"{settings.path}: progress_measure conflicts with drive.intrinsic migration")
        policy = _policy(drive, settings)
        policies.append(policy)
        additions = {"intrinsic": policy, "reward_transform": {"type": "none"}}
        if (scope, "learner") in blocks:
            edits[learner.path].append((learner.node, additions))
        elif inherited is None:
            inherited = policy
            edits[learner.path].append((learner.node, additions))
        elif inherited != policy:
            _create(scope, "learner", {**additions, **learner.data})

        measured = policy["strategy"] == "adaptive_rnd"
        edits[settings.path].append((settings.node, {"progress_measure": "episode_length" if measured else None}))
        if measured:
            duration = {
                "source": {"episode": "live_transitions", "stat": "final"},
                "aggregate": {"over": "worlds", "by": "mean"},
                "select": "true",
                "perspective": "actor",
                "better": "higher",
                "empty": None,
            }
            existing = blocks.get((scope, "measures"), blocks.get((pack, "measures")))
            if existing is not None and "episode_length" in existing.data:
                raise ValueError(f"{existing.path}: episode_length already declared")
            if (scope, "measures") in blocks:
                local = blocks[scope, "measures"]
                edits[local.path].append((local.node, {"episode_length": duration}))
            else:
                _create(scope, "measures", {**(existing.data if existing else {}), "episode_length": duration})
    # A pack default may be shadowed at every level. It must still be a complete declaration.
    if (pack, "learner") in blocks and inherited is None:
        unused = blocks[pack, "learner"]
        if (pack, "drive") in blocks:
            policy = _policy(blocks[pack, "drive"], blocks[levels[0], "level"])
        elif all(choice == policies[0] for choice in policies):
            policy = policies[0]
        else:
            raise ValueError(f"{unused.path}: unused pack learner has no unique intrinsic policy. Remove it before migration")
        edits[unused.path].append((unused.node, {"intrinsic": policy, "reward_transform": {"type": "none"}}))

    for path, changes in edits.items():
        text = path.read_text(encoding="utf-8", newline="")
        for node, fields in sorted(changes, key=lambda change: change[0].start_mark.index, reverse=True):
            if fields is not None:
                text = insert_fields(text, node, fields)
            else:
                member = next(((k, v) for k, v in node.value if k.value == "intrinsic"), None)
                if member is None or len(node.value) < 2 or member[1].start_mark.index < member[0].end_mark.index:
                    raise ValueError(f"{path}: expand the drive.intrinsic declaration before migrating")
                _, text = extract_mapping(text, node, 0, *member)
        path.write_text(text, encoding="utf-8", newline="")

    # A YAML alias points to the anchor's source marks. Never allow a splice
    # at those marks to remove a neighbouring term or change its value.
    converted = _blocks(pack)
    for key, drive in blocks.items():
        if key[1] != "drive":
            continue
        expected = {k: v for k, v in drive.data.items() if k != "intrinsic"}
        if key not in converted or converted[key].data != expected:
            raise ValueError(f"{drive.path}: drive changed beyond intrinsic. Expand any aliases before migration")


def migrate_l2_template(root: Path) -> None:
    """This benchmark installs a standalone learner over the default curriculum's L2."""
    template = root / "benchmarks/l2_token_regression/learner_templates/token_recurrent.yaml"
    pack = root / "default_curriculum"
    level = pack / "levels/L2_partial_observability"
    if not template.is_file() or not level.is_dir():
        return
    source = template.read_text(encoding="utf-8", newline="")
    document = yaml.compose(source, Loader=yaml.SafeLoader)
    if not isinstance(document, yaml.MappingNode):
        raise ValueError(f"{template}: expected the recurrent learner declaration")
    learner = next((value for key, value in document.value if key.value == "learner"), None)
    if not isinstance(learner, yaml.MappingNode):
        raise ValueError(f"{template}: expected a learner mapping")
    if {"intrinsic", "reward_transform"} <= {key.value for key, _ in learner.value}:
        return
    blocks = _blocks(pack)
    settings = blocks.get((level, "learner"), blocks.get((pack, "learner")))
    fields = ("intrinsic", "reward_transform")
    if settings is None or not set(fields) <= settings.data.keys():
        raise ValueError(f"{template}: cannot resolve the L2 learner policy")
    text = insert_fields(source, learner, {key: settings.data[key] for key in fields})
    template.write_text(text, encoding="utf-8", newline="")


def migrate(root: Path) -> None:
    for pack in iter_config_dirs(root):
        if not is_hidden(root, pack):
            _migrate_pack(pack)
