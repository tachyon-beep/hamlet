"""Introduce one experiment cohort and explicit baseline choices in each evaluation protocol."""

from pathlib import Path

import yaml

from scripts.validate_compiler_cli import iter_config_dirs
from townlet.universe.declarations import DeclarationStore, is_hidden

from .yaml_edit import insert_fields


def _supports_wait(store: DeclarationStore, name: str) -> bool:
    level = store.raw_decl("level", name)
    if level is None:
        return False
    actions = level.value.get("enabled_actions")
    return isinstance(actions, dict) and isinstance(actions.get("custom"), list) and "WAIT" in actions["custom"]


def _migrate_pack(directory: Path) -> None:
    # Discover by wrapper without requiring the new families before they have been added.
    store = DeclarationStore(directory)
    DeclarationStore._discover_documents(store)
    for scope in (None, *store.level_names):
        protocol = store.raw_decl("evaluation", scope)
        if protocol is None or "baselines" in protocol.value:
            continue
        levels = [scope] if scope is not None else [name for name in store.level_names if store.raw_decl("evaluation", name) is None]
        baselines = {"random": {"kind": "uniform_legal"}}
        if levels and all(_supports_wait(store, name) for name in levels):
            baselines["wait"] = {"kind": "constant", "action": "WAIT"}
        path = protocol.origin.path
        assert path is not None
        source = path.read_text(encoding="utf-8", newline="")
        for document in yaml.compose_all(source, Loader=yaml.SafeLoader):
            if isinstance(document, yaml.MappingNode):
                for key, value in document.value:
                    if key.value == "evaluation" and isinstance(value, yaml.MappingNode):
                        source = insert_fields(source, value, {"baselines": baselines})
                        path.write_text(source, encoding="utf-8", newline="")
                        break

    if store.raw_decl("evaluation_worlds", None) is not None:
        return
    worlds: dict[str, object] = {"evaluation_worlds": {"world_ids": ["eval0", "eval1"]}}
    target = directory / "evaluation.yaml"
    shared = store.raw_decl("evaluation", None)
    if shared is not None and shared.origin.path == target:
        source = target.read_text(encoding="utf-8", newline="")
        first = next(yaml.compose_all(source, Loader=yaml.SafeLoader), None)
        if not isinstance(first, yaml.MappingNode):
            raise ValueError(f"{target}: expected a mapping to receive evaluation_worlds")
        target.write_text(insert_fields(source, first, worlds), encoding="utf-8", newline="")
        return

    # A declaration may live under a directory named evaluation.yaml. Preserve
    # occupied paths, including unrelated files, and pick a free pack transport.
    if target.exists():
        target = directory / "evaluation_worlds.yaml"
        suffix = 1
        while target.exists():
            target = directory / f"evaluation_worlds_{suffix}.yaml"
            suffix += 1
    with target.open("x", encoding="utf-8") as output:
        yaml.safe_dump(worlds, output)


def migrate(root: Path) -> None:
    """Run on a private pack copy after moving level action sets into their final locations."""
    for directory in iter_config_dirs(root):
        if not is_hidden(root, directory):
            _migrate_pack(directory)
