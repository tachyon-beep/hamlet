"""CLI entry point for the Universe compiler (python -m townlet.universe)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

from townlet.config.run_config import RunIdentityConfig, training_world_id
from townlet.universe.advisories import level_advisories
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto import UniverseMetadata
from townlet.universe.dto.token_spec import SlotBinding, degraded_lines
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.universe.inspection import execution_limit_lines, execution_lines, execution_summary
from townlet.universe.stages import CompilationStage
from townlet.vfs.schema import agent_state_roster

INSPECT_STAGE = "Inspect"
CHECK_STAGE = "Check"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m townlet.universe",
        description="Utility commands for the UniverseCompiler (UAC CLI).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compile_parser = subparsers.add_parser("compile", help="Compile every level of a config pack and optionally cache the artifact.")
    compile_parser.add_argument("config_dir", help="Path to config pack (nested YAML declarations, with levels/<id> scope)")
    compile_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Skip cache reads/writes (always rebuild).",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a compiled universe artifact (MessagePack file).",
    )
    inspect_parser.add_argument("artifact", help="Path to a .compiled/universe-<id>.msgpack artifact, or a config directory")
    inspect_parser.add_argument(
        "--level",
        default=None,
        help="Level to show in detail. Without it, one row per level.",
    )
    inspect_parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output format for inspection (default: table)",
    )

    validate_parser = subparsers.add_parser("validate", help="Compile every level without touching the cache (lint-style check).")
    validate_parser.add_argument("config_dir", help="Path to config directory to validate")

    check_parser = subparsers.add_parser(
        "check", exit_on_error=False, help="Sample a world and compare the successors of its legal actions."
    )
    check_parser.add_argument("config_dir", help="Path to config pack")
    check_parser.add_argument("--level", required=True, help="Level to sample.")
    check_parser.add_argument("--ticks", required=True, type=int, help="Positive number of ticks to sample.")
    check_parser.add_argument("--seed", required=True, type=int, help="Nonnegative seed for the world and action sampling.")

    return parser


def _aligned(rows: list[tuple[str, object]]) -> list[str]:
    width = max(len(label) for label, _ in rows)
    return [f"  {label.ljust(width)} : {value}" for label, value in rows]


def _print_summary(metadata: UniverseMetadata) -> None:
    print("Summary:")
    for line in _aligned(
        [
            ("Universe", metadata.universe_name),
            ("Substrate", metadata.substrate_type),
            ("Config Hash", metadata.config_hash[:16]),
            ("Compiled At", metadata.compiled_at),
        ]
    ):
        print(line)


def _world_roster_summary(run: RunIdentityConfig) -> str:
    """Keep multi-level tables readable. Level detail and JSON always list every ID."""
    if run.worlds > 16:
        return f"{training_world_id(0)}..{training_world_id(run.worlds - 1)} ({run.worlds} worlds)"
    return ", ".join(run.world_roster.world_ids)


def _print_level_table(compiled: CompiledUniverse) -> None:
    """One row per level: its shape and the hashes a checkpoint or a transfer compares."""
    header = (
        "Level",
        "Affordances",
        "Actions",
        "Obs Dim",
        "Cells",
        "Item Rows",
        "VFS Hash",
        "Token Type Schema",
        "Layout Hash",
        "World Roster",
    )
    rows = [header]
    for name in compiled.available_levels:
        summary = compiled.level_summary(name)
        level = compiled.get_level(name)
        rows.append(
            (
                name,
                str(summary.affordance_count),
                str(summary.action_count),
                str(summary.observation_dim),
                "N/A" if summary.grid_cells is None else str(summary.grid_cells),
                str(level.group_table.arena_rows),
                level.vfs_hash[:16],
                level.token_type_schema_hash[:16],
                level.layout_hash[:16],
                _world_roster_summary(level.run.identity),
            )
        )
    widths = [max(len(row[column]) for row in rows) for column in range(len(header))]
    print("Levels:")
    for row in rows:
        print("  " + "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip())
    for name in compiled.available_levels:
        _print_advisories(compiled, name)


def _print_advisories(compiled: CompiledUniverse, name: str) -> None:
    level = compiled.get_level(name)
    for issue in level_advisories(compiled, level, compiled.source_map, episodes=level.run.identity.episodes):
        print(f"{issue.severity.upper()} {issue.format()}")


def _print_level_detail(compiled: CompiledUniverse, level_name: str) -> None:
    summary = compiled.level_summary(level_name)
    level = compiled.get_level(level_name)
    print(f"Level {level_name}:")
    for line in _aligned(
        [
            ("Affordances", summary.affordance_count),
            ("Actions", summary.action_count),
            ("Observation Dim", summary.observation_dim),
            ("Grid Cells", "N/A" if summary.grid_cells is None else summary.grid_cells),
            ("World Roster", ", ".join(level.run.identity.world_roster.world_ids)),
            ("Baselines", ", ".join(level.evaluation.baselines)),
            ("Agent State", ", ".join(agent_state_roster(level.vfs_variables))),
            ("VFS Hash", level.vfs_hash[:16]),
            ("Action Schema Hash", level.action_schema_hash[:16]),
            ("Observation Schema Hash", level.observation_schema_hash[:16]),
            ("Variable Schema Hash", level.variable_schema_hash[:16]),
            ("Transition Graph Hash", _format_transition_hash(level.transition_graph_hash)),
        ]
    ):
        print(line)
    for line in execution_lines(execution_summary(compiled, level_name)):
        print(line)
    _print_groups(compiled, level_name)
    _print_token_census(compiled, level_name)
    _print_advisories(compiled, level_name)


def _group_payload(compiled: CompiledUniverse, level_name: str) -> dict:
    """Read the frozen table and the declared ground limit, even for a detached artifact."""
    table = compiled.group_table(level_name)
    items = compiled.get_level(level_name).interactions.items
    return {
        "arena_rows": table.arena_rows,
        "ground_capacity": 0 if items is None else items.max_items_in_world,
        "collections": [dataclasses.asdict(member) for member in table.collections],
        "projection": table.projection,
        "item_catalog": list(table.catalog("item")),
        "groups": [{**dataclasses.asdict(g), "binding": g.binding, "token_types": g.token_types} for g in table.groups],
        "traits": compiled.groups.traits,
        "member_traits": compiled.groups.member_traits,
    }


def _print_groups(compiled: CompiledUniverse, level_name: str) -> None:
    table = compiled.group_table(level_name)
    level = compiled.get_level(level_name)
    payload = _group_payload(compiled, level_name)
    print(f"Item arena: {table.arena_rows} rows, ground spawn limit {payload['ground_capacity']}")
    for member in table.collections:
        print(f"  {member.owner}.{member.name} ({member.capacity} slots) holds {', '.join(member.holds)}")
    if table.projection is not None:
        print(f"Projected member: {table.projection}")
    if payload["item_catalog"]:
        print(f"Item selectors in order: {', '.join(payload['item_catalog'])}")
    if level.brain.encoder.type == "token_set":
        print(f"Item join: {level.brain.encoder.item_join}")
    else:
        print(f"Flat input width: {level.token_spec.flat_input_dims}")
    groups_hash = compiled.groups_hash
    if groups_hash is None:
        raise ValueError("The compiled artifact lacks its required groups hash")
    print(f"Groups ({groups_hash[:16]}):")
    for entry in table.groups:
        print(f"  {entry.name} ({entry.kind}, {entry.identity}, capacity {entry.capacity}) members [{', '.join(entry.members)}]")


def _cmd_compile(args: argparse.Namespace) -> int:
    config_dir = Path(args.config_dir).resolve()
    compiler = UniverseCompiler()
    start = time.perf_counter()
    compiled = compiler.compile(config_dir, use_cache=not args.no_cache)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    _print_summary(compiled.metadata)
    _print_level_table(compiled)
    print(f"Compilation succeeded in {elapsed_ms:.1f} ms")

    if not args.no_cache:
        # compile() either reused a fingerprint-validated artifact or wrote a fresh
        # one; a failed write raises CompilationError, so this path always exists here.
        print(f"Cache artifact: {compiler.cache_artifact_path(config_dir, compiled.metadata.provenance_id)}")

    return 0


def _convert_for_json(value):
    if isinstance(value, Mapping):
        return {k: _convert_for_json(v) for k, v in dict(value).items()}
    if isinstance(value, list | tuple):
        return [_convert_for_json(v) for v in value]
    return value


def _metadata_to_dict(metadata) -> dict:
    payload = {}
    for field in dataclasses.fields(metadata):
        payload[field.name] = _convert_for_json(getattr(metadata, field.name))
    return payload


def _format_transition_hash(transition_graph_hash: str) -> str:
    if transition_graph_hash == "":
        return "<empty>"
    return transition_graph_hash[:16]


def _print_token_census(compiled: CompiledUniverse, level_name: str) -> None:
    """The per-type token census (published in the artifact and here)."""
    level = compiled.get_level(level_name)
    spec = level.token_spec
    compact_layout = spec.compact_layout()
    print("Token census:")
    for token_type in spec.types:
        type_layout = compact_layout.get_type(token_type.type_name)
        assert type_layout is not None
        print(
            f"  {token_type.type_name:<17}: {token_type.capacity:>4} slots x compact row "
            f"{type_layout.compact_row_width} (fixed network boundary {type_layout.fixed_row_width})"
        )
    print(f"  {'compact total':<17}: {spec.total_dims}")
    print(f"  {'fixed boundary':<17}: {spec.fixed_total_dims}")
    if level.token_type_schema_hash:
        print(f"  Token Type Schema Hash : {level.token_type_schema_hash[:16]}")
    if level.layout_hash:
        print(f"  Layout Hash : {level.layout_hash[:16]}")


def _refusal(stage: str, code: ErrorCode, location: Path | str, message: str) -> CompilationError:
    """A CLI refusal in the compiler's own ``[CODE] file:line - message`` shape."""
    return CompilationError(stage, [CompilationMessage(code=code, message=message, location=f"{location}:1")])


def _token_layout_payload(compiled: CompiledUniverse, level_name: str) -> dict:
    """Where every token row lands in the flat view, and what fills it.

    ``token_rows`` joins ``row_layout()`` (compact transport offsets) and
    ``fixed_row_layout()`` (network-boundary offsets) with each slot's binding, so
    "where did my variable land" is answerable without Python.
    """
    spec = compiled.get_level(level_name).token_spec
    compact_layout = spec.compact_layout()
    token_types = []
    bindings: list[SlotBinding] = []
    for token_type in spec.types:
        type_layout = compact_layout.get_type(token_type.type_name)
        assert type_layout is not None
        token_types.append(
            {
                "type_name": token_type.type_name,
                "capacity": token_type.capacity,
                "payload_features": list(token_type.payload_features),
                "compact_row_width": type_layout.compact_row_width,
                "fixed_row_width": token_type.fixed_row_width,
            }
        )
        bindings.extend(token_type.slot_bindings)
    compact_rows = spec.row_layout()
    fixed_rows = spec.fixed_row_layout()
    assert len(compact_rows) == len(fixed_rows) == len(bindings)
    token_rows = []
    for (type_name, slot_index, start, end), (_, _, fixed_start, fixed_end), binding in zip(
        compact_rows, fixed_rows, bindings, strict=True
    ):
        assert binding.slot_index == slot_index
        token_rows.append(
            {
                "type_name": type_name,
                "slot_index": slot_index,
                "filler_kind": binding.filler_kind,
                "filler_ref": binding.filler_ref,
                "scope": None if binding.scope is None else str(binding.scope),
                "start": start,
                "end": end,
                "fixed_start": fixed_start,
                "fixed_end": fixed_end,
            }
        )
    return {"token_types": token_types, "token_rows": token_rows}


def _freshness(compiled: CompiledUniverse, source_pack: Path | None) -> dict:
    """Check the artifact against its source pack with the compile cache's own rule."""
    if source_pack is None:
        return {"status": "unknown", "source_pack": None, "reasons": ["artifact records no source pack"]}
    if not source_pack.is_dir():
        return {"status": "unknown", "source_pack": str(source_pack), "reasons": [f"source pack {source_pack} not found"]}
    reasons = UniverseCompiler().cache_staleness(compiled, source_pack)
    return {"status": "stale" if reasons else "fresh", "source_pack": str(source_pack), "reasons": reasons}


def _level_payload(compiled: CompiledUniverse, level_name: str) -> dict:
    level = compiled.get_level(level_name)
    payload: dict = {
        **execution_summary(compiled, level_name),
        "diagnostics": [
            {"stage": CompilationStage.LEVELS.label, **dataclasses.asdict(issue)}
            for issue in level_advisories(compiled, level, compiled.source_map, episodes=level.run.identity.episodes)
        ],
        "summary": _metadata_to_dict(compiled.level_summary(level_name)),
        "group_table": _group_payload(compiled, level_name),
        "groups_hash": compiled.groups_hash,
        "world_roster": level.run.identity.world_roster.to_dict(),
        "baselines": level.evaluation.model_dump(mode="json")["baselines"],
        "vfs_hash": level.vfs_hash,
        "action_schema_hash": level.action_schema_hash,
        "observation_schema_hash": level.observation_schema_hash,
        "variable_schema_hash": level.variable_schema_hash,
        "transition_graph_hash": level.transition_graph_hash,
        "token_census": level.token_spec.census,
        "token_compact_total_dims": level.token_spec.total_dims,
        "token_fixed_boundary_total_dims": level.token_spec.fixed_total_dims,
        "token_type_schema_hash": level.token_type_schema_hash,
        "layout_hash": level.layout_hash,
        "token_advisories": list(level.token_advisories),
        "binding_degradations": list(degraded_lines(level.binding_degradations)),
    }
    if level.brain.encoder.type == "token_set":
        payload["item_join"] = level.brain.encoder.item_join
    else:
        payload["flat_input_dims"] = level.token_spec.flat_input_dims
    return payload


def _cmd_inspect(args: argparse.Namespace) -> int:
    artifact_path = Path(args.artifact).resolve()
    source_pack: Path | None = None

    # A config directory resolves to its one artifact. A compile can leave an old one behind,
    # and then the pack itself says which is its own.
    if artifact_path.is_dir():
        source_pack = artifact_path
        artifacts = sorted((artifact_path / ".compiled").glob("universe-*.msgpack"))
        if len(artifacts) > 1:
            current = UniverseCompiler().current_artifact_path(artifact_path)
            if current not in artifacts:
                raise _refusal(
                    INSPECT_STAGE,
                    ErrorCode.ARTIFACT_LOAD_REFUSED,
                    artifact_path / ".compiled",
                    f"None of the {len(artifacts)} compiled artifacts matches the pack: {[path.name for path in artifacts]}. "
                    "Run `python -m townlet.universe compile`.",
                )
            artifacts = [current]
        artifact_path = artifacts[0] if artifacts else artifact_path / ".compiled"

    if not artifact_path.is_file():
        raise _refusal(
            INSPECT_STAGE,
            ErrorCode.ARTIFACT_NOT_FOUND,
            artifact_path,
            "Compiled artifact not found; run `python -m townlet.universe compile` first.",
        )

    try:
        compiled = CompiledUniverse.load_from_cache(artifact_path)
        recorded_pack = None if compiled.experiment_dir is None else Path(compiled.experiment_dir)
    except Exception as exc:
        # The same breadth as the compile cache read (_read_cache_artifact): any malformed
        # artifact — wrong schema, wrong types, not msgpack at all — is a coded refusal.
        raise _refusal(INSPECT_STAGE, ErrorCode.ARTIFACT_LOAD_REFUSED, artifact_path, f"{type(exc).__name__}: {exc}") from exc

    if args.level is not None and args.level not in compiled.all_levels:
        raise _refusal(
            INSPECT_STAGE,
            ErrorCode.LEVEL_UNKNOWN,
            artifact_path,
            f"Level '{args.level}' not found. Available: {compiled.available_levels}",
        )

    # Given a pack directory, freshness is checked against it; given an artifact file,
    # against the pack the artifact records (a copied pack's artifact still names its source).
    source_origin = "argument" if source_pack is not None else "recorded in artifact"
    if source_pack is None:
        source_pack = recorded_pack
    freshness = _freshness(compiled, source_pack)
    origin_status = "recorded"
    if freshness["status"] == "fresh":
        origin_status = "verified"
    freshness["source_pack_origin"] = source_origin
    checked = f"checked against {freshness['source_pack']} ({source_origin})"
    if freshness["status"] != "fresh":
        print(
            f"WARNING: artifact freshness is {freshness['status'].upper()}, {checked}: " + "; ".join(freshness["reasons"]),
            file=sys.stderr,
        )

    if args.format == "json":
        payload: dict = {
            "artifact": str(artifact_path),
            "freshness": freshness,
            "origin_status": origin_status,
            "evaluation_worlds": compiled.evaluation_worlds.model_dump(mode="json"),
            "evaluation_worlds_hash": compiled.evaluation_worlds_hash,
            "metadata": _metadata_to_dict(compiled.metadata),
        }
        if args.level is None:
            payload["levels"] = {name: _level_payload(compiled, name) for name in compiled.available_levels}
        else:
            payload["level"] = args.level
            payload.update(_level_payload(compiled, args.level))
            payload.update(_token_layout_payload(compiled, args.level))
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_summary(compiled.metadata)
        print(f"Sources: {origin_status}")
        print("Evaluation worlds: " + ", ".join(compiled.evaluation_worlds.world_ids))
        if args.level is None:
            _print_level_table(compiled)
        else:
            _print_level_detail(compiled, args.level)
        freshness_line = f"{freshness['status'].upper()}, {checked}"
        if freshness["reasons"]:
            freshness_line += " - " + "; ".join(freshness["reasons"])
        print(f"Freshness: {freshness_line}")
        print(f"Artifact path: {artifact_path}")
    return 0


def _cmd_validate(args: argparse.Namespace) -> int:
    config_dir = Path(args.config_dir).resolve()
    compiler = UniverseCompiler()
    start = time.perf_counter()
    compiled = compiler.compile(config_dir, use_cache=False)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    _print_level_table(compiled)
    # The declaration is pack-scoped, so every level carries the same limits.
    for line in execution_limit_lines(execution_summary(compiled, compiled.available_levels[0])["execution_limits"]):
        print(line)
    print(f"Validation succeeded in {elapsed_ms:.1f} ms (no cache artifacts written)")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from townlet.universe.behavior_check import check, validate_sample_parameters

    config_dir = Path(args.config_dir).resolve()
    try:
        validate_sample_parameters(ticks=args.ticks, seed=args.seed)
    except ValueError as error:
        raise _refusal(CHECK_STAGE, ErrorCode.CLI_CHECK_ARGUMENT, config_dir, str(error)) from error

    compiled = UniverseCompiler().compile(config_dir, use_cache=False)
    if args.level not in compiled.available_levels:
        raise _refusal(
            CHECK_STAGE, ErrorCode.LEVEL_UNKNOWN, config_dir, f"Level '{args.level}' not found. Available: {compiled.available_levels}"
        )
    try:
        findings = check(compiled, level_name=args.level, ticks=args.ticks, seed=args.seed)
    except (ValueError, RuntimeError) as exc:
        raise _refusal(CHECK_STAGE, ErrorCode.CLI_CHECK_REFUSED, config_dir, str(exc)) from exc

    unit = "ticks"
    if findings.sampled_ticks == 1:
        unit = "tick"
    sample = f"in {findings.sampled_ticks} {unit} from seed {args.seed}"
    print(f"Sampled level {args.level} {sample}. Findings about play apply only to this sample.")
    if findings.practice_stage is not None:
        print(f"Practice stage {findings.practice_stage} (the declared initial stage). No other stage was sampled.")
    if findings.moves_changed_by:
        changing = ", ".join(findings.moves_changed_by)
        for kind, move in (("decided", findings.longest_decided), ("travelled", findings.longest_travelled)):
            if move is None:
                print(f"Longest move {kind}: none ({changing} can change a move) {sample}")
            else:
                vector = ", ".join(f"{part:g}" for part in move.vector)
                print(
                    f"Longest move {kind}: {move.length:g} standard moves, ({vector}), "
                    f"after {move.action} at tick {move.world_tick} ({changing} can change a move)"
                )
    for advisory in findings.token_advisories:
        print(f"ADVISORY: {advisory}")
    for group in findings.indistinguishable:
        print(f"Indistinguishable actions: {', '.join(group)} {sample}")
    for name in findings.never_legal:
        print(f"Never legal: {name} (not observed {sample})")
    for name in findings.never_fired:
        print(f"Terminal never fired: {name} (not observed {sample})")
    for name, value in findings.last_measures:
        if value is None:
            print(f"Measure {name} validated (no complete episode {sample})")
        else:
            print(f"Measure {name}={value} (last complete episode {sample})")
    for warning in findings.terminal_rounding:
        print(
            f"Float32 rounding may shift terminal '{warning.terminal_id}' by a tick. "
            f"{warning.variable}={warning.value:.9g} near threshold {warning.threshold:.9g} "
            f"after {warning.action} (tick={warning.world_tick}, sample={warning.sampled_tick}, seed={args.seed})"
        )
    for dead_end in findings.dead_ends:
        reached = "before acting"
        if dead_end.after_action is not None:
            reached = f"after {dead_end.after_action}"
        print(f"No legal action {reached} (tick={dead_end.world_tick}, sample={dead_end.sampled_tick}, seed={args.seed})")
    for rule in findings.rule_conditions_never_held:
        print(f"Rule condition never held: {rule} (not observed {sample})")
    for name in findings.never_changed:
        print(f"Variable never changed: {name} (not observed {sample})")
    for sat in findings.sat_on_bound:
        print(f"Variable sat on its {sat.bound} bound {sat.value:g} throughout: {sat.variable} ({sample})")
    for name in findings.requires_never_evaluated:
        print(f"Requires never evaluated: {name} (no interaction reached it {sample})")
    for name in findings.requires_never_held:
        print(f"Requires never held: {name} (not observed {sample})")
    for name in findings.requires_never_failed:
        print(f"Requires never failed: {name} (not observed {sample})")
    for saturation in findings.saturating_observations:
        low, high = saturation.normalized
        bound_low, bound_high = saturation.bounds
        print(
            f"Observation saturates inside declared bounds: {saturation.variable} normalizes over "
            f"[{low:g}, {high:g}] with bounds [{bound_low:g}, {bound_high:g}]"
        )
    for action, variable in findings.commands_and_writes:
        print(f"Action targets one variable through both commands and writes: {action} -> {variable}")
    print(f"Structure tokens: {findings.structure_tokens}")
    if findings.sums_only is not None:
        print(findings.sums_only.text)
    for near_twin in findings.near_twins:
        print(near_twin.text)
    for anonymous in findings.anonymous_affordances:
        print(anonymous.text)
    for twins in findings.history_only_twins:
        print(twins.text)
    for line in findings.traits:
        print(line)
    for aliased in findings.aliased_item_types:
        print(aliased.text)
    for line in findings.degraded:
        print(line)
    if not findings.indistinguishable:
        print(f"No indistinguishable actions {sample}")
    return int(bool(findings.indistinguishable or findings.dead_ends))


def main(argv: Iterable[str] | None = None) -> int:
    """Run one CLI command and render compiler and behavioral refusals as diagnostics."""
    parser = _build_parser()
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens[:1] == ["check"]:
        parser.exit_on_error = False
    try:
        args = parser.parse_args(tokens)
    except argparse.ArgumentError as exc:
        print(_refusal(CHECK_STAGE, ErrorCode.CLI_CHECK_ARGUMENT, "<command line>", str(exc)), file=sys.stderr)
        return 2
    commands = {"compile": _cmd_compile, "inspect": _cmd_inspect, "validate": _cmd_validate, "check": _cmd_check}
    prefix = "" if args.command in ("inspect", "check") else "Compilation failed: "
    target = args.artifact if args.command == "inspect" else args.config_dir

    try:
        return commands[args.command](args)
    except CompilationError as exc:
        print(f"{prefix}{exc}", file=sys.stderr)
        return 1
    except (ValueError, OSError) as exc:
        # Last resort: a refusal raised below the CLI that does not yet carry its own
        # code still reaches the user in the compiler's diagnostic shape.
        refusal = _refusal(
            INSPECT_STAGE if args.command == "inspect" else "Compiler",
            ErrorCode.UNCLASSIFIED_REFUSAL,
            Path(target).resolve(),
            f"{type(exc).__name__}: {exc}",
        )
        print(f"{prefix}{refusal}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
