"""CLI entry point for the Universe compiler (python -m townlet.universe)."""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from collections.abc import Iterable, Mapping
from pathlib import Path

from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler
from townlet.universe.dto.token_spec import SlotBinding, degraded_lines
from townlet.universe.error_codes import ErrorCode
from townlet.universe.errors import CompilationError, CompilationMessage
from townlet.vfs.schema import agent_state_roster

INSPECT_STAGE = "Inspect"
CHECK_STAGE = "Check"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m townlet.universe",
        description="Utility commands for the UniverseCompiler (UAC CLI).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    compile_parser = subparsers.add_parser("compile", help="Compile a config pack and optionally cache the artifact.")
    compile_parser.add_argument("config_dir", help="Path to config pack (nested YAML declarations, with levels/<id> scope)")
    compile_parser.add_argument("--primary-level", required=True, help="Curriculum level to compile as the primary level.")
    compile_parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Skip cache reads/writes (always rebuild).",
    )

    inspect_parser = subparsers.add_parser(
        "inspect",
        help="Inspect a compiled universe artifact (MessagePack file).",
    )
    inspect_parser.add_argument(
        "artifact", help="Path to a .compiled/universe-<level>.msgpack artifact, or a config directory (then --primary-level is required)"
    )
    inspect_parser.add_argument(
        "--primary-level",
        default=None,
        help="Level to inspect. Required when ARTIFACT is a config directory, because one artifact exists per level.",
    )
    inspect_parser.add_argument(
        "--format",
        choices=("table", "json"),
        default="table",
        help="Output format for inspection (default: table)",
    )

    validate_parser = subparsers.add_parser("validate", help="Run compilation without touching the cache (lint-style check).")
    validate_parser.add_argument("config_dir", help="Path to config directory to validate")
    validate_parser.add_argument("--primary-level", required=True, help="Curriculum level to validate as the primary level.")

    check_parser = subparsers.add_parser(
        "check", exit_on_error=False, help="Sample a world and compare the successors of its legal actions."
    )
    check_parser.add_argument("config_dir", help="Path to config pack")
    check_parser.add_argument("--level", required=True, help="Curriculum level to sample.")
    check_parser.add_argument("--ticks", required=True, type=int, help="Positive number of ticks to sample.")
    check_parser.add_argument("--seed", required=True, type=int, help="Nonnegative seed for the world and action sampling.")

    return parser


def _format_metadata_lines(metadata) -> list[str]:
    rows: list[tuple[str, str]] = [
        ("Universe", metadata.universe_name),
        ("Substrate", metadata.substrate_type),
        ("Affordances", f"{metadata.affordance_count}"),
        ("Actions", f"{metadata.action_count}"),
        ("Observation Dim", f"{metadata.observation_dim}"),
        ("Grid Cells", metadata.grid_cells if metadata.grid_cells is not None else "N/A"),
        ("Config Hash", metadata.config_hash[:16] if metadata.config_hash else ""),
        ("Compiled At", metadata.compiled_at),
    ]
    width = max(len(label) for label, _ in rows)
    return [f"  {label.ljust(width)} : {value}" for label, value in rows]


def _print_summary(metadata) -> None:
    print("Summary:")
    for line in _format_metadata_lines(metadata):
        print(line)


def _cmd_compile(args: argparse.Namespace) -> int:
    config_dir = Path(args.config_dir).resolve()
    compiler = UniverseCompiler()
    start = time.perf_counter()
    compiled = compiler.compile(config_dir, primary_level=args.primary_level, use_cache=not args.no_cache)
    level = compiled.get_level(compiled.metadata.primary_level)
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    _print_summary(compiled.metadata)
    print(f"  Agent State : {', '.join(agent_state_roster(level.vfs_variables))}")
    print(f"  VFS Hash : {level.vfs_hash[:16]}")
    print(f"  Action Schema Hash : {level.action_schema_hash[:16]}")
    print(f"  Observation Schema Hash : {level.observation_schema_hash[:16]}")
    print(f"  Variable Schema Hash : {level.variable_schema_hash[:16]}")
    print(f"  Transition Graph Hash : {_format_transition_hash(level.transition_graph_hash)}")
    for line in degraded_lines(level.binding_degradations):
        print(line)
    print(f"Compilation succeeded in {elapsed_ms:.1f} ms")

    if not args.no_cache:
        # compile() either reused a fingerprint-validated artifact or wrote a fresh
        # one; a failed write raises CompilationError, so this path always exists here.
        cache_path = config_dir / ".compiled" / f"universe-{args.primary_level}.msgpack"
        print(f"Cache artifact: {cache_path}")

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


def _print_token_census(compiled: CompiledUniverse) -> None:
    """The per-type token census (token-obs spec §2: published in the artifact and here)."""
    level = compiled.get_level(compiled.metadata.primary_level)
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
    for advisory in level.token_advisories:
        print(f"  ADVISORY: {advisory}")
    for line in degraded_lines(level.binding_degradations):
        print(line)


def _refusal(stage: str, code: ErrorCode, location: Path | str, message: str) -> CompilationError:
    """A CLI refusal in the compiler's own ``[CODE] file:line - message`` shape."""
    return CompilationError(stage, [CompilationMessage(code=code, message=message, location=f"{location}:1")])


def _token_layout_payload(compiled: CompiledUniverse) -> dict:
    """Where every token row lands in the flat view, and what fills it.

    ``token_rows`` joins ``row_layout()`` (compact transport offsets) and
    ``fixed_row_layout()`` (network-boundary offsets) with each slot's binding, so
    "where did my variable land" is answerable without Python.
    """
    spec = compiled.get_level(compiled.metadata.primary_level).token_spec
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


def _freshness(compiled: CompiledUniverse, source_pack: Path | None, requested_level: str | None) -> dict:
    """Check the artifact against its source pack with the compile cache's own rule."""
    if source_pack is None:
        return {"status": "unknown", "source_pack": None, "reasons": ["artifact records no source pack"]}
    if not source_pack.is_dir():
        return {"status": "unknown", "source_pack": str(source_pack), "reasons": [f"source pack {source_pack} not found"]}
    reasons = UniverseCompiler().cache_staleness(compiled, source_pack)
    assert requested_level is None or compiled.metadata.primary_level == requested_level
    return {"status": "stale" if reasons else "fresh", "source_pack": str(source_pack), "reasons": reasons}


def _cmd_inspect(args: argparse.Namespace) -> int:
    artifact_path = Path(args.artifact).resolve()
    source_pack: Path | None = None

    # A config directory resolves to its per-level artifact.
    if artifact_path.is_dir():
        if not args.primary_level:
            raise _refusal(
                INSPECT_STAGE,
                ErrorCode.CLI_PRIMARY_LEVEL_REQUIRED,
                artifact_path,
                "This is a config directory and holds one artifact per level; pass --primary-level to say which one to inspect.",
            )
        source_pack = artifact_path
        artifact_path = artifact_path / ".compiled" / f"universe-{args.primary_level}.msgpack"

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

    # An artifact is one level's projection; asked for another level, it is the wrong
    # artifact, not a stale one (the cache fast-path refuses the same mislabelling).
    if args.primary_level is not None and compiled.metadata.primary_level != args.primary_level:
        raise _refusal(
            INSPECT_STAGE,
            ErrorCode.ARTIFACT_LOAD_REFUSED,
            artifact_path,
            f"Compiled artifact declares primary_level '{compiled.metadata.primary_level}' but was requested for "
            f"'{args.primary_level}'; inspect the artifact for that level instead.",
        )

    # Given a pack directory, freshness is checked against it; given an artifact file,
    # against the pack the artifact records (a copied pack's artifact still names its source).
    source_origin = "argument" if source_pack is not None else "recorded in artifact"
    if source_pack is None:
        source_pack = recorded_pack
    freshness = _freshness(compiled, source_pack, args.primary_level)
    freshness["source_pack_origin"] = source_origin
    checked = f"checked against {freshness['source_pack']} ({source_origin})"
    if freshness["status"] != "fresh":
        print(
            f"WARNING: artifact freshness is {freshness['status'].upper()}, {checked}: " + "; ".join(freshness["reasons"]),
            file=sys.stderr,
        )

    level = compiled.get_level(compiled.metadata.primary_level)
    if args.format == "json":
        payload = {
            "artifact": str(artifact_path),
            "freshness": freshness,
            "metadata": _metadata_to_dict(compiled.metadata),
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
            **_token_layout_payload(compiled),
        }
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        _print_summary(compiled.metadata)
        print(f"  Agent State : {', '.join(agent_state_roster(level.vfs_variables))}")
        print(f"  VFS Hash : {level.vfs_hash[:16]}")
        print(f"  Action Schema Hash : {level.action_schema_hash[:16]}")
        print(f"  Observation Schema Hash : {level.observation_schema_hash[:16]}")
        print(f"  Variable Schema Hash : {level.variable_schema_hash[:16]}")
        print(f"  Transition Graph Hash : {_format_transition_hash(level.transition_graph_hash)}")
        _print_token_census(compiled)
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
    compiler.compile(config_dir, primary_level=args.primary_level, use_cache=False)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    print(f"Validation succeeded in {elapsed_ms:.1f} ms (no cache artifacts written)")
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from townlet.universe.behavior_check import check

    config_dir = Path(args.config_dir).resolve()
    if args.ticks < 1 or args.seed < 0:
        raise _refusal(CHECK_STAGE, ErrorCode.CLI_CHECK_ARGUMENT, config_dir, "--ticks must be positive and --seed nonnegative.")

    compiled = UniverseCompiler().compile(config_dir, primary_level=args.level, use_cache=False)
    try:
        findings = check(compiled, level_name=args.level, ticks=args.ticks, seed=args.seed)
    except (ValueError, RuntimeError) as exc:
        raise _refusal(CHECK_STAGE, ErrorCode.CLI_CHECK_REFUSED, config_dir, str(exc)) from exc

    unit = "ticks"
    if findings.sampled_ticks == 1:
        unit = "tick"
    sample = f"in {findings.sampled_ticks} {unit} from seed {args.seed}"
    for group in findings.indistinguishable:
        print(f"Indistinguishable actions: {', '.join(group)} {sample}")
    for name in findings.never_legal:
        print(f"Never legal: {name} (not observed {sample})")
    for name in findings.never_fired:
        print(f"Terminal never fired: {name} (not observed {sample})")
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
