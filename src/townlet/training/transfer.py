"""Schema-aware learned-parameter transfer from a trusted local training publication."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import io
import json
import subprocess
import sys
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from itertools import zip_longest
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import torch

from townlet.config.groups_config import GroupIdentity, GroupKind
from townlet.config.world_roster import canonical_hash, world_execution_identity
from townlet.demo.run_identity import read_training_run
from townlet.identity import identity, resolve_values
from townlet.training.checkpoint_utils import (
    _DIGEST_LIMIT,
    TokenRosterReport,
    _demo_checkpoint_lock,
    _digest_path,
    _validate_source,
    assert_checkpoint_transfer_families,
    attach_universe_metadata,
    follow_checkpoint_seed,
    load_token_network_state_by_type_with_policy,
    read_checkpoint,
)
from townlet.training.load_modes import checkpoint_path, digest_identity, filename_boundary
from townlet.training.reward_identity import clocked_terms, pays_novelty, transferred_reward_identity
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compilers.observation import observable_effect_ids, published_trait_carriers
from townlet.universe.dto.token_spec import IdentityKey, identity_table_keys, published_trait_names, trait_entity
from townlet.universe.families import Role, checkpoint_fields
from townlet.universe.inspection import function_calls, program_steps
from townlet.universe.source_map import variable_location_key

if TYPE_CHECKING:
    from townlet.population.vectorized import VectorizedPopulation

ParameterPolicy = Literal["partial", "strict_complete"]
StatePolicy = Literal["fresh_target", "retain_compatible"]


@dataclass(frozen=True, slots=True)
class HeadMeaning:
    index: int
    action: str
    action_identity: str
    reward_identity: str


def _head_meanings(universe: CompiledUniverse, level_name: str, reward: str) -> tuple[HeadMeaning, ...]:
    """Bind each runtime slot to its own checked legality, commands, writes and movement."""
    level = universe.get_level(level_name)
    custom = resolve_values(
        {f"actions:{action.name}:": action for action in universe.actions.actions.custom_actions},
        operands={key: expr for key, expr in level.level_expressions.items() if key.startswith("actions:")},
    )
    catalog = level.interactions.items
    selectors = {}
    if catalog is not None:
        for selector in catalog.actions:
            selectors[selector.name] = selector
    movement = level.transition_schedule.movement_program
    heads = []
    for action in level.runtime_action_space.actions:
        if action.source == "custom":
            action_identity = identity((action, custom[f"actions:{action.name}:"]))
        elif action.source == "item":
            # The head selects an object and requests a named program. Providers and their
            # implementations may change across worlds, including the candidate groups in Expr.context.
            selector = selectors[action.name]
            where = selector.where
            action_identity = identity((action, selector.source, where.ast, where.type, where.rows, where.reads, selector.run))
        else:
            action_identity = identity(action)
        if movement is not None:
            # The attached functions are part of what the action does. Their programs hold no authored name.
            programs = [hook.program(action.id) for hook in (movement.move, movement.after_move)]
            action_identity = identity((action_identity, *programs))
        heads.append(HeadMeaning(action.id, action.name, action_identity, reward))
    return tuple(heads)


@dataclass(frozen=True, slots=True)
class TraitMembership:
    token_type: str
    name: str
    carriers: tuple[str, ...]


def _memberships(universe: CompiledUniverse, level_name: str) -> tuple[TraitMembership, ...]:
    """Describe published carriers once per declaration, independent of arena and tensor sizes."""
    level = universe.get_level(level_name)
    spec = level.token_spec
    carriers = published_trait_carriers(
        spec, deployed=level.settings.enabled_affordances, observable_effects=observable_effect_ids(universe.compiled_effect_catalog)
    )
    return tuple(
        TraitMembership(token_type, name, tuple(sorted({trait_entity(key) for _, key in carriers[token_type][name]})))
        for token_type, names in sorted(published_trait_names(spec).items())
        for name in names
    )


# A stable field name and an immutable value keep the transfer plan independent
# of both caller-owned declarations and the destination's eventual runtime.
type FieldValue = str | int | float | bool | None | tuple[FieldValue, ...]
type Meanings = tuple[tuple[str, FieldValue], ...]


def _movement_meanings(level: CompiledUniverse.LevelMetadata) -> dict[str, Any] | None:
    """The steps each action's attached functions run, in place of the names the author gave them."""
    movement = level.transition_schedule.movement_program
    if movement is None:
        return None
    hooks = {"move": movement.move, "after_move": movement.after_move}
    meanings: dict[str, Any] = {}
    for action in level.runtime_action_space.actions:
        programs = {name: hook.program(action.id) for name, hook in hooks.items()}
        meanings[action.name] = {
            name: None if program is None else [f"{step['set']} = {step['value']}" for step in program_steps(program)]
            for name, program in programs.items()
        }
    return meanings


def _meanings(pack: dict[str, Any], level: dict[str, Any], calls: Mapping[str, str], movement: dict[str, Any] | None) -> Meanings:
    """Read named assumptions from the *verified* level, without inferring any domain conventions.

    ``calls`` gives what each expression that calls a function of the pack stands for, by its site. That text
    takes the place of the authored one, so a change in a function is reported wherever it is felt.
    """
    fields: dict[str, FieldValue] = {}

    def member(path: str, key: str) -> str:
        # Identifiers read naturally. Quote arbitrary user-supplied labels.
        return f"{path}.{key}" if str(key).isidentifier() else f"{path}[{json.dumps(key)}]"

    def standing_for(site: str, value: Any) -> Any:
        return calls[site] if site in calls else value

    def visit(path: str, value: Any, site: str) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                visit(member(path, key), child, f"{site}{key}" if site.endswith(":") else f"{site}.{key}")
        elif isinstance(value, list | tuple):
            if any(isinstance(item, dict | list | tuple) for item in value):
                for index, item in enumerate(value):
                    visit(f"{path}.{index}", item, f"{site}[{index}]")
            else:
                fields[path] = tuple(standing_for(f"{site}[{index}]", item) for index, item in enumerate(value))
        else:
            fields[path] = standing_for(site, value)

    scope = f"levels/{level['level_name']}/"
    settings = level["level"]
    for key in ("active_temporal", "day_length", "episode"):
        visit("timing." + key, settings[key], "")
    for key in ("active_vision", "vision_range"):
        visit("observations." + key, settings[key], "")
    visit("stratum", pack["stratum"]["stratum"], "")
    visit("effects", pack["effects"], "effects:")
    if level["arena"] is not None:
        visit("observations.arena", level["arena"]["arena"], "")
    # A matching head can ask for the same program by name while its
    # providers implement different commands or run on different schedules.
    items = pack["items_catalog"]
    if items is not None:
        visit("items", {key: value for key, value in items.items() if key not in ("version", "item_types", "actions")}, "")
        visit(
            "items.actions",
            [{key: value for key, value in action.items() if key != "description"} for action in items["actions"]],
            "items:actions",
        )
        visit("items.order", [item["id"] for item in items["item_types"]], "")
        for index, item in enumerate(items["item_types"]):
            behavior = {key: value for key, value in item.items() if key not in ("id", "icon", "name", "description")}
            visit(member("items.item_types", item["id"]), behavior, f"items:item_types[{index}]")
    visit("items_appearance", level["items_appearance"], f"{scope}items_appearance:")
    progress = settings["progress_measure"]
    visit("progress_measure", progress, "")
    if progress is not None:
        visit(f"progress.{progress}", level["measures"]["measures"][progress], f"{scope}measures:{progress}")
    for key in ("enabled_affordances", "enabled_actions"):
        visit("bindings." + key, settings[key], "")
    for variable in pack["variables"]["declarations"]:
        name = variable["id"]
        described = {key: value for key, value in variable.items() if key != "description"}
        visit(f"variables.{name}", described, f"{variable_location_key(None, name)}:")
    for group in pack["groups"]["groups"]:
        name = group["name"]
        visit(f"bindings.groups.{name}", {k: group[k] for k in ("kind", "capacity", "identity")}, "")
        for state in group["members"]:
            described = {key: value for key, value in state.items() if key != "description"}
            visit(f"observations.{name}.{state['id']}", described, f"{variable_location_key(None, state['id'])}:")
    for name, traits in (
        ("variables", pack["variables"]["traits"]),
        ("groups", pack["groups"]["traits"]),
        ("members", pack["groups"]["member_traits"]),
    ):
        visit(f"traits.{name}", {trait: sorted(carriers) for trait, carriers in traits.items()}, "")
    visit("bindings.slots", level["identity_keys"], "")
    visit("bindings.degradations", level["binding_degradations"], "")
    for row in level["token_spec"]["types"]:
        visit("bindings.types." + row["type_name"], {k: row[k] for k in ("capacity", "payload_features")}, "")
    for key in ("encoder", "memory", "head"):
        visit("brain." + key, level["brain"][key], "")
    for action in level["runtime_action_space"]["actions"]:
        visit(f"actions.{action['id']}", {k: v for k, v in action.items() if k not in ("description", "icon")}, "")
    for index, command in enumerate(pack["actions"]["actions"]["custom_actions"]):
        described = {key: value for key, value in command.items() if key != "description"}
        visit(f"commands.{index}", described, f"actions:{command['name']}:")
    visit("movement", movement, "")
    if level["terminals"] is not None:
        visit("terminals.terminals", level["terminals"]["terminals"], f"{scope}terminals:")
    for key in ("rules", "affordances", "drive", "learner", "practice"):
        visit(key, level[key], f"{scope}{key}:")
    return tuple(sorted(fields.items()))


@dataclass(frozen=True, slots=True)
class MeaningChange:
    field: str
    change: Literal["added", "removed", "changed"]
    before: FieldValue
    after: FieldValue


def _changes(source: TransferIdentity, target: TransferIdentity) -> tuple[MeaningChange, ...]:
    before, after = dict(source.meanings), dict(target.meanings)
    return tuple(
        MeaningChange(
            name, "added" if name not in before else "removed" if name not in after else "changed", before.get(name), after.get(name)
        )
        for name in sorted(before.keys() | after.keys())
        if name not in before or name not in after or before[name] != after[name]
    )


#: Where the plan holds each curiosity setting.
_CURIOSITY = "learner.intrinsic."
#: These never decide a transfer by themselves, so a long list must not hide them from the operator.
_LISTED_FIRST = (_CURIOSITY, "timing.day_length")
_LISTED_CHANGES = 20
_LISTED_WIDTH = 100


def describe_changes(changes: tuple[MeaningChange, ...], *, full: str | None) -> str:
    """The changed meanings as an operator reads them, one to a line. ``full`` says where the whole list is, if it is kept."""
    if not changes:
        return "No declared meaning changed between the donor and the recipient."

    def shown(value: FieldValue) -> str:
        text = json.dumps(value, ensure_ascii=False)
        if len(text) > _LISTED_WIDTH:
            text = f"{text[:_LISTED_WIDTH]}..."
        return text

    lines = [f"{len(changes)} declared meaning{'s' if len(changes) > 1 else ''} changed between the donor and the recipient:"]
    first = [entry for entry in changes if entry.field.startswith(_LISTED_FIRST)]
    rest = [entry for entry in changes if not entry.field.startswith(_LISTED_FIRST)]
    listed = [*first, *rest][: max(_LISTED_CHANGES, len(first))]
    for entry in listed:
        if entry.change == "added":
            lines.append(f"  {entry.field}: added as {shown(entry.after)}")
        elif entry.change == "removed":
            lines.append(f"  {entry.field}: removed, was {shown(entry.before)}")
        else:
            before, after = shown(entry.before), shown(entry.after)
            lines.append(f"  {entry.field}: {before} -> {after}")
            if before == after:
                lines[-1] += " (they differ beyond this point)"
    if len(changes) > len(listed):
        lines.append(f"  and {len(changes) - len(listed)} more")
        if full is not None:
            lines[-1] += f", all listed under meaning_changes in {full}"
    return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class TransferIdentity:
    execution: str
    universe_identity: str
    layout_hash: str
    level: str
    schema_hash: str
    schema_versions: tuple[str, str]
    brain_hash: str
    heads: tuple[HeadMeaning, ...]
    roster: tuple[str, ...]
    #: Per tabled type, the identity key of each learned slot-table row, in row order.
    identity_keys: tuple[tuple[str, tuple[IdentityKey, ...]], ...]
    #: Per published type that carries traits, the trait names it holds a vector for.
    trait_names: tuple[tuple[str, tuple[str, ...]], ...]
    groups: tuple[tuple[GroupKind, str, GroupIdentity], ...]
    trait_memberships: tuple[TraitMembership, ...]
    #: The level's day in ticks, None without a clock.
    day_length: int | None
    #: The drive terms that read it, by id. Without one, another day length says nothing about the scores.
    clocked_terms: tuple[str, ...]
    #: Whether curiosity could add to what this level paid.
    pays_novelty: bool
    meanings: Meanings

    @classmethod
    def from_universe(cls, universe: CompiledUniverse, level_name: str) -> TransferIdentity:
        identity, _ = cls._validated(universe, level_name)
        return identity

    @classmethod
    def _validated(cls, universe: CompiledUniverse, level_name: str) -> tuple[TransferIdentity, CompiledUniverse]:
        payload = universe.to_dict()
        # Run the compiler owner's coherent import on precisely the bytes being described.
        universe = CompiledUniverse.from_dict(payload)
        name = level_name
        level = payload["all_levels"][name]
        selected = universe.get_level(name)
        brain = selected.brain
        if brain.encoder.type != "token_set":
            raise ValueError(f"transfer requires brain.encoder.type='token_set', got {brain.encoder.type!r}")
        heads = _head_meanings(universe, name, transferred_reward_identity(selected))
        spec = level["token_spec"]
        token_spec = selected.token_spec
        calls = {site: text for site, (text, _) in function_calls(universe, selected).items()}
        metadata: dict[str, Any] = {}
        attach_universe_metadata(metadata, universe, name)
        identity = cls(
            universe.resume_hash_for_level(name),
            canonical_hash(metadata),
            level["layout_hash"],
            name,
            level["token_type_schema_hash"],
            (spec["transport_version"], spec["encoding_version"]),
            level["brain_hash"],
            heads,
            tuple(t["type_name"] for t in spec["types"] if t["capacity"]),
            tuple(sorted(identity_table_keys(token_spec).items())),
            tuple(sorted(published_trait_names(token_spec).items())),
            tuple(sorted((g.kind, g.name, g.identity) for g in universe.group_table(name).groups)),
            _memberships(universe, name),
            selected.settings.day_length,
            clocked_terms(universe, selected),
            pays_novelty(selected),
            _meanings(payload, level, calls, _movement_meanings(selected)),
        )
        return identity, universe


@dataclass(frozen=True, slots=True)
class TransferProvenance:
    path: Path
    run_id: str
    sequence: int
    next_episode: int
    execution_identity: str
    parameter_digest: str
    logical_db: Path
    publication_digest: str


def parameter_digest(state: Mapping[str, torch.Tensor]) -> str:
    """Bind the loaded parameter snapshot, including omissions, independently of its pathname."""
    entries = []
    for name, value in sorted(state.items()):
        if value.layout != torch.strided or value.is_meta or not value.is_floating_point():
            raise ValueError(f"unsupported transfer parameter storage for {name!r}")
        raw = value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy()
        entries.append([name, str(value.dtype), list(value.shape), hashlib.sha256(memoryview(raw)).hexdigest()])
    return canonical_hash(entries)


def _emit_transfer_projection(run_id: str, expected_digest: str) -> None:
    """Decode one authenticated input in an isolated interpreter with a private torch registry."""
    snapshot = io.BytesIO(sys.stdin.buffer.read())
    if hashlib.sha256(snapshot.getbuffer()).hexdigest() != expected_digest:
        raise ValueError("worker received different bytes from the selected publication")
    checkpoint = read_checkpoint(snapshot, device=torch.device("cpu"))
    boundary = _validate_source(checkpoint, run_id=run_id)
    # The parent checks the full execution contract against the compiled donor.
    fields = {"level_name", "action_dim", "agent_state_names", "run_identity", "command_draw_domain", "expression_semantics"}
    header = {k: v for k, v in checkpoint.items() if k in fields or k.endswith("_hash")}
    header["execution_identity"] = checkpoint["native_boundary"]["world_state"]["execution_identity"]
    # Only the saved target policy describes transferred head units. Running
    # statistics remain local to each learner and never leave the decoder.
    transform = checkpoint["population_state"]["reward_transform"]
    if type(transform) is not dict or set(transform) != {"policy", "scale"} or type(transform["policy"]) is not dict:
        raise ValueError("Malformed donor reward_transform")
    header["reward_transform"] = canonical_hash(transform["policy"])
    projection = (header, checkpoint["population_state"]["q_network"], boundary.checkpoint_sequence, boundary.next_episode)
    torch.save(projection, sys.stdout.buffer)


@dataclass(frozen=True, slots=True, init=False, eq=False)
class TransferArtifact:
    """An owned parameter snapshot extracted from a verified, selected-run local checkpoint.

    The source level is read on the checkpoint's recorded run seed, so a source launched with a
    seed override transfers from the pack it was launched from.
    """

    provenance: TransferProvenance
    identity: TransferIdentity
    _parameters: Mapping[str, torch.Tensor]
    _family_hashes: Mapping[str, str | None]
    _interface_digest: str

    def __init__(self, path: Path, *, source_db: Path, source_run_id: str, source_universe: CompiledUniverse, source_level: str) -> None:
        # The caller identifies a trusted run history independently of the proposed checkpoint.
        logical_db = source_db.resolve(strict=True)
        run = read_training_run(logical_db)
        if run.run_id != source_run_id:
            raise ValueError("transfer history belongs to another source run")
        path = path.resolve(strict=True)
        expected_sequence, expected_episode = filename_boundary(path)
        if path != checkpoint_path(path.parent.parent, run_id=run.run_id, sequence=expected_sequence, next_episode=expected_episode):
            raise ValueError("transfer source is not a canonical publication of this run")
        with _demo_checkpoint_lock(path.parent, operation=fcntl.LOCK_SH):
            publication_digest = digest_identity(_digest_path(path).read_text(encoding="utf-8").strip(), "publication digest")
            snapshot = path.read_bytes()
            if hashlib.sha256(snapshot).hexdigest() != publication_digest:
                raise ValueError(f"transfer publication digest disagrees with checkpoint bytes: {path}. {_DIGEST_LIMIT}")
        package_root = str(Path(__file__).resolve().parents[2])
        entry = "import runpy,sys\nsys.path.insert(0,sys.argv.pop(1))\nrunpy.run_module('townlet.training.transfer', run_name='__main__')"
        command = [sys.executable, "-I", "-c", entry, package_root, run.run_id, publication_digest]
        process = subprocess.run(command, input=snapshot, capture_output=True, check=False)
        if process.returncode:
            raise ValueError(f"restricted checkpoint decoding failed: {process.stderr.decode(errors='replace').strip()}")
        checkpoint, state, sequence, next_episode = torch.load(io.BytesIO(process.stdout), weights_only=True, map_location="cpu")
        if (sequence, next_episode) != (expected_sequence, expected_episode):
            raise ValueError("transfer checkpoint boundary disagrees with filename sequence or next episode")
        # The child verified the publication, so its recorded seed is the source run's. Read the
        # source level on it: the source pack's declared seed does not gate the checkpoint.
        source_universe = follow_checkpoint_seed(checkpoint, source_universe, source_level)
        identity, source_universe = TransferIdentity._validated(source_universe, source_level)
        expected: dict[str, Any] = {}
        attach_universe_metadata(expected, source_universe, source_level)
        execution = checkpoint["execution_identity"]
        level = source_universe.get_level(identity.level)
        seed = level.run.identity.seed
        world_identity = world_execution_identity(identity.execution, run.world_roster, seed)
        if any(checkpoint[k] != v for k, v in expected.items()) or execution != world_identity:
            raise ValueError("transfer checkpoint does not identify the declared source universe and effective brain")
        if checkpoint["reward_transform"] != canonical_hash(level.learner.reward_transform.model_dump(mode="json")):
            raise ValueError("Donor reward_transform differs from the compiled source learner")
        if (
            not isinstance(state, Mapping)
            or not state
            or any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in state.items())
        ):
            raise ValueError("transfer source lacks an online network parameter mapping")
        provenance = TransferProvenance(
            path=path,
            run_id=source_run_id,
            sequence=sequence,
            next_episode=next_episode,
            execution_identity=execution,
            parameter_digest=parameter_digest(state),
            logical_db=logical_db,
            publication_digest=publication_digest,
        )
        object.__setattr__(self, "identity", identity)
        object.__setattr__(self, "_interface_digest", canonical_hash(asdict(identity)))
        object.__setattr__(self, "provenance", provenance)
        object.__setattr__(self, "_parameters", MappingProxyType(dict(state)))
        transfer_hashes = {
            field.key: checkpoint[field.key]
            for level in (False, True)
            for field in checkpoint_fields(level)
            if field.role is Role.GATES_TRANSFER
        }
        object.__setattr__(self, "_family_hashes", MappingProxyType(transfer_hashes))


@dataclass(frozen=True, slots=True)
class HeadDisposition:
    index: int
    source: HeadMeaning | None
    target: HeadMeaning | None
    disposition: Literal["matched", "action_mismatch", "reward_mismatch", "action_and_reward_mismatch"]


class TransferCompatibilityError(ValueError):
    def __init__(self, message: str, heads: tuple[HeadDisposition, ...], changes: tuple[MeaningChange, ...]) -> None:
        super().__init__(f"{message}\n{describe_changes(changes, full=None)}")
        self.heads = heads
        self.meaning_changes = changes


@dataclass(frozen=True, slots=True)
class PreparedTransfer:
    """Off-side target-shaped online network and the exact parameter decision."""

    online: torch.nn.Module
    parameters: TokenRosterReport
    target: TransferIdentity
    heads: tuple[HeadDisposition, ...]
    meaning_changes: tuple[MeaningChange, ...]


@dataclass(frozen=True, slots=True)
class StateDisposition:
    owner: str
    disposition: Literal["retained", "reset", "recopied"]
    reason: str


@dataclass(frozen=True, slots=True)
class GroupChange:
    kind: GroupKind
    name: str
    before: GroupIdentity | None
    after: GroupIdentity | None


@dataclass(frozen=True, slots=True)
class TraitChange:
    token_type: str
    name: str
    added: tuple[str, ...]
    removed: tuple[str, ...]


class _ReportEncoder(json.JSONEncoder):
    def default(self, value: object) -> object:
        # asdict would try to deepcopy the roster report's read-only mappings.
        if is_dataclass(value):
            return {field.name: getattr(value, field.name) for field in fields(value)}
        if isinstance(value, Mapping):
            return dict(value)
        if isinstance(value, Path):
            return str(value)
        return super().default(value)


@dataclass(frozen=True, slots=True)
class TransferReport:
    provenance: TransferProvenance
    source: TransferIdentity
    target: TransferIdentity
    heads: tuple[HeadDisposition, ...]
    parameters: TokenRosterReport
    parameter_policy: ParameterPolicy
    state_policy: StatePolicy
    state: tuple[StateDisposition, ...]
    meaning_changes: tuple[MeaningChange, ...] = field(init=False)
    #: The changed settings of ``learner.intrinsic``, which ``meaning_changes`` holds among the others.
    curiosity_changes: tuple[MeaningChange, ...] = field(init=False)
    #: Whether the donor's own payments could include novelty, so that its scores do.
    inherits_novelty: bool = field(init=False)
    group_changes: tuple[GroupChange, ...] = field(init=False)
    trait_changes: tuple[TraitChange, ...] = field(init=False)

    def encode(self) -> str:
        """Serialise the verified plan for inspection before installation and recording after it."""
        return json.dumps(self, cls=_ReportEncoder, allow_nan=False)

    def describe(self, *, full: str) -> str:
        """The plan as an operator reads it. ``full`` says where the whole report is."""
        text = describe_changes(self.meaning_changes, full=full)
        if self.inherits_novelty:
            text += "\nThe donor was paid for novelty, so the inherited scores include past novelty payments."
        return text

    def __post_init__(self) -> None:
        changed = _changes(self.source, self.target)
        object.__setattr__(self, "meaning_changes", changed)
        object.__setattr__(self, "curiosity_changes", tuple(entry for entry in changed if entry.field.startswith(_CURIOSITY)))
        object.__setattr__(self, "inherits_novelty", self.source.pays_novelty)
        # A shared selector or a trait vector can carry intact while the declarations
        # it represents change. These differences do not change strict_complete.
        before = {(kind, name): mode for kind, name, mode in self.source.groups}
        after = {(kind, name): mode for kind, name, mode in self.target.groups}
        changes = tuple(
            GroupChange(*key, before.get(key), after.get(key))
            for key in sorted(before.keys() | after.keys())
            if before.get(key) != after.get(key)
        )
        source = defaultdict(set, {(m.token_type, m.name): set(m.carriers) for m in self.source.trait_memberships})
        target = defaultdict(set, {(m.token_type, m.name): set(m.carriers) for m in self.target.trait_memberships})
        traits: list[TraitChange] = []
        for pair in sorted(source.keys() | target.keys()):
            old = source[pair]
            new = target[pair]
            if old != new:
                traits.append(TraitChange(*pair, tuple(sorted(new - old)), tuple(sorted(old - new))))
        object.__setattr__(self, "group_changes", changes)
        object.__setattr__(self, "trait_changes", tuple(traits))


def _clock_readers(source: TransferIdentity, target: TransferIdentity) -> tuple[str, ...]:
    """The drive terms of either side that a different day length changes, or none when the day is the same."""
    if source.day_length == target.day_length:
        return ()
    return tuple(dict.fromkeys((*source.clocked_terms, *target.clocked_terms)))


def _heads(source: TransferIdentity, target: TransferIdentity) -> tuple[HeadDisposition, ...]:
    result = []
    clocked = bool(_clock_readers(source, target))
    for index, (left, right) in enumerate(zip_longest(source.heads, target.heads)):
        if left is None or right is None:
            result.append(HeadDisposition(index, left, right, "action_mismatch"))
            continue
        action = left.action_identity != right.action_identity
        reward = any((clocked, left.reward_identity != right.reward_identity))
        outcome: Literal["matched", "action_mismatch", "reward_mismatch", "action_and_reward_mismatch"]
        if action and reward:
            outcome = "action_and_reward_mismatch"
        elif action:
            outcome = "action_mismatch"
        elif reward:
            outcome = "reward_mismatch"
        else:
            outcome = "matched"
        result.append(HeadDisposition(index, left, right, outcome))
    return tuple(result)


def prepare_transfer(
    source: TransferArtifact, universe: CompiledUniverse, level_name: str, online: torch.nn.Module, *, parameter_policy: ParameterPolicy
) -> PreparedTransfer:
    """Compare the verified identities, then stage the T28 parameter load on a target-owned copy."""
    if not isinstance(source, TransferArtifact):
        raise TypeError("transfer requires a verified TransferArtifact")
    target, universe = TransferIdentity._validated(universe, level_name)
    assert_checkpoint_transfer_families(source._family_hashes, universe, level_name)
    origin = source.identity
    if canonical_hash(asdict(origin)) != source._interface_digest:
        raise ValueError("transfer source interface differs from the verified donor declarations")
    heads = _heads(origin, target)
    changes = _changes(origin, target)
    if (origin.schema_versions, origin.schema_hash) != (target.schema_versions, target.schema_hash):
        raise TransferCompatibilityError("token type schema or encoding version mismatch", heads, changes)
    if origin.brain_hash != target.brain_hash:
        raise TransferCompatibilityError("brain encoder, memory or head mismatch", heads, changes)
    if any(h.disposition != "matched" for h in heads):
        differences = ", ".join(
            f"{h.index}={h.disposition} ({h.source.action if h.source else 'absent'} -> {h.target.action if h.target else 'absent'})"
            for h in heads
            if h.disposition != "matched"
        )
        message = f"incompatible action/reward head semantics: {differences}"
        if readers := _clock_readers(origin, target):
            message += (
                f". The day length changed from {origin.day_length} to {target.day_length}, "
                f"and these drive terms read it: {', '.join(readers)}"
            )
        raise TransferCompatibilityError(message, heads, changes)
    # Clone first so a subsequent change to artifact tensors cannot race the checked copy.
    weights = {k: v.detach().clone() for k, v in source._parameters.items()}
    if parameter_digest(weights) != source.provenance.parameter_digest:
        raise ValueError("transfer parameter digest disagrees with the source publication")
    staged = copy.deepcopy(online)
    # Learned slot-table rows carry by identity key and trait vectors by name, whatever the slots.
    parameters = load_token_network_state_by_type_with_policy(
        staged,
        weights,
        parameter_policy=parameter_policy,
        source_keys=dict(origin.identity_keys),
        target_keys=dict(target.identity_keys),
        source_traits=dict(origin.trait_names),
        target_traits=dict(target.trait_names),
    )
    if any(not torch.isfinite(p).all().item() for p in staged.parameters()):
        raise ValueError("nonfinite staged transfer parameters")
    return PreparedTransfer(staged, parameters, target, heads, changes)


def transfer_artifact(
    target: VectorizedPopulation, source: TransferArtifact, *, parameter_policy: ParameterPolicy, state_policy: StatePolicy
) -> TransferReport:
    """Apply an explicit transfer using the receiver's settled-boundary authority."""
    if parameter_policy not in ("partial", "strict_complete"):
        raise ValueError(f"unknown transfer parameter policy {parameter_policy!r}")
    if state_policy not in ("fresh_target", "retain_compatible"):
        raise ValueError(f"unknown transfer state policy {state_policy!r}")
    if not isinstance(source, TransferArtifact):
        raise TypeError("transfer requires a verified TransferArtifact")
    return target.apply_artifact_transfer(source, parameter_policy=parameter_policy, state_policy=state_policy)


if __name__ == "__main__":
    try:
        _emit_transfer_projection(sys.argv[1], sys.argv[2])
    except ValueError as refusal:
        # The parent shows this text. A refused file needs its reason, not this process's traceback.
        sys.exit(str(refusal))
