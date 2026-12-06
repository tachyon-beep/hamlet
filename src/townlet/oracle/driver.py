"""The injected current-protocol trace producer for the differential harness.

The harness runs this file by path against its declared current source tree.
The producer stays independent of the harness package and owns one disposable
manual physical session for each invocation.

The output uses format-version-4 arrays. Its metadata includes the scenario
policy and world order alongside the run parameters and source provenance.

--pack-root exists because the oracle pins CODE and must also pin its INPUTS
(hamlet-2090c9f16d). Every pack DTO is extra="forbid", so a key added to a
live pack makes the frozen oracle reject it at Stage 1 and every cell crashes
for a schema reason rather than yielding a verdict. Each side therefore
resolves the SAME logical --pack against its OWN root. --pack stays logical
because it is part of RunParams, which compare_traces requires to be equal
across sides; the resolved root is recorded beside code_root instead, where
it is reported but never compared.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

import townlet
from townlet.config.world_roster import WorldRosterDeclaration, exact_integer
from townlet.determinism import seed_all
from townlet.environment.vectorized_env import VectorizedHamletEnv, WorldReceiptIssuer
from townlet.exploration.scoped_curiosity import CuriosityBank
from townlet.exploration.world_curiosity_state import WorldCuriosityDescriptor
from townlet.universe.compiled import CompiledUniverse
from townlet.universe.compiler import UniverseCompiler

TRACE_FORMAT_VERSION = 4
SCENARIO_POLICY = "legal-actions-exact-horizon-v1"


def collect_provenance_hashes(universe: CompiledUniverse, level_metadata: CompiledUniverse.LevelMetadata) -> dict[str, str | None]:
    """Collect shared and selected-level ``*_hash`` provenance fields.

    Reflection rather than a hardcoded list lets each side report its own hash
    surface. The selected level is authoritative for per-level hashes; shared
    experiment hashes remain on the outer compiled universe.
    """
    shared_hashes = {field.name: getattr(universe, field.name) for field in dataclasses.fields(universe) if field.name.endswith("_hash")}
    selected_level_hashes = {
        field.name: getattr(level_metadata, field.name) for field in dataclasses.fields(level_metadata) if field.name.endswith("_hash")
    }
    return shared_hashes | universe.family_hashes | selected_level_hashes | level_metadata.family_hashes


def run_trace(
    *,
    pack: str,
    pack_root: str,
    level: str,
    num_agents: int,
    world_ids: tuple[str, ...],
    scenario_policy: str,
    steps: int,
    seed: int,
    device: str,
    out: Path,
    actions_path: Path | None = None,
) -> None:
    """Trace one episode for exactly the requested number of physical vectors.

    Seeded mode draws once per active lane in lane order from ascending legal
    action IDs, using a separate CPU generator. Terminal lanes carry WAIT
    transport values. Scripted mode preserves each vector verbatim and refuses
    illegal active-lane actions. Both modes refuse an early all-terminal trace.
    """
    if scenario_policy != SCENARIO_POLICY:
        raise ValueError(f"unsupported oracle scenario policy {scenario_policy!r}")
    exact_integer(steps, 1, "steps")
    exact_integer(seed, 0, "seed")
    roster = WorldRosterDeclaration(world_ids)
    if len(roster.world_ids) != num_agents:
        raise ValueError("world IDs must specify each agent lane in order")
    torch_device = torch.device(device)
    if torch_device.type == "cuda" and torch_device.index is None:
        torch_device = torch.device("cuda", torch.cuda.current_device())
    pack_directory = Path(pack_root).resolve()
    logical_pack = Path(pack)
    resolved_pack = (pack_directory / logical_pack).resolve()
    if logical_pack.is_absolute() or not resolved_pack.is_relative_to(pack_directory):
        raise ValueError("oracle pack must resolve inside its declared pack root")
    universe = UniverseCompiler().compile(resolved_pack, primary_level=level, use_cache=False)
    level_metadata = universe.get_level(level)
    seed_all(seed)
    env = VectorizedHamletEnv(
        universe=universe,
        level_name=level,
        num_agents=num_agents,
        device=torch_device,
        world_roster=roster,
        training_seed=seed,
        lane_world_ids=roster.world_ids,
    )

    scripted: np.ndarray | None = None
    if actions_path is not None:
        with np.load(actions_path, allow_pickle=False) as data:
            if "actions" not in data:
                raise ValueError(f"actions file {actions_path} has no 'actions' array")
            scripted = np.asarray(data["actions"])
        if scripted.shape != (steps, num_agents):
            raise ValueError(f"actions shape {scripted.shape} != declared (steps={steps}, num_agents={num_agents})")
        if not np.issubdtype(scripted.dtype, np.integer):
            raise ValueError(f"actions dtype {scripted.dtype} is not integer")
        if scripted.min() < 0 or scripted.max() >= env.action_dim:
            raise ValueError(
                f"actions contain values outside [0, action_dim={env.action_dim}): " f"min={int(scripted.min())}, max={int(scripted.max())}"
            )

    policy = universe.exploration_policy_for_level(level)
    descriptor = WorldCuriosityDescriptor.from_policy(
        policy, world_ids=roster.world_ids, observation_dim=env.observation_dim, action_dim=env.action_dim, training_seed=seed
    )
    bank = CuriosityBank(
        policy=policy,
        descriptor=descriptor,
        device=env.device,
        validate_accepted_episode=env.validate_accepted_episode,
        issuer_factory=lambda owner: WorldReceiptIssuer(owner=owner),
        report_allocation=lambda estimate: None,
    )
    # The local controller owns its physical population. The BANK owns its
    # activation receipt. No learning events or completion receipts are issued.
    controller = object()
    population_issuer = WorldReceiptIssuer(owner=controller)
    roles = dict.fromkeys(
        ("population", "curriculum", "exploration", "network", "optimizer", "scheduler", "replay", "selection"), controller
    )
    roles["curiosity"] = bank
    authority = env.bind_boundary_authority(owner=controller, role_owners=roles)
    session = env.bind_manual_execution(population_owner=controller)
    release = env.install_boundary_release(authority.bootstrap())
    reset = env.reset(reservation=env.prepare_episode(batch_episode=0, release=release))
    observation: torch.Tensor = reset.observation
    accepted = reset.accepted
    obs_frames = [observation.cpu().numpy().copy()]
    reward_frames: list[np.ndarray] = []
    done_frames: list[np.ndarray] = []
    action_frames: list[np.ndarray] = []
    action_rng = torch.Generator(device="cpu").manual_seed(seed)
    try:
        env.activate_episode(
            accepted=accepted,
            population_receipt=population_issuer.issue(kind="activation", payload={"accepted": accepted}),
            curiosity_receipt=bank.begin_episode(accepted=accepted),
        )
        for index in range(steps):
            active = ~env.dones
            if not bool(active.any()):
                raise ValueError(f"all worlds finished before requested step {index + 1} of {steps}")
            legal = env.get_action_masks()
            if scripted is None:
                selected = []
                for lane, is_active in enumerate(active.tolist()):
                    if not is_active:
                        selected.append(env.action_ids["WAIT"])
                        continue
                    allowed = legal[lane].nonzero().flatten().cpu()
                    choice = torch.randint(0, allowed.numel(), (), generator=action_rng)
                    selected.append(int(allowed[choice]))
                actions = torch.tensor(selected, dtype=torch.int64, device=env.device)
            else:
                actions = torch.from_numpy(scripted[index].astype(np.int64)).to(env.device)
                rejected = (active & ~legal.gather(1, actions[:, None]).flatten()).nonzero().flatten().tolist()
                if rejected:
                    lane = rejected[0]
                    raise ValueError(
                        f"illegal scripted action at step {index + 1}, "
                        f"lane {lane} ({roster.world_ids[lane]!r}), action {int(actions[lane])}"
                    )
            result = session.step(accepted=accepted, actions=actions)
            action_frames.append(actions.cpu().numpy().copy())
            obs_frames.append(result.observations.cpu().numpy().copy())
            reward_frames.append(result.rewards.cpu().numpy().copy())
            done_frames.append(result.dones.cpu().numpy().copy())
    except BaseException as error:
        for quarantine in (env.abandon_episode, bank.quarantine_episode):
            try:
                quarantine(accepted=accepted, reason="runtime_failure")
            except Exception as cleanup_error:
                error.add_note(f"episode quarantine failed: {cleanup_error!r}")
        raise

    meta = {
        "format_version": TRACE_FORMAT_VERSION,
        "scenario_policy": scenario_policy,
        "world_ids": list(roster.world_ids),
        "params": {
            "pack": pack,
            "level": level,
            "num_agents": num_agents,
            "steps": steps,
            "seed": seed,
            "device": device,
        },
        "hashes": collect_provenance_hashes(universe, level_metadata),
        # The resolved src root this process actually imported townlet from —
        # derived from the imported package itself, NOT from __file__ of this
        # driver script (which is the same injected new-tree file on both
        # sides regardless of which PYTHONPATH was set). Lets the harness
        # detect a PYTHONPATH injection that silently failed to take effect
        # (FIX 5): if it did, both sides would import the same working-tree
        # townlet and every cell would trivially — and falsely — AGREE.
        "code_root": str(Path(townlet.__file__).resolve().parent.parent),
        # The pack root this side actually read its config from. Sibling of
        # code_root and, like it, excluded from compare_traces: the two sides
        # resolve different roots BY DESIGN once a pack-schema divergence is
        # declared. Recorded so the choice is never silent.
        "pack_root": str(pack_directory),
        "action_source": (
            "seeded-random" if scripted is None else "scripted:" + hashlib.sha256(scripted.astype(np.int64).tobytes()).hexdigest()[:16]
        ),
    }
    np.savez_compressed(
        out,
        obs=np.stack(obs_frames).astype(np.float32),
        rewards=np.stack(reward_frames).astype(np.float32),
        dones=np.stack(done_frames).astype(bool),
        actions=np.stack(action_frames).astype(np.int64),
        meta=np.array(json.dumps(meta)),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Produce one differential-harness trace.")
    parser.add_argument("--pack", required=True, help="logical pack path, resolved against --pack-root")
    parser.add_argument("--pack-root", required=True, help="this side's config root (the oracle side reads frozen fixtures)")
    parser.add_argument("--level", required=True)
    parser.add_argument("--num-agents", type=int, required=True)
    parser.add_argument("--world-id", action="append", required=True, help="authored world ID, repeat in lane order")
    parser.add_argument("--scenario-policy", choices=(SCENARIO_POLICY,), required=True)
    parser.add_argument("--steps", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", required=True, choices=("cpu", "cuda"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--actions", type=Path, default=None, help="npz with an 'actions' array to replay verbatim (scripted mode)")
    args = parser.parse_args(argv)
    try:
        run_trace(
            pack=args.pack,
            pack_root=args.pack_root,
            level=args.level,
            num_agents=args.num_agents,
            world_ids=tuple(args.world_id),
            scenario_policy=args.scenario_policy,
            steps=args.steps,
            seed=args.seed,
            device=args.device,
            out=args.out,
            actions_path=args.actions,
        )
    except Exception:  # noqa: BLE001 — boundary: full traceback to stderr, nonzero exit
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
