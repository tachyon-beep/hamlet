# Townlet — High-Level Design

Document date: 2026-08-24
Status: **Current** (reviewed 2026-08-24) — part of the six-document HLD set.

This is the top of the architecture tree. It is the reset artifact after the 2026 recovery:
the prior `docs/architecture/` corpus (~16 top-level documents plus an `hld/` tree, most of it
design-era 2025-11 carrying false "Approved for Implementation" status lines) was archived
wholesale to `internal/docs/architecture-archive/`. **The archive is history, not record.** Where this
document and an archived one disagree, this one wins; where this document and `README.md`
disagree, README wins; where either disagrees with `src/townlet/`, the source wins.

---

## 1. What Townlet is

Townlet is **a rapid DRL experimentation framework for game designers**. A deep
reinforcement-learning substrate expressed as configuration: an environment — variables,
observation layout, substrate topology, affordances, effects, items, reward function, network
architecture — is written in YAML, compiled into one frozen hash-carrying `CompiledUniverse`,
and executed GPU-natively against torch tensors.

**The point is authoring.** Someone with an idea for a mechanic should be able to turn it into a
running, trainable, reproducible RL environment by writing config — no environment subclass, no
observation-tensor plumbing, no reward-function code. Every subsystem in this document exists to
move a category of "you must write Python for this" into "you can declare this."

**The design test**: *can a designer express this in a config pack?* If the answer is "only by
editing Python", that is a product defect, not a shortcut — and it is the defect worth fixing,
not the symptom that surfaced it. Prefer declarative surface over engine special-casing, even
when the special case is smaller. **Never branch on a variable's name.**
The engine holds a *role*; the author binds the *referent*. `curriculum.day_length:
{period_of: day_phase}` is the in-tree model of that rule: the engine needs a day length, and the
author names the declared clock variable whose period it is.

The survival worlds in `configs/default_curriculum` — eight meters, fourteen declared
affordances and per-level grid arenas — are the **first-class demonstration of the idea,
not the product**. Their content must not harden into the framework.

---

## 2. The three compiled subsystems

The compiled target has three major declarative subsystems, distinguished by the question each
answers. All three compile through one pipeline into one artifact.

| subsystem | question | authored in (current convention) | doc |
| --- | --- | --- | --- |
| **Strata** | *Where can things be?* — space itself | `stratum.yaml` and level `arena.yaml` | `STRATA.md` |
| **UAC** — Universe as Code | *What exists, and how does it change?* | the rest of the pack | `UAC.md` |
| **BAC** — Brain as Code | *How do agents think?* | `brain.yaml` | `BAC.md` |

Historically (UAC v2.5, 2025-11) "Universe as Code" meant *strata + world config* as one blob.
Strata is now promoted out as its own subsystem — space is a different kind of declaration from
world rules, compiled against a different DTO — and UAC names the world-rules layer.

**UAC's ABI is VFS.** The Variable & Feature System is the typed state / observation /
transition contract that everything in UAC compiles down to: bars are variables, observations
are typed tokens built from exposed variables, effects and affordances read and write variables,
transitions are VTC programs over variables, rewards read variables. There is no second ontology
underneath. See `VFS.md`.

---

## 3. Strata — the space subsystem (summary)

**Full treatment: `STRATA.md`.** Strata declares space itself: which substrate family exists
(`grid` — 2D `square` or 3D `cubic`; `gridnd`; `continuous`; `continuousnd`; `aspatial`), how
cells connect, what happens at the edges (`clamp` / `wrap` / `bounce` / `sticky`), how distance
is measured (`manhattan` / `euclidean` / `chebyshev`), and how position enters the observation
(`relative` / `scaled` / `absolute`). It is authored once per pack in `stratum.yaml`
(`SubstrateConfig` / `StratumConfig` in `src/townlet/config/stratum_config.py`), read only from
the pack root, and therefore shared by every level — which is exactly what makes allocated
observation width identical across a pack's levels, and cross-level checkpoint transfer real.

Two seams matter at this altitude, and both are *composed* rather than constant. The **action
vocabulary** is substrate movement actions (a function of substrate type *and* declared
parameters such as `diagonals`) plus custom actions from `actions.yaml`, under a fixed ordering
contract — movement, then `INTERACT`, then custom actions in authored order, then item actions
(`WAIT` is a custom action on most substrates; `STRATA.md` §5). The **observation
seam** is the five-member shape contract on `SpatialSubstrate` (`src/townlet/substrate/base.py`):
the compiler asks the substrate instance for every spatial width and derives none itself.
`STRATA.md` carries the substrate family table, the three POMDP gates, and the corrections to
CLAUDE.md's action-count and POMDP-support tables.

---

## 4. UAC and BAC in one paragraph each

**UAC** is the world-rules layer: variables and their bounds and normalization, observation
exposure, items, effects, affordances and their costs and multi-tick semantics, the action
vocabulary, compiled transitions (VTC), terminal conditions, and rewards. It compiles to VFS.
**DAC** — Drive as Code, the declarative reward system authored in each level's `drive.yaml` and
lowered by the compiler to a per-level reward program of checked expressions
(`src/townlet/universe/compilers/rewards.py`) — is a UAC surface, not a
fourth subsystem: it reads VFS variables, compiles to GPU computation graphs, and carries its
own `drive_hash`. Full treatment: `UAC.md`; the authoring reference and the reward recipes:
`docs/config-schemas/drive.md`.

**BAC** is the brain layer: network architecture, optimizer, loss, replay, and — as target state
— the behaviour contract and the declarative think-loop graph. Only the network/optimizer/loss
slice exists today (`brain.yaml` + `BrainConfig`); the fuller design has **zero code footprint**.
`BAC.md` states which is which, and is disciplined about it.

---

## 5. The Universe Compiler and the provenance contract

### 5.1 One artifact

`src/townlet/universe/compiler.py` runs a seven-stage pipeline — parse → symbol table → resolve
→ cross-validate → metadata → optimization → emit/cache — assembling Strata, UAC and BAC into
one frozen `CompiledUniverse`. **Nothing reads YAML past compile time**: the runtime is
instantiated from the artifact via `CompiledUniverse.create_environment(...)` →
`VectorizedHamletEnv.from_universe(...)`. Details, error codes, CLI and cache semantics:
`COMPILER.md`.

`compile()` requires an explicit `primary_level`; implicit selection raises — and so does the
CLI, which requires `--primary-level` on every subcommand taking a config directory.
`CompiledUniverse` is single-level by construction: `get_level` / `to_level` navigate and
`all_levels` is a dict field; there is no `.levels` mapping, and the cache holds one artifact
per level (`.compiled/universe-<level>.msgpack`).

### 5.2 Declared hashes vs. enforced hashes

The declaration registry (`universe/families.py`) is the inventory of family digests and
their roles. A digest in the artifact is not necessarily a checkpoint gate.

- **Enforced.** Training resume and serving share `assert_checkpoint_identity`. It checks the
  registered gating families, the VFS identity, the selected encoder's token type or layout
  contract, action count and `primary_level`. The native world execution identity uses the
  registered resume families along with the world roster and seed. Intentional weight transfer
  uses the transfer role and its own token compatibility checks.
- **Recorded.** `experiment_hash` is stamped in the checkpoint but not compared.
  `pack_brain_hash` records lineage and reports a fork from the effective brain, while the
  effective `brain_hash` gates resume. The run envelope is recorded outside the run identity,
  and the evaluation digest is recorded in the artifact.
- **Transport only.** `config_hash` and `provenance_id` detect stale caches. Moving an unchanged
  pack to a new directory affects provenance but not family identities. The loader recomputes
  the family digests from resolved values and verifies the runtime products against fresh
  lowering before accepting an artifact.

### 5.3 Why the contract matters

1. **Reproducibility.** The artifact pins exactly which world a checkpoint was trained in.
   Resume refuses on hash mismatch rather than silently loading a policy into a different world.
2. **Cross-level transfer.** The observation is a set of **typed tokens**, compiled into a
   per-level `TokenSpec`. Each token type has a fixed payload width in every universe and a
   per-universe capacity. There is no activity mask and no inactive slot: every row leads with
   its own presence feature, and an absent entity is a row whose presence is 0. The transfer
   contract is `token_type_schema_hash`, which is the same on every compilable shipped level;
   the flat width and `layout_hash` belong to the universe. Partial observability does not
   shrink the tensor: it clears presence and payload of spatial tokens outside the vision range.
   Combined with a pack-wide action vocabulary, that is what makes checkpoint transfer between
   levels real rather than aspirational.
3. **Deployment (target, not built).** A trained policy should be portable to any host that
   publishes the same declared telemetry — variables, bounds, normalization — and accepts the
   same action vocabulary at the same cadence. Fidelity lives *below* the interface: an agent
   trained against declared telemetry on a coarse substrate can in principle run against a
   high-fidelity simulation publishing the same manifest. **The export path is not yet built**
   (tracker `hamlet-0cdb8a6d1a`).

> **No dimension literals.** A width written in a document goes stale. Ask the compiled
> artifact:
>
> ```python
> u = UniverseCompiler().compile(Path("configs/default_curriculum"),
>                                primary_level="L1_full_observability")
> spec = u.get_level("L1_full_observability").token_spec
> spec.total_dims      # serialization width of the flat view
> spec.census          # {token type: count}
> spec.row_layout()    # (type, slot, start, end) per row; presence leads each row
> ```
>
> `TokenSpec` lives in `src/townlet/universe/dto/token_spec.py`.

---

## 6. Files are transport; declarations are the unit

The compiler discovers wrapped YAML declarations throughout the pack without mandating
specific filenames. Pack and level scope determine where declarations are valid. Required
declarations and merge rules come from the registered families, and collisions name both
source locations.

See [declaration discovery](../config-schemas/declarations.md) for the authoring contract.

---

## 7. Document map

| document | covers |
| --- | --- |
| `HLD.md` (this) | product framing, the trio, the compiler-and-provenance contract |
| `STRATA.md` | space: substrate families, topology, boundaries, distance, the action and observation seams |
| `UAC.md` | world rules: the authoring layer over VFS, pack anatomy, concept map, gaps |
| `VFS.md` | the ABI: variables, scopes, access control, observation spec, VTC |
| `BAC.md` | the brain: what exists today vs. design target, honestly separated |
| `COMPILER.md` | the seven-stage pipeline, validation, caching, CLI, troubleshooting |

Supporting, and authoritative in their lanes:

- `docs/config-schemas/` — one reference per authoring surface (affordances, bars,
  brain, drive, effects, enabled_actions, expressions, items, presentation, training,
  transition_rules, variables ⚠ stale 2025-11, vfs-profiles). ⚠ **Archived 2026-08-24** (commit
  `c4e8bd58`, a separate same-day recut) — no longer authoritative-by-maintenance like the other
  items in this list, just the last schema reference that exists. Schemas still live outside the
  HLD set, but that "outside" is now an archive; treat content as possibly stale beyond what
  each file already flags.
- `README.md` — current, honest status. **Authoritative over any document in this set** on
  what ships.
- `docs/vision.md` — product framing.
- `internal/docs/architecture-archive/` — the pre-2026-08-24 corpus. Historical record; internal links
  may dangle. Cite for history, never as evidence that something is implemented.

---

## 8. Honest status

[README](../../README.md#project-status) is the canonical version of this section; what follows is the architectural
shape of the gaps.

**Built and verified.** A YAML pack compiles to a frozen hash-carrying artifact; that artifact
drives the vectorized torch environment; reward functions are config with no Python reward
classes left to subclass; VFS access control is enforced at runtime where it runs; the training
entry point runs end to end. A line-level audit on 2026-08-24 (not published) found ~48 spec
claims IMPLEMENTED
with file:line evidence, and **nothing audited was entirely absent**.

**The recurring shape: the mechanics are built; the doors are missing.** That audit's Headline
and Top-gaps sections are the source of truth for honest status — read them rather than a
restatement. The one systemic story: declared epistemic state has no working authoring door.
`readable_by` / `writable_by` are compiler-hardcoded on both required surfaces, `exposed_to`
fails open, the observation path bypasses the checked accessor, and the one file where an author
*could* declare access and the pair/affordance/zone/group/message scopes
(`variables_reference.yaml`) never enters the compiler symbol table. *(Superseded 2026-10-31: zone, group, pair, message and agent_private are deleted; the scopes are global, agent, item and affordance.)* Every privacy /
hidden-state / social-inference mechanic VFS presents as its payoff is currently unauthorable
while appearing authorable. It is one gap wearing about six ticket numbers and should be fixed
as one design unit.

**Intent, not built** (from README, stated plainly because older docs blur the line): BAC layers
1 and 3; one standard compiler for both halves of an experiment (`CompiledBrain` exists only in
docs); a second demonstrator that varies the domain rather than the substrate; and the
deployment/export path (`hamlet-0cdb8a6d1a`).

**Authored, learning contrast unmeasured.** The Low Energy Delirium pair ships a multiplicative
drive in L0_0 and an additive drive with low-energy curiosity suppression in L0_5. Scripted
checks exercise the mechanism and survival, not learned behaviour. The lean learning check
(#8) is still pending.

**A note on CI.** Lint, Tests and Config Validation run on every pull request and on pushes to
`main` and `release-*` branches; the full suite also runs nightly. CI has no GPU, so the CUDA tests
run locally before each merge. Work reaches `main` through pull requests.
