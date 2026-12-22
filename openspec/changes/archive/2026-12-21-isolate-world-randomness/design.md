# Design

## Context

The [evaluation trial](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/execution-gap-analysis.md#one-more-tick-in-another-world)
isolated the extra draw to the shared decision generator in
`demo/evaluation_view.py` and `demo/live_inference.py`. Restoring that
generator alone reversed the change. In `effects/streams.py` a separate
generator already exists per world, but unrelated commands in that
world advance one cursor. These are two different faults.

## Goals / Non-Goals

**Goals** include conditional independence at a frozen policy, stable
sampling identities within a simulation and exact continuation on the
same supported execution conditions. Preserve batched evaluation.
**Outside this change** are new checkpoint boundaries, splitting a shared
learner, altering training objectives, promising identical arithmetic
between devices and changing the author’s action or reward definitions.

## Decisions

### Scope each random event

Use the existing world-keyed VFS draws as a model. Separate versioned
domains keep policy masks and command draws independent of each other,
ordinary VFS draws, exploration and learner updates.

| Domain | Identity within a world and its accepted episode |
| --- | --- |
| Policy dropout | Effective policy seed, eligible selection ordinal, semantic layer and call boundary, within-row element |
| Command sample or expression | Simulation seed, tick, declaring owner, hook, command and operand, draw site, invocation and bound element |
| Existing named VFS result | Retain the existing site and call ordinal and reuse its realised value at every reference |

Use the declared world ID and its accepted sequence in every domain.
Exclude the lane number, wall clock, file path, global draw position
and whole-pack fingerprint. Derive static labels once. Record the
scheme version and seed provenance with the relevant run or evaluation
protocol. Comparing recorded identities must reveal changed semantics.

### Keep selection batched

Resolve the effective evaluation seed separately from the simulation
seed at `demo/live_inference.py`. Give live checkpoint selection and
`demo/policy_evaluation.py` the same scoped selection context. Count
actual eligible dropout selections per world. Two requests on the
same input are distinct dropout samples. Keep epsilon exploration
keyed to each world’s decision tick. Inspection, inactive rows and padding consume none.

Generate masks in batched device-local operations with the world
identity and element offsets retained through reshaping. Use the
counter-based pattern in `vfs/random_draws.py` with a separate domain.
Keep dropout probabilities, scaling and tensor types. Cover encoder,
head and recurrent paths. The same `StackedLSTM` dropout module serves
several inter-layer boundaries, so include the boundary index. Preserve
the model’s parameter names and the existing inference and training modes.

Re-seeding the whole batch repeats samples or moves the coupling.
A network call per world sacrifices batching. Preserve existing
private epsilon streams and native learner randomness. Test repeated
sampling with memory reset so an LSTM cannot masquerade as randomness.

### Bind commands by meaning

At command lowering in `universe/compilers/effects.py`, retain a stable
owner identity and hook. Use the typed command, target, branch and
operand identities to distinguish sites. Disambiguate repeated identical
sites locally within their own equivalent group. Inserting an unrelated
command must never renumber existing sites. Keep source pointers for
errors separate from draw keys. Rewriting a random expression or changing
the ordered calls inside that expression can change its own site.

Pass this identity through `effects/executor.py`, effect lifecycles,
nested branches, durations, delays, item interactions and custom actions
in packs with or without effects. Distinguish repeated invocations
per site and bound subject, including a new occupant of a reused slot.
Preserve the scheduling identity for deferred work and use the declared
evaluation instant of each operand. Never use a global queue position
as a random identity.

Keep existing distribution samplers and their parameter checks. Scope
their generator or counter to the event. A draw used twice by intent
comes from the same named result or explicitly shared sequence.
Do not infer sharing from matching expression text. Preserve existing
VFS condition prefixes and order inside deliberate sequences. This
change needs no new author-facing random language.

### Commit or roll back together

Follow [revised q34](../../../../docs/architecture/RUNTIME.md#L487-L496).
Use accepted world identities to reconstruct episode-derived streams.
Keep capture of live Python, Torch and CUDA generator state. Include
any new mutable cursors or pending identity needed at supported save
boundaries. Validate complete state and ownership before installation.
Update both local and wider snapshots in `effects/admission.py`, including
entries created during a refused operation. Preserve existing stop and
rollback semantics. A rejection must never count as a successful draw.

### Parallel work

This change owns serving and policy sampling, command draw identities,
effect rollback and affected continuation state. Use existing declaration
IDs and typed command trees on the baseline. The [compiler proposal](../2026-12-21-preserve-declaration-semantics/proposal.md)
owns ordering and source maps. Its sorted discovery index must never
seed a draw. The [VFS proposal](../2026-12-21-correct-vfs-expression-reuse/proposal.md)
owns expression reuse. Keep its sampled leaves distinct and test a shared
named rate across both changes. Isolate effect compilation edits from
formula classification. Reconcile any shared format constants on rebase.

## Risks / Trade-offs

- Token flattening or recurrent calls lose world identity → check masks,
  outputs and hidden state by world across row permutations.
- Identical scores hide different draws → compare draw records and
  masks as well as actions. With stochastic sampling enabled, verify
  variation across a sequence without requiring every pair to differ.
- Device synchronisation dominates small decisions → prepare static
  bindings once and compare matched live work at representative widths.
  Keep per-device reproducibility checks separate from timing.
- Rollback leaves an allocated generator or advanced cursor → compare
  a failed admission with a control that never attempted it.

## Migration Plan

Version changed stochastic semantics in the affected compiled, evaluation
and continuation identities. Bump any changed persisted shapes in the
same commit. Preserve existing model interfaces unless a real contract
changes. Refuse incompatible resumes and identify the required generation.
Run historical experiments with their matching version if needed.
Roll back using matching code and untouched pre-change outputs. Never
reinterpret or overwrite existing runs to manufacture equivalence.
