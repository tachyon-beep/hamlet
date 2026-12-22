# Design

## Context

At `9febd1e72c8`, `expression_sources` in `src/townlet/vfs/namespace.py`
treats the day length as available when classifying a reusable formula.
The same module already recognises bounds as level metadata. Omitting
bounds from that classification leaves a named fraction reading the
last published sample. Separately, substitution can share a subtree
while the evaluator still visits every occurrence. See the
[observed branch and counts](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#which-stock-did-the-rule-read).

## Goals / Non-Goals

**Goals** include agreement at the actual consumer, predictable costs
for repeated reads and unchanged access and error semantics.
**Outside this change** are new world phases, schedules, command stream
identities, policy dropout, inventory layout and a general compiler backend.

## Decisions

### Classify the read using what the consumer can supply

Use the shared level requirements for day length and bounds. Carry
validated references, scope, static bounds, storage conversions and
source information into the consumer plan. Preserve the existing
float32 conversion of a scalar computed from integers. Keep
`fraction(item.x)` bound to the actual item group where admitted.
Compile away known relationships and constants once. A current stock
value still comes from the consumer’s snapshot.

| Kind of expression | What the consumer reads |
| --- | --- |
| Pure calculation using live inputs and available metadata | The result on the current authorised snapshot |
| A state assignment, history value or sampled profile | Its declared stored value at the permitted instant |
| A pure formula referencing a named sample | Current pure inputs combined with that saved sample |
| A direct call needing special context | The call at its own permitted site, or an explicit refusal |

Keep existing stored semantics for profile calls requiring history,
randomness, spatial measurements, interaction, roster or collection
context. Check availability at each valid consumer, including guards,
writes, commands and spawn conditions. Keep existing lifetime, depth,
type, bound and access checks. Eagerly recomputing every formula could
redraw a rate or advance history. Treating every named expression as
stored is the cause of the stale branch.

### Share work inside a valid evaluation

Use the typed dependency graph already implicit in the compiler’s
shared expression nodes. Assign compact references to repeated pure
nodes at compilation or reconstruction. Traverse each distinct node
once for plan preparation and constant binding. Preserve original
source references for diagnostics. Do not require global equality of
arbitrary formula strings.

Within one top-level consumer evaluation, keep a local table indexed
by the compiled reference. Reuse a pure result at its next occurrence.
A table belongs to one immutable snapshot, evaluation frame, bound
subject, context and compatible row selection. A different binding,
mutable command step, phase commit or incompatible mask gets a fresh
evaluation. Preserve sequential command visibility and simultaneous
rule semantics. A batched tensor must retain each world’s own row.

Keep the full typed result, including per-row invalidity. Settle it
at the original use with the applicable branch and active rows.
Never memoise an unconditional success or exception. Preserve [eager
branch evaluation](../../../../docs/config-schemas/expressions.md#L529-L549),
including samples in an unselected branch and shared condition prefixes.
A separately scheduled profile still evaluates and checks its own live rows. Independent draws cannot become
the same node. Limit temporary storage to the evaluation and release
it before the next snapshot. Global caching risks stale state and
a cache keyed by the expanded expression can still cost exponential work.

### Recover the same plan after reload

Rebuild from checked declarations in the existing load path for
`universe/compiled.py` and the VFS transition schedule. Keep temporary
tensors, process addresses and transient node numbers out of identities.
Preserve the current refusal of missing or inconsistent required
products. Version changed semantics so a stale artifact or run cannot
claim the corrected branch. A cache hit must match a fresh compile.

### Test the masking need before adding syntax

Keep both [existing fog recipes](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-gap-analysis.md#can-the-worker-see-a-coarser-report).
Use one editable sparse set, for example 2, 5 and 1,000,003, and vary
the largest code independently of the member count. Compare declaration
size, compiled storage and repeated work for the existing comparisons
and lookup. Test again with category IDs in transaction alerts.

Prefer compilation of an existing expression if it supports one editable
set efficiently. If that fails, the smallest candidate is typed membership
in a declared constant set prepared once. Keep exact integer comparison,
empty-set behaviour, access checks and source errors. Mutable collections
require their current contents. Do not introduce a signal-specific mapping,
allocate by largest possible ID or bypass the receiving type. The scope
here is to resolve that concrete cost question and preserve valid masking.
An additional public operation needs its own tested contract if required.

### Parallel work

This change owns `vfs/namespace.py`, formula expansion in `vfs/vtc.py`,
the evaluator and rebuilding those plans. The [compiler change](../2026-12-21-preserve-declaration-semantics/proposal.md)
owns declaration ordering, immutable publication and the diagnostic
surfaces. Supply source references and cost facts through existing
interfaces. The [isolation change](../2026-12-21-isolate-world-randomness/proposal.md)
owns draw keys. Treat calls as opaque sampling boundaries and preserve
their labels through lowering. Existing unsplit fixtures and existing
draw sites suffice for this change to proceed independently.

## Risks / Trade-offs

- A stale test expects deferred bounds → split the fraction case from
  genuine profile-only samples and keep the latter as controls.
- Reuse masks an invalid row or leaks a private input → test both
  consumer orders, changing active rows, permissions and item bindings.
- Memoisation costs more than recomputing cheap leaves → prioritise
  shared pure subgraphs. Count visits on the live input chain and
  measure representative runtime and peak storage on the same device.
- A compressed plan evades depth checks → keep logical source depth
  and distinguish it from physical storage.

## Migration Plan

Preserve valid YAML and correct the variable and expression guides.
Regenerate the function table if its inputs change. Recompile affected
artifacts and refuse incompatible continuation with a useful reason.
Record changed execution or resume identities in the implementing commit.
For rollback, use the prior implementation with matching artifacts
and keep corrected runs separate from historical trajectories.
