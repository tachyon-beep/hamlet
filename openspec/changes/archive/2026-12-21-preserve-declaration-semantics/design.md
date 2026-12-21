# Design

## Context

At `9febd1e72c8`, `DeclarationStore._merge` concatenates catalogue
arrays as it discovers documents. Placement and the first eligible
interaction consume that order. The current [declaration guide](../../../../docs/config-schemas/declarations.md#identity-fragments-and-order)
describes this behaviour. [The recovered decision](../../../recovery/compiler-review.md#what-can-be-reused)
separates transport from meaning. Freezing the outer compilation result
also leaves mutable data reachable through level accessors.

## Goals / Non-Goals

**Goals** include one interpretation for every supported consumer, an
actionable migration for ambiguous packs and no extra work per tick.
**Outside this change** are a new target-selection mechanism, a general
editor, complete settings tiers, cross-machine distribution and the
other teams’ execution algorithms.

## Decisions

### Resolve catalogue order before lowering

Keep sorted discovery, document positions and source fingerprints.
Extend the catalogue description in `src/townlet/universe/families.py`
to distinguish ordered arrays from keyed entries. Gather contributions
by scope, family and field. Check duplicates and headers with their
original pointers before allocating semantic indices. Preserve existing
whole-level replacement, including the single pack default rule.

**Proposed spelling.** For an ordered array split across nonempty
fragments, require a unique exact integer position per contributing
fragment and field. For example, these two level-scoped wrapper excerpts
show only the proposed ordering metadata. Each complete fragment still
supplies its normal contents and required headers.

```yaml
affordances:
  fragment_order: {affordances: 10}  # fragment containing Job
---
affordances:
  fragment_order: {affordances: 20}  # fragment containing Bed
```

Lower positions in ascending order, preserve each array intact, and
honour existing rule priorities and phase semantics. A single contributor
already supplies the order. Reject unknown, irrelevant, duplicate or
incomplete ordering metadata. Support separate positions for item types
and item actions. Keep the top-level actions singleton intact. Resolve
unordered maps by declared identity. Neither alphabetical winners nor
the enabled target list can represent arbitrary authored precedence.

Expose the ordering field through the same source schema used by
authoring tools. Keep the resolved order in the effective declarations,
with a pointer back to each original member and its ordering evidence.
Equivalent relative order gives the same execution identity regardless
of filenames or gaps in numbering. This avoids a second pack manifest.

### Seal the validated product at publication

Publish immutable owned values at the construction and load boundaries
of `universe/compiled.py`. Include nested settings, collections, indices,
resolved programs and every path through `all_levels` and `get_level`.
Use immutable records and containers where possible. For mutable engine
buffers or a required mutable interface, own the backing value privately
and materialise isolated state at binding or export. Do not deep-copy
the universe on each observation or decision. A frozen outer record
alone leaves the observed alias intact.

Validate the assembled product and derive identities from effective
content using existing family roles. Rebuild derived products and verify
identity on load. A supported override creates a validated launch view.
Bind selection and origins in `config/resolved_launch.py` to the same
captured declarations that `UniverseCompiler` validates. Today separate
discoveries can straddle an edit. Pass that snapshot through or reject
a changed fingerprint. Distinguish recorded origins on a detached
artifact from current verified source locations.

Keep pack provenance, compiler compatibility, effective level identity
and continuation checks distinct. A rename can invalidate a source cache
entry. Rebind diagnostics to current paths and keep the changed-source
guard. Avoid weakening checkpoint or transfer checks to obtain a hit.

### Emit one set of diagnostics

Follow the strict world-count precedent in `config/run_config.py` for
seed and episode count, and in `config/level_config.py` for episode length.
Keep error codes, source marks and field pointers through
`CompilationMessage` and the authoring API. Preserve both origins on
collisions. For settings touched here, trace each behavioural choice to
its consumer, reject an unsupported option and surface its derivation.
The [field report](../../../../docs/experiments/required-field-consumers-159.md)
distinguishes provenance from execution. Keep useful metadata intact.

Use the checked level summary for table and JSON inspection, including
brain replacement, actions, ordered rules and launch provenance. Extend
`compilation_advisories` with the static analyses already used for
saturation and item ambiguity in `universe/behavior_check.py`. Reuse
known dimensions and declared budgets for resource estimates, giving
units and the dominant contributors. Leave measured outcomes in
`check`, identified by sample. Do not sample training to compile a pack.

Serve these facts consistently on fresh and cached builds, validation,
inspection and authoring queries. Re-evaluate launch-dependent warnings
after overrides on the selected level using `config/resolved_launch.py`
and the runner’s preflight. Preserve existing lock and checkpoint
admission order. Refusal must precede mutation of run outputs.

### Parallel work

This change owns source ordering, origins, immutable publication,
inspection and preflight. The [VFS change](../2026-12-21-correct-vfs-expression-reuse/proposal.md)
owns formula semantics and plan reconstruction. The [isolation change](../2026-12-21-isolate-world-randomness/proposal.md)
owns stochastic identities and continuation. Both can use existing
declaration IDs on unsplit packs immediately. In `universe/compiled.py`,
keep publication separate from expression-plan reconstruction. Keep
ordering logic out of the command executor. Each change versions its own
persisted changes. Reconcile shared constants against the latest base
before integration.

## Risks / Trade-offs

- Existing packs may depend on incidental order → translate the intended
  order explicitly. Inspect the effective sequence before and after.
- Aliases through serialisation or runtime helpers → try nested edits via
  every public path, then start another environment from the same product.
- Stale cached source locations → resolve marks against the captured
  declarations on reuse and check both conflicting sources.
- Noisy advisories → distinguish certainty, cost and sampled suspicion.
  Intentional clipping and observable ambiguity remain valid choices.

## Migration Plan

A read-only YAML scan of 61 pack roots under `configs/` at the merge
found no repeated nonempty catalogue array within a scope. Include
generated fixtures and external author packs in migration advice.
Keep single-fragment packs working. Update affected packs, schema
references and sorted-merge guidance with the implementation.

Version changed stored products in the implementing commit. Recompile
from source on incompatibility and reject stale direct loads. Record
affected hashes and intentional layout changes. For rollback, return
to matched code, declarations and saved products. Preserve the original
run and refuse to mix generations.
