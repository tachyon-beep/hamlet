# Design

## Context

The [current curriculum](../../../src/townlet/curriculum/static.py) accumulates progress at stage zero. [Publication](../../../src/townlet/demo/runner.py#L2549) follows the run schedule. The [viewer](../../../docs/architecture/VISUALISATION.md) can play a checkpoint or show recorded steps. The [proposal](proposal.md) connects those paths to the same training history without changing the meaning of a world tick.

## Goals / Non-Goals

Start with one level, one learner, an episode boundary and the [two-task example](../../recovery/execution-review.md#one-decision-through-recovery). Preserve flat and sequential replay, optional reporting and current admission rules. Leave new learning algorithms, reward ramps and transferring to another level outside this change.

## Decisions

### Compile controls by their effects

Use the registered family roles and [selected progress binding](../../../src/townlet/universe/families.py#L682). Include each learning dependency, window policy and effective control in continuation identity. Bind selection-only inputs to the candidate history. Editing a display label cannot change learning. Treating every report as a training input would prevent valid report-only edits.

Resolve both directions of each stage transition. Check dependent uses of the activation input through library expansion and VFS formulas. Permit a task gate, reject a path to a changed definition, and retain the original author location. Loading another level on promotion would change the selected run and evade these checks.

### One acceptance, distinct consumers

At a declared boundary use the same accepted outcomes and parameter version for both decisions. Compute candidate eligibility for the completed practice, then record the effective next lesson before further practice. Repeated acknowledgement returns the prior result. Disjoint settlements can share evidence. Reject ambiguous simultaneous changes to the same target unless their composition is defined.

Record the selected candidate's capture identity independently of the safe save. An eligible improvement between saves must keep its own weights if selected. Restricting selection to periodic saves is a different declared cadence. A selection reference may share a verified payload with a continuation. Retention must protect both references and their evidence before releasing the previous versions.

### Sampling after a change of task

The [owner decision](../../../docs/architecture/OPEN_QUESTIONS.md#changing-lessons) requires an explicit VFS predicate over permitted retained evidence and the learner's active practice. Compile it with the rules governing applicable priorities and scaling history. Include the effective rules and their inputs in continuation identity. Evaluate the change once at the accepted boundary before sampling under the new task.

Keep retention, sample eligibility and weighting separate. Check that the learner can still use the example and any required recurrent context before exposing facts to the predicate. Preserve the source task, original payment and realised draws. An empty eligible population supplies no update from that population. Reuse the declared sampling method within the eligible population. Excluding an example must not make it a scored example of weight zero.

In the [fixed-reward example](../../../docs/architecture/CAC.md#6-provenance-resume-and-comparison-target-not-built) compatible examples from either task keep their priorities and running scale. In a second pack the author compares collection task with active task in VFS. On retreat, surviving A examples may become eligible again. Clearing the progress window does not itself clear replay. Preserve the sampling position, retained evidence and effective statistics across resume. Plan eligibility updates around the inputs that can change, and account for scans of the buffer on repeated draws.

### Reconcile observation with recovery

Keep logical decisions stable across retries. Associate each observation with an attempt that can be superseded without changing the random seed or learner inputs. A spectator may receive provisional frames, or authoritative totals may wait for publication. On reconnect expose the retained range and any superseded attempts before applying later frames. A logical tick alone cannot identify a discarded attempt.

Select the permitted world and fields before optional host copies. Retain the batch shape required for numerical selection. Bound capture by bytes and time as well as episode count. When a spectator falls behind, report a gap and the next available decision. A promised recording needs explicit failure handling if required evidence is lost.

## Risks / Trade-offs

- **Score attributed to the wrong model** → Keep the acting model version, capture boundary, scoring population and stage distinct. A training score describes behaviour during practice.
- **Accepted work newer than the latest save** → On recovery, reconcile candidate history, curriculum and viewer records to the admitted save. A viewer failure alone cannot change batch acceptance.
- **Training affected by observation** → Compare decision identities, replay samples, updates and draws with observation disabled and with a slow spectator.

## Migration Plan

With each persisted change, identify affected families and hash inputs, version the changed layouts and update packs, operator guidance and readers together. Cover compiled plans, checkpoint state, recording frames, database references and transport versions where affected. Reject stale inputs with a specific diagnostic. Restore a matching revision and its original artifacts for rollback. Never infer missing history from scores or replay older frames as new training.
