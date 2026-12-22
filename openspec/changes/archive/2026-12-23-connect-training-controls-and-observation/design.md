# Design

## Context

The [current curriculum](../../../../src/townlet/curriculum/static.py) accumulates progress at stage zero. [Publication](../../../../src/townlet/demo/runner.py#L2549) follows the run schedule. The [viewer](../../../../docs/architecture/VISUALISATION.md) can play a checkpoint or show recorded steps. The [proposal](proposal.md) connects those paths to the same training history without changing the meaning of a world tick.

It was built and run on 22 December 2026. The [results](#what-the-evidence-established)
below replace the predictions. Source links in this section show the earlier code.

## Goals / Non-Goals

Start with one level, one learner, an episode boundary and the [two-task example](../../../../docs/design/execution-and-training.md#one-decision-through-a-restart). Preserve flat and sequential replay, optional reporting and current admission rules. Leave new learning algorithms, reward ramps and transferring to another level outside this change.

## Decisions

### Compile controls by their effects

Use the registered family roles and [selected progress binding](../../../../src/townlet/universe/families.py#L682). Include each learning dependency, window policy and effective control in continuation identity. Bind selection-only inputs to the candidate history. Editing a display label cannot change learning. Treating every report as a training input would prevent valid report-only edits.

Resolve both directions of each stage transition. Check dependent uses of the activation input through library expansion and VFS formulas. Permit a task gate, reject a path to a changed definition, and retain the original author location. Loading another level on promotion would change the selected run and evade these checks.

### One acceptance, distinct consumers

At a declared boundary use the same accepted outcomes and parameter version for both decisions. Compute candidate eligibility for the completed practice, then record the effective next lesson before further practice. Repeated acknowledgement returns the prior result. Disjoint settlements can share evidence. Reject ambiguous simultaneous changes to the same target unless their composition is defined.

Record the selected candidate's capture identity independently of the safe save. An eligible improvement between saves must keep its own weights if selected. Restricting selection to periodic saves is a different declared cadence. A selection reference may share a verified payload with a continuation. Retention must protect both references and their evidence before releasing the previous versions.

### Sampling after a change of task

The [owner decision](../../../../docs/architecture/OPEN_QUESTIONS.md#changing-lessons) requires an explicit VFS predicate over permitted retained evidence and the learner's active practice. Compile it with the rules governing applicable priorities and scaling history. Include the effective rules and their inputs in continuation identity. Evaluate the change once at the accepted boundary before sampling under the new task.

Keep retention, sample eligibility and weighting separate. Check that the learner can still use the example and any required recurrent context before exposing facts to the predicate. Preserve the source task, original payment and realised draws. An empty eligible population supplies no update from that population. Reuse the declared sampling method within the eligible population. Excluding an example must not make it a scored example of weight zero.

In the [fixed-reward example](../../../../docs/architecture/CAC.md#6-provenance-resume-and-comparison) compatible examples from either task keep their priorities and running scale. In a second pack the author compares collection task with active task in VFS. On retreat, surviving A examples may become eligible again. Clearing the progress window does not itself clear replay. Preserve the sampling position, retained evidence and effective statistics across resume. Plan eligibility updates around the inputs that can change, and account for scans of the buffer on repeated draws.

### Reconcile observation with recovery

Keep logical decisions stable across retries. Associate each observation with an attempt that can be superseded without changing the random seed or learner inputs. A spectator may receive provisional frames, or authoritative totals may wait for publication. On reconnect expose the retained range and any superseded attempts before applying later frames. A logical tick alone cannot identify a discarded attempt.

Select the permitted world and fields before optional host copies. Retain the batch shape required for numerical selection. Bound capture by bytes and time as well as episode count. When a spectator falls behind, report a gap and the next available decision. A promised recording needs explicit failure handling if required evidence is lost.

## What the evidence established

**CPU gate at `6b82d1d4ead`, 22 December 2026.** Python 3.14.10 with the dev
and recording extras: 17,340 passed, 330 skipped and none failed. The suite ran
in seven parts. Five import probes first failed because they start the
checkout's own `.venv`, which the separate test copy lacked. They passed in the
main checkout on identical code. Ruff, Black, mypy, the no-defaults lint, the
function table, pack validation, the viewer's 144 tests and its build were clean.

**CUDA checks at `eaa8ca2baf5`.** One process on one 16 GB card shared with
another program: 2,299 passed, 8 skipped and none failed. The later commits
change the viewer page, tests and documentation, and let a recording hold no
agent scalar. That last repair ran on CPU only. The cases in
`test_replay_cuda_activation.py` that need two visible cards were not run.
Performance tests were not run on either device.

| Contract | Observed |
| --- | --- |
| A lesson changes in both directions | [One learner](../../../../tests/test_townlet/integration/test_practice_training.py) moves from the near counter to the far one and back in ordinary training. The compiler refuses a plan whose setting reaches vision, the clock or another fixed definition, and [names every step of the path](../../../../tests/test_townlet/unit/universe/test_practice_declaration.py). |
| Evidence counts once | A cut batch adds only its finished worlds. A batch without a sample changes nothing. A repeated acknowledgement repeats no decision. |
| The author decides replay | [Two plans](../../../../tests/test_townlet/regressions/bac/test_practice_replay.py) that differ in one VFS predicate draw from both tasks or from the active one, and reuse old examples on retreat. Task, payment and draws stay. A plan that leaves a decision out is refused. |
| Resume repeats the history | A run lost at seven different points of the boundary, or three for the rarer replay types, continues from its save to the uninterrupted run's lessons, candidates, replay, optimizer and weights. On CUDA one loss was tried for each of the four replay types. |
| A useful model survives | The best score and a promotion on one batch give a [candidate from the earlier task](../../../../tests/test_townlet/unit/training/test_candidate.py) and a next batch in the later one. Each save holds both the candidate and the learner to resume. The candidate [can be played](../../../../tests/test_townlet/integration/test_candidate_play.py) on held-out worlds without touching the run. |
| Watching changes nothing | A run that was [watched and recorded](../../../../tests/test_townlet/integration/test_practice_watched.py) equals one nobody watched, bit for bit. A trainer killed before acceptance, after it and after the save leaves one history for the learner, the database, the recording and a returning spectator. |
| Spectators are independent | [One pauses and steps](../../../../tests/test_townlet/integration/test_viewer_sources.py) while another follows and a third joins. A spectator that stops reading delays nobody. Missing decisions arrive as named gaps. |
| Audience limits hold in the payload | A participant's messages hold only named fields. A reason, wall or offer it may not know is null, and an empty list means none. |

A real browser followed live training, paused, stepped, jumped, changed world and
came back after the trainer was killed. That run found three display faults, now
fixed: an outdated range of decisions, one line for each of 18 discarded episodes
and a notice that pushed the map aside.

### Cost

Measured on one shared machine, so read the times as sizes and not as limits.

| Work | Cost |
| --- | --- |
| Lesson change | Installing the eligibility table took under 0.05 ms. A priority rule over 20,000 rows took 0.1 ms in flat replay and 3 to 6 ms in recurrent replay. |
| Sample | Restricting 20,000 rows to one task, stored in 20 alternating runs, left flat uniform draws at 0.9 ms. Flat prioritized draws were no slower. Recurrent draws visit every retained episode with or without a plan. They took 30 to 160 ms before this change and take the same now. |
| Watching | 0.8 ms for each followed decision, about 3% of one small CPU run. The feed file has a fixed size, 16 MiB unless the launch says otherwise. The oldest decisions leave it first. |
| Candidate | One copy of the network's weights in every save for each held model. In the example it added 6 kB to 136 kB. |

### What changed on purpose

- Compiled format 1.102 adds `practice_hash`, which gates resume, and
  `candidate_hash`, which does not. Both are null in the 58 packs that declare
  neither, and only `resume_gate_hash` moves there.
- Checkpoint format 41 holds the lesson, its window and the candidates. Population
  is 23, curriculum state 7. Replay formats are uniform 10, prioritized 17,
  sequential 19 and sequential prioritized 21.
- The demo database is version 12, recordings 10 and the viewer protocol 6.0.0.
  Evaluation reports are v14 and run comparisons v4. Older files are refused.
- A run without a plan learns exactly as before. Recorded runs of all four replay
  types from the earlier code match in every draw and update.

### What remains uncertain or limited

- A rule that has no value, such as a division by a best score of zero, selects
  nothing. The batch records why and training goes on. A priority rule without a
  positive result stops the run.
- A world formula may read the active lesson's setting even when it feeds an
  observation. The learner can then see which lesson it is in. Inspection lists
  every reader.
- Whoever starts the server chooses the operator or the participant view. This
  separates audiences and authenticates nobody.
- Reordering the listed transitions changes `practice_hash` although `order` alone
  decides which one wins. Such a run must start again.
- A failed change of the followed world is logged by the trainer. The person who
  asked is not told.
- A training score is in-sample. Selection among saves on separate validation
  worlds is later work.

## Risks / Trade-offs

- **Score attributed to the wrong model** → Keep the acting model version, capture boundary, scoring population and stage distinct. A training score describes behaviour during practice.
- **Accepted work newer than the latest save** → On recovery, reconcile candidate history, curriculum and viewer records to the admitted save. A viewer failure alone cannot change batch acceptance.
- **Training affected by observation** → Compare decision identities, replay samples, updates and draws with observation disabled and with a slow spectator.

## Migration Plan

With each persisted change, identify affected families and hash inputs, version the changed layouts and update packs, operator guidance and readers together. Cover compiled plans, checkpoint state, recording frames, database references and transport versions where affected. Reject stale inputs with a specific diagnostic. Restore a matching revision and its original artifacts for rollback. Never infer missing history from scores or replay older frames as new training.
