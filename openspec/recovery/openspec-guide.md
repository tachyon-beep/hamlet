# Using OpenSpec for Hamlet's recovery

**Working guide · 20 December 2026** · [Recovery plan](README.md) · [Capability map](capability-map.md)

The most important distinction in this review is between **what Hamlet should do** and
**what the current code does**. If we generate the entire specification from the surviving
implementation, a deletion that removed both a feature and its tests could disappear from
the review altogether.

Start from [what each audience wants to accomplish](README.md#who-hamlet-is-for). Follow each capability
through its history, the design decisions that govern it and the evidence for it today.
Use the [exit review](recovery-exit.md) to decide which parts require
repair now and the [scope review](recovery-scope.md) to retain the rest.

## How the files fit together

At the initial inspection, OpenSpec 2.4.1 recognised Hamlet, used the `spec-driven` schema
and reported no main specs or active changes. The `openspec/` directory was untracked.

The tree shows the review files and where agreed specs and changes could go.
The spec names and example change are illustrative.

```text
openspec/
├── config.yaml
├── recovery/                         Hamlet's working notes
│   ├── README.md
│   ├── GAP_ANALYSIS.md               Behaviour at the integrated baseline
│   ├── vfs-remediation.md            VFS gaps after repairs 1–6 and proposed order
│   ├── recovery-exit.md              Repairs and candidate checks
│   ├── recovery-scope.md             Timing across the capability map
│   ├── openspec-guide.md
│   ├── design-review.md              Primitives and runtime costs
│   ├── architecture-review.md        Conflicting claims and lost scope
│   ├── bac-review.md                 Brain decisions and earlier experiments
│   ├── bac-audience-matrix.md        Gains and costs for the three audiences
│   ├── uac-review.md                 World rules, results and rewards
│   ├── uac-audience-matrix.md        Who benefits and who pays
│   ├── uac-gap-analysis.md           Integrated and historical world behaviour
│   ├── uac-examples.md               Two user journeys and subsystem checks
│   ├── examples/transaction-alerts/  One agent, no map and no winner
│   ├── examples/schoolyard/          Editable one-worker draft
│   ├── vfs-review.md                 State, timing, information and comparisons
│   ├── vfs-audience-matrix.md        Trade-offs across 17 design topics
│   ├── vfs-gap-analysis.md           VFS behaviour, costs and earlier capabilities
│   ├── strata-review.md              Movement, networks and participation
│   ├── strata-audience-matrix.md     Who gains and what each decision costs
│   ├── strata-gap-analysis.md        Placement, reach, vision and clock behaviour
│   ├── compiler-review.md            Sharing, editing and teaching during a run
│   ├── compiler-audience-matrix.md   Benefits and costs for each audience
│   ├── compiler-gap-analysis.md      Ordering, portability, identity and feedback
│   ├── execution-review.md           Execution, training and validation trials
│   ├── execution-audience-matrix.md  Benefits and costs for each audience
│   ├── execution-gap-analysis.md     Learning, isolation, budgets and resume
│   ├── visualisation-review.md        Watching, teaching, sharing and sensing
│   ├── visualisation-audience-matrix.md  Gains, exclusions and costs
│   ├── visualisation-gap-analysis.md  Browser, recording and model checks
│   ├── schoolyard.md                 Worked design example
│   ├── capability-map.md             Edit the design map here
│   └── capability-map.html           Offline reading view
├── specs/                            Current agreed behaviour
│   ├── world-authoring/spec.md
│   └── observations/spec.md
└── changes/                          Proposed changes to that behaviour
    ├── support-filtered-collection-reads/
    │   ├── proposal.md
    │   ├── design.md
    │   ├── specs/
    │   └── tasks.md
    └── archive/                      Completed changes
```

`recovery/` is our own convention. OpenSpec does not manage the review records there.
Link existing decisions and tests wherever they already supply the evidence. Add records
only where they help a reviewer trace a decision, a gap or a change.

Once we agree what is implemented, the main specs can record that baseline. A capability
required for recovery but still missing belongs in the
[gap analysis](GAP_ANALYSIS.md) and, when planned, in a change. Keeping it out
of the current baseline prevents an unfinished target from looking like a delivered feature.

## Evidence for reconstructing the design

Read earlier rulings alongside [John’s clarifications of 20 December](README.md#what-counts-as-a-capability).
The earlier q10 test addresses expressiveness. Efficient construction and runtime
cost are now also design criteria. Preserve the dates so this change stays visible.

| Source | What it helps establish |
| --- | --- |
| [Vision](../../docs/vision.md) and [high-level design](../../docs/architecture/HLD.md) | Who the kit serves, what authors should be able to build and the boundaries of the product |
| [Design rulings](../../docs/architecture/OPEN_QUESTIONS.md) and [decision history](../../docs/architecture/CHANGES.md) | John's decisions, including q1–q66 and subsequent revisions. Follow later amendments to the original ruling. |
| [Concept index](../../docs/concepts-index.md) | Where older mechanics moved, how to express them today and which tests to examine |
| [Reference experiments](../../docs/architecture/REFERENCE_EXPERIMENTS.md) and [runnable packs](../../configs/reference/README.md) | End-to-end outcomes that exercise several capabilities together. Distinguish historical sketches from runnable examples. |
| [Release reconciliation](../../planning/release-0.2.1/RECONCILE.md) and [activity catalogue](../../planning/release-0.2.1/ACTIVITIES.md) | Prior comparisons, dependencies and known work. Recheck completion against the chosen revision. |
| Git history, including deleted documents, code, fixtures and tests | Behaviour the surviving tree may no longer describe, and the context in which it disappeared |
| Current source, public configuration paths, tests and recorded runs | What can be expressed and exercised, under which conditions and at which revision |

A demonstrated behaviour can run ahead of the design. A partial implementation can
also leave an intended capability unserved. The [architecture review](architecture-review.md)
gives examples of both. Check exactly which point a later ruling changes and keep
the remaining decisions in force. If an old mechanism has been retired, ask which
[experiments it was meant to enable](bac-review.md#experiments-to-recover-for-discussion).
Some capabilities may never have reached code.

## Using the capability map

Open the [reading view](capability-map.html) locally to follow one audience or search
for a capability. The [Markdown map](capability-map.md) is the source for edits.
The HTML is a snapshot, so refresh it when the source changes.

1. Pick [a person's goal](capability-map.md#three-ways-through-the-map) and one example.
2. Trace [the capabilities it depends on](capability-map.md#which-capabilities-depend-on-each-other).
   Read the linked decisions and check the dates of amendments.
3. Apply the [standing guidance](design-review.md#standing-guidance-for-new-capabilities).
   Which VFS transforms and masks can the author reuse? Which inputs are
   available and how do compatible components exchange them?
   Check [conditional results](design-review.md#a-valid-result-or-a-clear-failure)
   against the receiving declaration, including cases absent from the example.
   Replace a supplied library with its editable
   expansion. Can a person construct the same behaviour efficiently with only
   those primitives? Try it in a second setting. Check that the compiler
   [explains missing opt-ins](design-review.md#what-the-compiler-must-tell-the-author)
   for both the library and the expanded declarations.
4. Ask [what the runtime would pay](design-review.md#what-the-runtime-would-pay).
   Change one dimension, such as slot count. Separate setup work the compiler can
   do once from work repeated by the environment, policy or learner. Prefer
   extra compilation time when it buys cheaper execution. Apply the
   [system-wide cost rule](design-review.md#when-a-valid-experiment-is-expensive).
   Warn about expense. Identify the technical constraint or explicit
   resource budget behind a hard limit. Check for indirect limits such
   as requiring storage for every cell of a [100D grid](design-review.md#spatial-dimensions-without-a-fixed-ceiling).
5. Check [when the author sees the warning](design-review.md#warnings-before-a-run).
   Try a fresh compile, a cache hit and a trainer launch from a saved
   artifact. Which consequences are known early? Which depend on the
   actual checkpoint, overrides or hardware?
6. Follow the change to an observation, decision, consequence or report.
   If existing guidance settles the case, add the example to the relevant
   decision, as with [replay during a swap](bac-review.md#can-a-student-replay-an-earlier-lesson-during-the-swap).
   If a conflict remains, explain what each choice would cost the author.

## Schoolyard opening hours

The [Schoolyard sketch](../../docs/architecture/REFERENCE_EXPERIMENTS.md#1-schoolyard)
starts with an always-available job. A suggested variation adds a schedule.
The author should be able to construct it with a period, a predicate over
time and a condition on an interaction. The following expression uses
the [current helper](../../docs/architecture/STRATA.md#9-time) from q32.

```yaml
available_when: "time_in_window(tick, 9, 17)"
```

The [worked example](schoolyard.md#the-job-closes-at-five) gives a worker one
move to reach a job. A job closing at 17 and a job closing at 21 can both be open
at tick 16. The difference matters to the next decision.

| Follow the change | Question to resolve in the design |
| --- | --- |
| Enforce the window | Which definition supplies the period? Which instant determines eligibility? |
| Represent the information | Can an author derive “open now” or time remaining from the same declaration, then decide which to expose? |
| Explain the behaviour | Can the viewer distinguish what the worker knew from what the world allowed? |
| Avoid repeated work | If many workers consult the same schedule, which values are constant, which vary once per tick and which genuinely depend on the worker? |

**What changed.** At `07b865072b9`,
`opening_hours_signature` in `src/townlet/effects/affordance_identity.py`
encoded 24 values. `src/townlet/universe/dto/token_spec.py` included them in
the affordance token. At the [0.2.1 baseline](GAP_ANALYSIS.md#what-a-worker-can-know-about-closing-time),
a single VFS expression could enforce the schedule and supply either view.
That experiment left the viewer explanation, a complete schedule and the
cost with several workers open. See the [authoring guide](../../docs/config-schemas/affordances.md#opening-hours).

### Illustrative OpenSpec requirement

This illustration follows the [21 December clock clarification](../../docs/architecture/OPEN_QUESTIONS.md#clocks-and-dates).
It describes a target authoring outcome. Only the current helper above
needs an active level clock. The author decides how much to reveal.

```markdown
# Temporal availability

## Purpose

Allow authors to define recurring availability from VFS values.

## Requirements

### Requirement: Recurring windows use the declared period

An author SHALL be able to compose a repeating window from the decision
tick and a VFS period without enabling a calendar.

#### Scenario: A window crosses the period boundary

- GIVEN a world with no level clock and a ten-tick authored period
- AND a window starting at phase 8 for four ticks
- WHEN the runtime evaluates the window
- THEN the window is open at phases 8, 9, 0 and 1 of each period
- AND it is closed at all other ticks

### Requirement: Validate each use of a constant

The compiler SHALL report a constant that violates a receiving field’s
declared constraints at both the definition and use.

#### Scenario: An override breaks a library’s period constraint

- GIVEN a VFS library accepting a positive integer period
- WHEN a level overrides the period with zero
- THEN compilation fails with the level, override and library use identified
```

## How to record gaps

Use [the integrated 0.2.1 baseline](README.md#two-streams-of-work) at
`9febd1e72c8` for the original comparison. For later findings name the
assessed revision, as in the [VFS review at `2ce7dbc0e27`](vfs-remediation.md).
Keep predictions from source separate from reproduced results. During design review, describe
what an author needs, the proposed composition and any unresolved consequences.

| Finding | How to handle it |
| --- | --- |
| A named field or starter disappeared | Check whether authors can still express and vary the behaviour efficiently. Track any lost convenience separately. |
| Only a privileged template, user code or a scenario-specific engine path produces the outcome | The authoring requirement remains unmet. Identify the general operation that is unavailable. |
| The result is correct, but the design forces an impractical expansion or runtime cost | Show where the work grows. Investigate a primitive gap now. Find the smallest generic operation that removes the constraint. |
| The language conveys enough information for efficient execution | Examine whether the compiler can plan the work once or the runtime can avoid repetition. Preserve the declared meaning. |
| The design leaves an operation unclear | Record the exact ambiguity. An untested sketch cannot establish missing implementation. |

Give each requirement two independent assessments.
A deferred feature can be missing by design. Source alone does not demonstrate
that a behaviour works.

| Design status | Meaning |
| --- | --- |
| Approved | The current design requires this behaviour. Record whether it belongs to recovery. |
| Proposed | The owner has yet to decide. |
| Deferred | The owner has explicitly placed the work later on the roadmap. |
| Retired | The owner has deliberately removed the requirement. |
| Disputed | The evidence conflicts and needs reconciliation. |

| Implementation status | Meaning |
| --- | --- |
| Verified | Behavioural evidence demonstrates the requirement under the stated conditions. |
| Implemented | Source is present. Execution evidence remains outstanding. |
| Partial | Some required scenarios work. Identify which ones remain. |
| Missing | The required behaviour is absent after checking possible alternative mechanisms. |
| Divergent | Actual behaviour contradicts the requirement. |
| Unknown | The available evidence is insufficient to decide. |

A useful gap record includes a stable requirement reference, its source and latest ruling,
the expected scenario, both statuses, the assessed commit, code and test links, observed
results, limits of the evidence and the next decision or action. Reuse existing records
where possible. Include the author’s composition and any material scaling constraint.
Use the smallest check that would change a decision. Keep untested claims
distinguishable from failed checks.

## From an agreed gap to an OpenSpec change

The ordinary workflow is to explore, propose, review, apply, verify and archive. Each
change can be narrow enough to review independently. The proposal explains why the change
is needed, the spec updates describe observable behaviour, the design explains the
technical approach and the tasks list the work and checks.

| Codex skill | Use |
| --- | --- |
| `$openspec-explore` | Investigate evidence and unresolved decisions without implementing a change. |
| `$openspec-propose` | Turn an agreed objective into a proposal, spec updates, design and tasks. |
| `$openspec-update-change` | Revise a plan when the design changes. Revisit affected scenarios and dependencies. |
| `$openspec-apply-change` | Implement tasks once the change is ready for implementation. |
| `$openspec-verify-change` | Review the implementation against the change. This optional skill was absent from the initial installation. |
| `$openspec-archive-change` | Finish a completed change, incorporating its spec updates into the main specs and retaining the change history. |

For the optional verification workflow, OpenSpec provides `openspec config profile` to
select skills and `openspec update` to refresh the project. Both affect setup and were left
untouched. See the upstream [concepts](https://github.com/Fission-AI/OpenSpec/blob/main/docs/concepts.md)
and [workflows](https://github.com/Fission-AI/OpenSpec/blob/main/docs/workflows.md).

Useful read-only commands from the checkout root include the following.

```sh
openspec list
openspec list --specs
openspec validate --all --strict
```

The first two list active changes and main specifications. The third checks the structure
of OpenSpec artifacts. It cannot verify the design, execute Hamlet scenarios or assess
the Markdown review notes in this folder.

## Proposed guidance for future agents

These are recommendations for later review before any change to
[`openspec/config.yaml`](../config.yaml).

- Use code and observed results to establish current behaviour. Use the latest accepted
  rulings to establish intent.
- Require efficient primitive composition. Prioritise repeated runtime cost over
  one-time compilation and keep scenario rules in author declarations.
- Cite the source of each recovered requirement. Treat unexplained absences as questions.
- For a removal, explain what users lose, why the change is deliberate and how to migrate.
- For a replacement, demonstrate equivalence for every scenario it claims to preserve.
- Identify affected interfaces and protect unrelated behaviours with regression checks.
- Record what was executed, on which revision, the results and any remaining uncertainty.

Once the material is reviewed, tracking the agreed records in Git would make their history
available alongside the implementation. The [exit checklist](README.md#proposed-exit-checklist)
is the proposed basis for deciding when to move from recovery to ordinary development.
