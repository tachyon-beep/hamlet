# Which parts of the design belong to recovery?

[Exit recommendation](recovery-exit.md) · [Capability map](capability-map.md) ·
[Implementation evidence](GAP_ANALYSIS.md) · [Review by audience](#decisions-and-audiences)

The [eight repairs](recovery-exit.md#repair-order) cut across all seven reviews.
The numbers in the middle column refer to those repairs. This index
accounts for all 60 capabilities. Read across a row before
deciding what to build. For example, a missing final reward calculation
and a full curriculum with changing weights share a dependency. Fixing
the first leaves the second open.

**Before exit** includes repairs, existing behaviour to preserve and
specific unresolved checks. A check closes when evidence settles it.
**Later** applies John’s ruling to the work that would extend today’s
experiments. It preserves the design, including experiments recovered
from old proposals. It assigns no delivery date. A newly demonstrated
loss or a failed current path brings the affected part back into review.

**21 December 2026 · [eight approved decisions](design-review.md#authoring-the-eight-decisions).**
Read these as refinements to the capabilities below. The author controls
experiment behaviour in VFS. A stage can change which examples teach the
learner without changing permissions or enabling a new training method.
The next Q head schema revision, the first shared world and the first
external training profile each have their own scope.

## Authoring and world rules

| [Map](capability-map.md#authoring) | Before exit | Later or deliberately superseded |
| --- | --- | --- |
| AU1, AU2 | 1–2. Start from editable YAML, vary a mechanic and reuse ordinary rules without changing meaning. | [Starters and expansion](architecture-review.md#starter-output-and-settings--au1-au3-au4), versioned libraries, publishing and editable forks. |
| AU3, AU4, AU5 | 1, 6. Identify sources, overrides, effective behaviour and incompatible edits from validation to launch. Keep the engine’s detached load working. | Full field tiers, [standalone launch and remix](compiler-review.md#decisions-from-this-review) and distribution. |
| AU6, AU7 | 1–2, 4. Preserve transforms and warn about known costs, clipping and ambiguity. Check sparse membership and recipient bounds. | Add a primitive only where efficient composition fails. Future advanced operations require explicit opt-in. |
| AU8 | Keep compiler feedback accurate for editors. | [Build the web authoring workflow](visualisation-gap-analysis.md#teaching-and-authoring). |
| WO1 | 3–4. Preserve aspatial play and working movement, repair geometry, clocks, visibility and placement. Justify actual limits. | [Complete the core ranks and controls](strata-review.md#what-belongs-in-the-design), paths, mixed locations, continuous walls and extended networks. |
| WO2, WO3 | 2–4. Keep values, ownership, writes, ordering, history and random sites coherent. | [Bounded changing needs and sparse relationships](vfs-gap-analysis.md#what-survived-only-in-older-code). Q6 retired arbitrary live schema changes. |
| WO4, WO5 | 4. Identify chosen targets and preserve legal actions, elapsed commitments, refunds, effect lifetimes and delayed writes. | General target selection, richer bindings and independent cancellation where a real author task needs them. |
| WO6 | 4. Verify workable collections and repair disproportionate storage. Keep placement, reference and ownership distinct. | [Direct creation in a collection](uac-gap-analysis.md#creating-and-carrying-objects) remains a proposed operation. A built-in inventory would violate the design. |
| WO7 | Preserve reproducible generated inputs. | [Typed external recordings](execution-review.md#give-the-world-a-recording) with cursors and authored interpretation. |

## Agents and brains

| [Map](capability-map.md#brains) | Before exit | Later or deliberately superseded |
| --- | --- | --- |
| AG1, AG2 | 3–4. Keep one actor per independent world with isolated resources. | [Two in one world](#the-first-milestone), then richer groups and competition. Retire cross-world contention. |
| AG3, AG4, AG5 | 2–4, 8. Follow permitted information to each reader. Preserve item joins and filtered reductions, including empty populations. | Multiple observers, within-world rank, larger rosters and general group operations. Check an actual need before specifying a new fold. |
| AG6 | Check other channels when an author hides a fact. | [Structured and image observations](visualisation-review.md#give-an-agent-eyes) from declared sensors independent of the viewer. |
| BR1, BR2, BR3 | 1, 3, 5–7. Show the selected brain, actual updates, mask, payment and errors. Keep private and shared learning distinct. | [Direct Q field checks](compiler-review.md#which-head-settings-apply) at the next head schema revision. Independent authored policies, component objectives and freezes. One accountable updater per live parameter set initially. Respect [hard vetoes in selection and valuation](bac-review.md#which-choices-can-teach-a-value). Never invent a fallback. |
| BR4, BR5, BR6 | Preserve the shared learner across independent worlds. | Bindings and reassignment, simultaneous proposals, arbitration, rivals and self-play. |
| BR7, BR8, BR9, BR10 | Protect the evidence used by current decisions. | Foresight, teacher and peer learning, action and goal prediction, addressed signals and their costs and delays. Old [message storage](GAP_ANALYSIS.md#what-the-old-message-tests-covered) proved no delivery to a second acting recipient. |
| BR11, BR12, BR13 | 2, 4. Preserve deliberate input selection and masking on the current path. | Imagined experience, beliefs, component-specific routing and separate models for training and play. |
| BR14, BR15, BR16 | 3, 5–6. Keep recurrent state, replay histories and exact episode recovery coherent. | Independent memory, gradient spans, reconstruction, and teacher selection across swaps. Q9 retired the [old execution graph](architecture-review.md#bac-lost-more-than-one-kind-of-detail--br116-ob2-tr14). |

## Training, observation and handoff

| [Map](capability-map.md#experiments) | Before exit | Later or deliberately superseded |
| --- | --- | --- |
| EX1, EX2, EX3 | 2–6. Separate facts, stopping, verdicts, paid reward and learning. Preserve term detail, deterministic draws and independent worlds. | Participant endings with others still active, shared credit and [scheduled rescoring](GAP_ANALYSIS.md#when-the-reward-changes-during-a-run). |
| EX4, EX5 | 6–7. Respect training clocks. [Advance and retreat automatically](recovery-exit.md#7-restore-lost-training-controls) with one learner, a declared measure, explicit replay eligibility and resumable stages. | Wider compiled curricula, manual interventions, new compatible lessons and changes across populations. |
| EX6 | Keep author measures distinct from rewards. | Q21 evolution follows independent learners. Specify [inheritance for each component](execution-review.md#change-the-lesson-or-the-population) in VFS. |
| EX7, EX8, EX9 | 6. Preserve finite training and show the work behind a comparison. | Continuing worlds, declared sets of trials and a separate human demonstration recorder. Human play remains deferred. |
| OB1, OB2, OB3 | 5, 8. Watch actual training, identify the decision and read the correct payment, outcome, event counts and denominator. | Richer traces of new brain components, leaderboards and optional self-reports. |
| OB4, OB5, OB6 | 3, 6–7. Isolate baselines, compare eligible variants and retain useful candidates alongside the recovery save. | Independent validation trials and study orchestration. [Unseen-case claims](execution-review.md#choose-which-save-to-test) need disjoint exposure history. Unknown exposure still allows an otherwise valid descriptive pair. |
| OB7, OB8 | 8. Keep the right lane, perspective, coordinates, playback and occupancy visible. | Standalone restricted replay, new capture windows, slices and a rotatable 3D camera. |
| OB9, OB10 | 8. Recover possible dependencies. Keep them distinct from actual changes and from synthetic scores. | Full causal inspection and isolated tests on authored hypothetical inputs. |
| TR1, TR2 | 3, 5–7. Preserve episode continuation and trainable in-Hamlet reuse. Explain changes in meaning. | Tick saves, continuation of new schedules and multi-component transfers. |
| TR3, TR4 | 1, 4, 6. Preserve the meanings of inputs, actions and timing. | [First external profile](execution-review.md#hand-the-model-to-a-developer) uses a stateless token-set encoder, Q head and one-step DQN. The developer's plugin must update inherited parameters from new game experience. |

## The first milestone

**John placed the second worker first after exit.** Keep the same world
count and shared brain. Change only the active count in a group with room
for two. Check both observations and actions, then two requests for one
remaining unit under an authored rule. Preserve a separate world as the
isolation control. Define [what happens on the last departure](schoolyard.md#after-the-last-worker-leaves)
in VFS. Immediate closure is a valid first example. A world that stays
open needs explicit unattended behaviour and a stop or admission rule.
[Separate brains](README.md#first-milestone-after-recovery)
follow. [Teaching quality](../../docs/architecture/OPEN_QUESTIONS.md#step-b-and-teaching-quality)
remains a separate investigation.

[Q22](../../docs/architecture/REFERENCE_EXPERIMENTS.md#what-can-i-run) calls for
reference packs in CI. Use the one-worker draft for recovery checks.
It sits [outside normal discovery](../../scripts/validate_compiler_cli.py#L12-L12).
Keep the shipped Schoolyard reference with [A20](../../planning/release-0.2.1/ACTIVITIES.md#phase-6-reference-packs-in-ci-1-activity).
Independent galaxies exercise isolation. The competing-empires reference
still needs genuine rivalry. Leave the full reference commitment open.

## What a replacement has to preserve

- A bounded token and [an explicit distance](strata-gap-analysis.md#giving-the-worker-a-distance-reading)
  can preserve information about scale. [The old 100D factories](GAP_ANALYSIS.md#changing-the-size-of-the-world)
  moved an agent directly. Full 100D packs already failed then. Investigate
  avoidable ceilings now without promising a run beyond technical limits.
- [A handler shared a reference](uac-gap-analysis.md#what-the-old-sharing-tests-show)
  and an [old claim selected a winner](GAP_ANALYSIS.md#who-gets-the-last-unit).
  Restore those author outcomes in the first shared world. Keep world
  isolation intact. Separate worlds never compete for the same object.
- [The old selectors](visualisation-gap-analysis.md#what-the-recorder-keeps)
  could choose episodes the writer never recorded. The old synthetic
  novelty map used invented inputs. Preserve both ideas as extensions.
  Restore actual occupancy from recorded activity now.
- A subject line can overstate delivery. The historical export task
  at `5fbf5961e89:docs/tasks/TASK-008-MODEL-ABSTRACTION-AND-EXPORT.md:3–9`
  says planned. The commit added two documents. It establishes no
  working external handoff. Protect the trainable interface now.

## Decisions and audiences

The audience effects are review judgements. **A cost** can mean waiting
for a capability, additional computation or a limit on what the evidence
can establish.

| Timing decision | Enthusiasts and ML fans | Game developers | Researchers |
| --- | --- | --- | --- |
| John · Fix present defects and restore proven losses. Skip work overtaken by a replacement. | Regain real training observation and honest reports. The editor and demonstrations come later. | Trust what a model received and keep training inside Hamlet. External handoff remains outstanding. | Recover isolated comparisons, reward records and controls. Full studies still require orchestration. |
| John · First shared-world pair after recovery | A simpler, trustworthy first experiment. Competition waits. | Independent worlds stay isolated. A rival cannot yet influence the prototype. | Cleaner controls now. Strategic interaction waits. |
| John · Restore automatic progression and retreat before exit | An adaptive challenge can ease off as a learner struggles. Training controls take more setup. | Studios can test a staged lesson before building a larger simulator. Stage compatibility limits changes. | A recorded progression can be reproduced. Adaptive and fixed training have different conditions. |
