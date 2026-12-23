# Hamlet design decisions

Start with the [later amendments](#later-amendments)
to q1–q66 and the [eight decisions from the audits](#decisions-from-the-three-audits)
for the latest authoring rules. [CHANGES](CHANGES.md) retains the original
numbering and reasoning. The original entries below are dated. Later rulings
change only the points they address. A merged change can establish behaviour
without revising the design.

Global q1 puts several agents in one world before several brains
([Step B before Step A](AGENTS.md#5-the-path-from-s1-a44-built-multiple-agents-pending)).
The first question in [Runtime §14](RUNTIME.md#14-runtime-decisions)
concerns deriving the training roster and belongs to q58. The numbered
decisions describe required outcomes. Use each chapter's status for
delivery.

**Status, 12 Dec 2026: all 66 questions decided** (62 to 66, found late, in group H). John accepted both proposals (55, 56), all 23 [OBVIOUS]
defaults in group B, my leans in groups C, D, E and F, the two group G defaults and the five
leftover parts at the end of group B, all recorded in CHANGES.md and the documents. The two token
points were ruled in his local session's v3 (group G). Standing policy added with the last batch:
**no backward compatibility until Hamlet is a working product people use** (HLD.md §1).

How to answer: a number and a word ("31: substrate"), or "accept my leans on C" and the like. Anything you don't rule on stays open; nothing here
is decided by silence.

Groups:
- A. The two proposals (55, 56): accepted 12 Dec
- B. The [OBVIOUS] batch (23): all accepted 12 Dec
- C. Real calls that block step B design (4): leans accepted 12 Dec
- D. Real calls on direction that don't block step B (13): leans accepted 12 Dec
- E. Later, once several brains exist (step A) (5): leans accepted 12 Dec
- F. Housekeeping (6): leans accepted 12 Dec
- G. Follow-ups from the molecule ruling (2): defaults accepted 12 Dec; two token points ruled in v3
- H. Found after the last batch (5): leans accepted 12 Dec

---

## A. The two proposals: both accepted by John, 12 Dec 2026

Recorded in CHANGES.md (q55, q56), CAC.md §3, RUNTIME.md §10 and EXPERIMENTS.md §4.

| # | Proposal | My lean |
| --- | --- | --- |
| 55 | **Reward drift.** A reward weight may change mid-run only as a declared CAC step, with: rewards stored per drive term so replay can be rescored with the new weights; a ramp over a declared number of batch episodes, not a step; progress judged by a declared measure, never by return; the term list fixed, only weights move (CAC.md §3). | Yes. Note the knock-on in B: q16's default puts the drive in the define tier and q51's says no stage may change a define. Those three can't all hold unless the term list is define-tier and the **weights** are user-tier fields (q15's per-field default). Accepting 15, 16, 51 and 55 together means exactly that, and I'd record it so. |
| 56 | **Evaluation worlds.** Each experiment declares one held-out world set, disjoint from training, used to score every run in it, instead of borrowing the training run's roster (RUNTIME.md §10). **[OBVIOUS]** Policy it hides: what counts as a fair comparison, and whether a run is ever scored on worlds it trained on. | Yes. It also makes run-vs-run comparison (q20) cheap. Whether the training roster may default to `w0..wN-1` is split out as q58. |

---

## B. The [OBVIOUS] batch: all 23 accepted by John, 12 Dec 2026

The defaults in the third column are the rulings. The "My lean" column's additions beyond a
default (for example q18 landing with starters, q25 building `rank_scaled` later, q57 sharing the
token hash move) are proposals, not rulings.

Each default looks like a no-brainer; the right column says what you'd be deciding by accepting
it. "Now" marks the ones step B needs before design starts.

| # | Question | Obvious default | Policy it hides | My lean |
| --- | --- | --- | --- | --- |
| 3 | Is each agent's reward its own? (now) | Computed from the agent's own row; team terms only where declared | Whether agents in one world are rivals, a team or indifferent: the experiment's social design | Accept |
| 4 | Per-brain learner and γ (step A) | One learner per brain, each with its own γ; shaping evaluated per brain | Whether two minds in one world may value the future differently and still be one comparable experiment | Accept, with γ required per brain (no default) |
| 5 | Items and affordances as groups beside agents? (now) | One group mechanism for all three | The nouns a student sees; "everything is a group" is simpler for the compiler, maybe harder to teach | Accept, and keep "agent", "item", "affordance" as the author's words via templates over the one mechanism |
| 6 | Instance capacity (now) | A maximum fixed at compile | Withdraws README's promise of variables created at run time; a world can't grow past its declaration | Accept |
| 8 | What a brain/agent reads of others (now) | Only declared exposure, filtered by the stratum's vision | What information agents are entitled to: the core of any deception, fairness or partial-observability experiment | Accept |
| 12 | Bars (needs, decay, cascades) | A template over rules | Whether survival vocabulary stays first-class or becomes one optional kit | Accept; it follows from "no built-in survival" |
| 15 | What a tier attaches to | A per-field property | What a user may change without making it a different experiment, so what a published result promises | Accept; it's also what makes 55 coherent |
| 16 | Drive, terminals, measures | Drive and terminals are define; measures are user settings | Changing reward or ending makes a new experiment, changing a measure doesn't | Accept, read as "drive's term list is define; weights per q15" |
| 18 | Compiler enforces no hidden defaults | Yes, in the compiler, not a lint | How strict Hamlet is with beginners: every omitted field is an error unless a starter fills it | Accept, but land it with starters (q17) so beginners aren't walled off |
| 19 | Clock and curiosity annealing read what? | A declared measure, not survival time | A run that declares no measure can't anneal or advance at all | Accept; refuse at compile any annealing that names no measure |
| 22 | Reference experiments as yardstick, compiled in CI | Yes | These three become the definition of done, so they set what gets worked on first | Accept, and add the A-against-B pair, since comparing is half the kit's purpose |
| 23 | Front-end schema from the family DTOs | Generate it | The DTOs become a public contract; changing one becomes a breaking change | Accept |
| 24 | `writable_by` binds the engine's own dynamics | Yes | Declarations are law for the world's physics too, not only for agents | Accept |
| 25 | Surface that parses but never runs | Refuse or cut it | Withdraws features the docs and README advertise | Accept: refuse with a clear message now; build `rank_scaled` after step B, since it's the one with a real use |
| 26 | Thresholds raw or fractions; costs on any variable | Raw values; costs on any bounded variable | Drops the meter-centred, embodied vocabulary from the author's surface | Accept |
| 38 | Simultaneous actions on one thing (now) | A declared tie-break, seeded and recorded | Fairness: an implicit slot order favours agent 0 in every symmetric game | Accept |
| 39 | What an agent observes of others (now) | As q8 | As q8 | Accept with q8 |
| 41 | Cooperating brains within a tick (step A) | One tick of latency, no mid-tick re-encoding | Whether cooperating brains are one mind in one moment or separate actors who must wait to hear each other | Accept |
| 47 | Drift limit | Nothing may move the brain's contract hashes | How much a run may change and still be one experiment with one result | Accept |
| 48 | Capacity for growth (CAC view of q6) | A maximum derived from the plan at compile | As q6 | Accept with q6 |
| 51 | Drift plan tier; may a stage change a define? | User tier; no stage changes a define | Whether an experiment may change physics mid-run; a yes makes "same world" claims unsafe | Accept, with 55's weights as user-tier fields, not defines |
| 57 *new* | The q head's fixed activation, layer norm and dropout (BAC.md §2.2) | Declare them like the encoder does | Moves `brain_hash`, so every existing checkpoint stops matching: rule purity over backward compatibility | Accept, and do it in the same hash move as the token change so checkpoints break once, not twice |
| 58 *new* | May the training roster default to `w0..wN-1` from the world count (RUNTIME §14 q1, rest of q56)? | Yes, expanded at compile and shown by `inspect` | What "no hidden default" means: is a value derived visibly from a declared one hidden or not? The same line decides starters (q17) and plan-derived capacity (q48) | Accept: derived and recorded isn't hidden. Keep the roster in the run, not a separate file |

Leftover parts not covered by the accepted defaults (all accepted since):
- **Accepted 12 Dec 2026.** q15: may operator config live outside the pack? (Lean: yes, since it describes the machine rather than the experiment, with every value recorded in the run record.)
- **Accepted 12 Dec 2026.** q18: remove the affordance and item hidden defaults before the hash move, or with it? (Lean: with it, so packs break once.)
- **Accepted 12 Dec 2026.** q22: add an A-against-B pair and an items-and-effects experiment to the yardstick? (Lean: yes to the pair.)
- **Accepted 12 Dec 2026.** q25: a compile-time advisory channel for "looks wrong but may be intended", or all in `check`? (Lean: all in `check`, so `compile` only accepts or refuses.) **Timing revised on 20 December.** See the [diagnostics amendment](#later-amendments).
- **Accepted 12 Dec 2026.** RUNTIME.md §14 q1: should the world roster stay a separate file from `run.identity.worlds`? (Lean: no, keep it in the run.)

---

## C. Real calls that block step B design: John accepted all four leans, 12 Dec 2026

| # | Question | Default today | My lean and why |
| --- | --- | --- | --- |
| 7 | When an agent instance finishes mid-episode: does it leave, stay brainless, or wait? | None; with one agent per world the episode just ends | A required per-group setting with no default; build "leaves" (presence 0 until the episode ends) first, because it needs no new machinery and keeps capacity fixed |
| 27 | `sum_agents` (#117) first, or general filtered reductions (`mean_over(villager, health, where: alive)`)? | #117 is the narrow one | General filtered reductions. Your fitness example (average health of the living) already needs a mean and a filter, so `sum_agents` would be thrown away |
| 31 | Location: an agent's declared variable, or substrate state keyed by instance? | Substrate state, one position per world | Substrate state keyed by instance, exposed read-only as a variable. The stratum keeps owning geometry and movement rules; rules can read location but can't teleport around movement costs. **Movement cost amended 22 December 2026.** See [move functions](#move-functions). Your agent definition still holds, because the agent sees it as one of its variables |
| 33 | Occupancy, collision, spawn separation, agents as obstacles: stratum define or group declaration? | Not built | Split: the stratum declares what space allows (can a cell hold more than one thing); each group declares whether its instances block. Spawn separation goes with spawning, on the group |

---

## D. Real calls on direction: John accepted all 13 leans, 12 Dec 2026

| # | Question | Default today | My lean and why |
| --- | --- | --- | --- |
| 10 | Is the primitive test right (own semantics, can't be composed)? | Proposed in PRIMITIVES.md | Yes |
| 11 | Object array: a member of a group (an agent's `bag`), its own group with an owner, or either? | [Named collection members](VFS.md#91-capacity-and-storage) | A member of a group first. Ownership as its own group is a later template. |
| 13 | Affordance: primitive, or template with multi-tick progress as the primitive? | Core entity today | Template, with multi-tick progress as the primitive part |
| 14 | Where templates live; may a pack define local ones? | No template stage | A versioned `std/` library in the repo, and yes to pack-local templates, namespaced and hashed as expanded |
| 17 | Starters: named fragments expanded at compile, files written into the pack, or both? (with UAC q2: a shorter on-ramp for the high-school example) | None | Both: `learner: {starter: small_dqn_v1}` expanded and shown by `inspect`, plus a command that writes the files out when a student wants to edit them. This is the on-ramp |
| 20 | Build run-vs-run comparison with step B, or wait for brain-vs-brain? | Not built | Build a minimal run-vs-run (one measure, the held-out worlds from 56) right after the evaluator fix. It's half the kit's purpose and 56 makes it small |
| 28 | Neutral meter vocabulary? May a meter be hidden from the agent? | Embodied (`recovery`, `lethal`) | Neutral spelling, with the hash move; yes, existence and exposure are separate |
| 29 | Exposure set per level or per experiment? | Per pack | Per experiment, since it moves the token schema; levels vary presence, not exposure |
| 45 | CAC: a sixth pillar, or a section of EXPERIMENTS.md? | Drafted as a pillar | Pillar. It owns its own compile step (every stage compiled) and its own record |
| 49 | May a person change a running experiment by hand? | No | Yes, as a logged manual stage in the run record, with the run marked hand-steered so it isn't compared as if it weren't |
| 50 | Does evolution move into CAC? | In EXPERIMENTS.md | No: CAC may schedule generation boundaries, but the selection operators stay their own thing |
| 52 | Keep YAML, move to a typed config language, or several formats? | YAML | Keep YAML for now. The DTOs are the contract and the web front end will write most configs, so a format change can wait until people actually hand-author big packs |
| 59 *new* | Curiosity is declared in the drive but is a training device: move it to the learner? (BAC.md §2.1) | In the drive | Move it to the learner, still in the run's identity. Intrinsic reward is a training aid, not the world's question; today changing it counts as a different drive and blocks transfer |

---

## E. Later, once several brains exist (step A): John accepted all five leans, 12 Dec 2026

| # | Question | My lean |
| --- | --- | --- |
| 2 | Random brain set drawn once per run or per episode? | Require an explicit choice. Support both cadences, seeded and recorded. Per run is easier to compare. [Step A assignment is pending](AGENTS.md). |
| 21 | Evolution set (tournament/truncation, elitism, weight noise, fitness = measure); before or after per-brain learners? | Right set; after per-brain learners |
| 40 | Credit between cooperating brains: shared team reward, a reward per brain, or both? | Both allowed, each declared; start with shared team reward, the drink example works with it |
| 43 | Self-play against frozen checkpoints: how is the pool declared and sampled? | Yes; a pool of the last N checkpoints, sampled uniformly by a seeded draw, N declared |
| 44 | Brains competing inside one agent: what arbitrates, and what do losers learn from? | An arbiter brain is the general case, but start with fixed priority; losers learn off-policy from the executed action |

---

## F. Housekeeping: John accepted all six leans, 12 Dec 2026

| # | Question | My lean |
| --- | --- | --- |
| 9 | Confirm the three-layer cognitive topology is retired; filter pipeline in 0.2.0 or later? | Retired; later |
| 30 | What does the `structure` token carry; walls for continuous arenas? | One token per blocked region, capped; continuous walls later |
| 32 | `time_in_window`'s period: `day_length` or an argument? | From `day_length` |
| 35 | One artifact per pack: cache key, and does a run name its level at launch? | Keyed by pack content hash; yes, the level is named at launch |
| 36 | Export: reuse transfer's checks? A command for `transfer_artifact`? | Reuse the checks; the command can wait |
| 37 | Bring the `internal/` audits into the repo? | No, the docs stand alone |

(q19's second half, "is the curriculum static by design?", is answered by CAC superseding
`curriculum/`.)

---

## G. Follow-ups: both defaults accepted by John, 12 Dec 2026; two token points ruled in v3

John's molecule ruling (12 Dec 2026, PRIMITIVES.md §1, §2, §4): a template (his proposed name, a
molecule) is made only of primitives (atoms) and adds no behaviour; users write libraries of them
in YAML or similar markup, never Python; anything they can't build is a gap in the primitive
library. It fits q10, q13, q14 and q52 as decided. Two questions it opens:

| # | Question | Obvious default | Policy it hides | My lean |
| --- | --- | --- | --- | --- |
| 60 | **[OBVIOUS]** Can a molecule use another molecule? | Yes, pinned by version; everything expands in the end to atoms | Libraries depend on each other, so one `std/` fix reaches every library built on it (the `<String.h>` problem); "only ever made of atoms" could also be read as forbidding it | Accept the default |
| 61 | **[OBVIOUS]** Can a user's library be used outside the pack that wrote it? | Yes: its own namespace and version, imported by name, hashed as expanded, like `std/` | A library ecosystem: someone decides where shared libraries live and who may publish | Accept the default; where they live can wait |

Two points from John's token identity rulings (VFS.md §5.1, §9.2) that his local session didn't
settle:

- **Ruled 12 Dec 2026 (v3 from John's local session).** Join key (q53, Gemini G-1): items carry
  no profile in their token and are interchangeable; a profile reaches the brain through its
  variable rows, keyed by profile and variable, and the join back to the item goes through
  `owner_slot`. Agents have no key while each world holds one agent; v3 lists four things the lane
  must not build so one can be added later (listed in VFS.md §9.2).
- **Ruled 12 Dec 2026 (v3).** Twin refusal under `slot_identity: none`: flat MLP never refuses;
  feedforward set brains refuse; recurrent set brains compile with warning R6 and a
  `history_only` stamp (measured: they recover twins from history, 1.25× to 10.5× slower, 2 of 5
  seeds failed on one setup); the linear, mean-pooled set brain refuses only twins whose presence
  varies and is stamped `sums_only` wherever report R1 fires. RL training with sequence replay is
  not yet measured (VFS.md §5.1).

---

## H. Found after the last batch: John accepted all five leans, 12 Dec 2026

A check before regenerating the PDF found five "Open question for John" boxes that were never
numbered, like 57 to 59 were. John accepted all five leans ("Record all five").

| # | Question | Obvious default | Policy it hides | My lean |
| --- | --- | --- | --- | --- |
| 62 *new* | [OBVIOUS] The space-and-time facts the level `curriculum` family carries today (`active_vision`, `vision_range`, `active_temporal`, `day_length`): defines or user settings? (STRATA.md §1) | Defines, like stratum and arena; they move into `level.yaml` with the fold (q46) | Whether a user may change what agents see, or how long a day is, and still call it the same world | Accept the default |
| 63 *new* | [OBVIOUS] Mixed axes (a continuous plane plus a discrete floor count): how do metrics, movement and partial visibility compose? (STRATA.md §11) | Refused until a reference experiment needs one | Which kinds of world Hamlet supports at all; the Stellaris-like experiment may be the first to ask | Accept the default |
| 64 *new* | May a brain get privileged reads beyond its agents' observations (centralised training, a shared team critic)? (VFS.md §11) |  |  | For training only, declared per brain, never when acting. Not needed while cooperation uses a shared team reward (q40); it comes with a learner beyond DQN |
| 65 *new* | [OBVIOUS] Do competing brains get an access boundary of their own, beyond per-variable access? (VFS.md §11) | No: access stays per variable and per observer instance, and brains act only through agents | What rival brains are entitled to know about each other: the fairness of any competition result | Accept the default |
| 66 *new* | [OBVIOUS] Is a richer actor set (more readers and writers than engine and agent) in scope before agents per world? (VFS.md §11) | Built with step B, not before | Whether access control is built ahead of the thing it governs | Accept the default |

## 13 Dec 2026: rulings after the reconcile against main 00f971ec

John's rulings of 13 Dec, made after checking the 66 against main 00f971ec (PRs #121 to #125):

- **Where the rulings live:** in the repo, `docs/architecture/`, replacing the six old files,
  with this list and CHANGES kept as the decisions log.
- **q27, q30, q32, q58 stand.** Four PRs landed against them on 12-13 Dec: the unfiltered
  `sum_agents` family (q27), one `structure` token per blocked cell with no cap (q30),
  `time_in_window` with an explicit period (q32) and a separate world-roster JSON file (q58).
  The ruling wins and the code is to be undone. Not done yet at 00f971ec.
- **Item join (q53a, v3 §2.4):** v3's premise does not hold in code. The `item` token's
  `owner_slot` originally described the holder's inventory slot. An item's `variable_element`
  rows carry the item's own slot. Ruled: the item token gets its own slot field beside the
  holder's slot (option a). Built in 0.2.1 as `item_slot`, with encoding `token-2.1`
  ([items reference](../config-schemas/items.md#item-observations)). A44 now lets the
  author choose which collection supplies `owner_slot`. The 20 December clarification
  puts pickup, use and drop in editable pack programs. The engine supplies only the
  underlying operations. See [the primitive test](PRIMITIVES.md#2-what-a-primitive-is).
- **One more schema move:** q57, q30, the item slot field and the leftover hidden defaults (q18)
  go in one move, so packs and checkpoints break once. Standing rule (his words): "schema
  changes are pre-approved if they're for sound technical reasons (under the same no tech debt
  rule)".
- **q34 revised:** keep live mid-episode RNG custody, since it works and is tested. The 11 Dec
  re-seed ruling meant "nice to have but other priorities", not a wish to remove working code.
  Episode-boundary re-seeding of the effect streams stays as built.
- **README:** it "describes what it is meant to do with a gap indicator where appropriate - or
  possibly a table saying 'here's the intent and actuals'". So intent the code does not meet
  (held-out evaluation, for one) is marked as a gap, not removed.
- **Open defects:** the 57 defects Hamlet's session listed on 13 Dec are triaged, merged or
  split at will and filed as GitHub issues.
- **Still open:** whether the learning check counts as passed for the step B gate (q53). It
  landed in #125, but L0_5_dual_resource and L1_full_observability only tie a policy that waits.
  *Settled 16 Dec:* the owner [authorised step B](#step-b-and-teaching-quality).

### Release 0.2.1 decisions

These decisions followed the initial 13 Dec review.

- Land changes, including #179 through #184, on `release-0.2.1` through
  reviewed branches. PR #185
  remains on `main`. PR #187 brought its documentation to the release branch.
  The release branch reaches `main` at release.
- Separate work owns the CI configuration. Report a blocked check to the owner.
- Combine the level and token changes, expression and evaluation declarations,
  measures, learner settings, explicit fields and renames in one migration.
  Change each affected format version once. The migration covers A05,
  A07, A08, A10–A16, A18 and A19.
- Keep the rulings above on schema changes, q27, q30, q32, q58, the
  item's own slot, mid-episode RNG custody and README gap markers.
  Require explicit settings and a single spelling for each concept.
  Remove superseded interfaces without compatibility shims.
- Preserve the entire contribution from each branch or external repository
  before retiring its branch. Keeping its Git history is optional.
- Codex implementation agents use the Sol model. The integration agent
  coordinates their work, reviews each contribution and checks the complete
  migration before merging.

The [integration record](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/WORKPLAN.md) tracks the
result of these decisions, including the item slot and held-out evaluation.

## 15 Dec 2026

**Terminal precision (release question Q2).** Keep comparing the stored float32 values.
Rounding may shift a terminal by a tick. Have `check` warn about sampled thresholds close
to the rounding error. The warning is advisory. It does not change a predicate, the
winning terminal or the tick when an episode ends. No tolerance field is needed in packs.

## 16 Dec 2026

### Step B and teaching quality

> Allow step B and track teaching-level quality separately

The [held-out study](../experiments/learning-0.2.1.md) completes the evaluation
requirement for release question Q1. Work on multiple agents per world may begin.
The single-agent levels still need investigation. With exploration off, the trained
L0_5 and L1 checkpoints chose WAIT throughout evaluation.

### Item identity

> Flag item identity for design review now

[Issue #135](https://github.com/tachyon-beep/hamlet/issues/135) is up for review
under release question Q3. The [v3 observation rule](VFS.md#earlier-decisions)
remains in force. A slot links an instance to its exposed state. It does not
identify the authored type. The review must consider what a policy can distinguish
and what survives transfer to a pack with different types or capacity.

The [review](../design/item-identity-review.md) reported on 16 December. The owner
accepted its recommendation and asked for the detailed design to start: item type
identity becomes observable where the author declares it, built with step B's
groups (A44). Until that lands the v3 rule stays in force and no contract changes.
The review also measured that set brains do not learn the item-to-state slot join
with today's coordinate; A44 re-decides that encoding. The part of the recommendation
that changes no contract is built: `check` reports
[aliased item types](../config-schemas/items.md#what-the-brain-sees-of-an-item-type).

On 17 December the owner confirmed the acceptance was of the recommendation as a
whole. That revises the v3 rule that the observation carries no item-type fact:
identity is keyed by item type, and the declared spelling is
`identity: observed | interchangeable`. The
[selector design](../design/item-identity-selector.md#rulings-and-what-remains)
lists what is ruled and what waits for A44.

### Public issue scope

> Open one teaching-quality issue only

For this round of release question Q4, track the teaching-level investigation in
[#213](https://github.com/tachyon-beep/hamlet/issues/213). Keep the rest of the
unfiled work in the [activity catalogue](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/planning/release-0.2.1/ACTIVITIES.md).

## 18 Dec 2026

### A44 groups and capacity

> Accept all five recommendations of the corrected A44 plan

The [A44 plan](../design/a44-groups-and-capacity.md#rulings-18-december-2026) was
corrected after an independent review on 17 December. The owner accepted its five
recommendations as written:

1. One pooled item arena with a selector lane on the item row. A group's capacity is
   a limit on live instances. The design ruled on 17 December stands; a block of rows
   per group is not built.
2. The two `effect_`-prefixed hash keys keep their names in A44, and the lane is
   present only where a level has an observed item group. This sets aside the part of
   the 17 December ruling that had A44 rename them.
3. A `groups` family is declared now, in all 61 packs. A45 and A46 each add a required
   field to it.
4. `item_slot` and `owner_slot` stay published. A `token_set` encoder that joins item
   state does not read them, if the A44 join measurement confirms the join and the
   zeroed arm on rollouts. Otherwise they are read as now.
5. The encoder-side join is a declared, required setting of the `token_set` encoder.

## 19 Dec 2026

### A44 measurement outcome

The condition in decision 4 above resolved to **4(a)**. Zeroing the two slot
coordinates improved withheld-slot means in all eight M1 comparisons but
worsened seen-slot means in three. Both `item_join: coordinates` and
`item_join: members` therefore retain the two coordinates. The
[production confirmation](../experiments/a44-encoder-join.md#p3-confirmation-on-the-integrated-compiler-and-networks)
supports the member join on the tested training slots. See [VFS §9](VFS.md#9-variable-groups-and-instancing)
for the implemented group and selector contract.

## 20 Dec 2026

### Authorship and collections

This implementation note applies the 20 December clarification of q10 and
q11 to [A44 §2.4](../design/a44-groups-and-capacity.md#24-membership-and-bag).
Authors must be able to build inventory from general VFS primitives. A [VFS library](#what-belongs-in-a-vfs-library)
may package those declarations for convenience. The author can edit, replace
or omit the library. It adds no engine behaviour.

If a faithful solution requires Python or is impractical to author or run,
investigate the missing capability. Prefer the smallest reusable operation
that resolves the gap.

[The authoring test](PRIMITIVES.md#2-what-a-primitive-is) applies to the
language, examples and any future libraries. The author needs no Python.

## Later amendments

**20–21 December 2026.** These entries index the decisions in the
[design reviews](../design/capability-map.md). The linked
decisions supply the wording and qualifications. A numbered ruling and
a design review can both apply. The review examples, suggested syntax,
benchmarks and alternative implementations are illustrative.

| Earlier ruling or topic | Decision to carry forward |
| --- | --- |
| Scope and timing · q1, q22, q54 | [Fix current defects and restore proven losses](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/README.md#where-recovery-ends). Where a replacement will overtake the work, preserve the outcome through that replacement. Unwired plans and new capabilities can follow unless a current experiment needs them. Automatic advance and retreat for one learner came first and is built as [practice](../config-schemas/practice.md). The [next milestone](../roadmap.md#two-workers-in-one-world) adds a second worker by configuration at fixed world count with a shared brain. Keep the full rivalry example and separate networks in scope. |
| Composition · q10–14, q60–61 | Apply the [authorship amendment](#authorship-and-collections) to effort and repeated cost. Prefer VFS definitions, preserve permissions, seeded draws, timing, masking and validity, and require [explicit enablement](../design/authoring-from-primitives.md#advanced-primitives-and-explicit-enablement) by the experiment even for bundled libraries. |
| Diagnostics · q25 | [Warn as soon as the facts permit](../design/brains.md#when-should-the-author-see-a-warning). Report predictable consequences at compilation and selected preflight. Qualify sampled findings in `check`. Preserve deliberate expensive experiments within technical and authored limits. Invalid settings still fail. |
| World, payment and judgement · q3, q16, q19, q40, q59 | [UAC supplies facts and stopping predicates](../design/worlds.md#decisions-from-the-walkthrough). [BAC owns reward](../design/brains.md#reward-functions-belong-to-brains) expressed through VFS. Keep novelty configuration with the learner. Separate delivered reward, training targets and optional measures. An event can be reported without ending anything or implying a winner. |
| Acting and learning · q4, q9, q41, q44, q64–66 | Keep the fixed pipeline. Distinguish [models, brain copies, teachers and learners](../design/brains.md#decisions-to-preserve). Support rule-only policies, optional beliefs and foresight, addressed signals, explicit memory ownership and component training. Hard vetoes constrain exploration. Only an authored legal default that passes them can act. A student can imitate proposals and executed actions with separate weights. Observed consequences attach to execution. |
| Space · q30–33, q62–63 | [Discrete lines and direct control belong in core](../design/space.md#what-belongs-in-the-design). Paths can trigger rules between decisions. Declare location or aspatial participation explicitly. Network space is extended. Keep continuous walls and mixed axes deferred on their existing terms. [Move functions](#move-functions) amend the movement-cost part of q31. Use actual [representation limits](../design/authoring-from-primitives.md#spatial-dimensions-without-a-fixed-ceiling). |
| Sharing · q17, q35, q49 | [A standalone experiment](../design/compiler.md#decisions-from-this-review) preserves inspectable expanded declarations. Keep the original fixed and identify editable forks. A declared teaching input may receive compatible lessons later. Record which lessons arrived and the intervention. |
| Assessment · q20, q29, q56 | Keep publication at experiment scope. Allow a [labelled information comparison](../design/variables.md#what-did-the-worker-learn) across independently admitted checkpoints with the physical problem, inputs, protocol and measure matched. Keep practice and validation separate from final evidence. |
| Execution · q34, q36, q45, q47, q51, q55 | [Preserve episode continuation](../design/execution-and-training.md#decisions-from-this-review). The wider design includes completed-tick saves, continuing worlds, typed external events, trial sets and validation selection. A continuing world can advance a reward ramp by ticks or VFS-defined events. Keep fixed terms, rescoring evidence and an independent progress measure. A developer must be able to continue training through their own plugin. |
| Visualisation | [Six decisions](../design/visualisation.md#decisions-from-this-review) cover following real training, separate human demonstrations, restricted standalone replay, spatial exploration, frozen-brain questions and authored sensors. Following real training is built, one world at a time. The other five are [later work](VISUALISATION.md). |

### Independent branches and bounded allocation

**Accepted after the implementation review, 21 December 2026.** John
approved [all five changes](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/vfs-remediation.md#five-approved-repairs). They are built.
An ordinary list expresses sequence. Every branch of `parallel` starts
from the same entry state, including reads in immediate hooks. Siblings
cannot implicitly settle conflicts by executing first. Require disjoint
mutations or one explicit authored resolution. Scheduling happens now,
delivery has its own order and live inputs. Bound work even when one
job can keep scheduling its successor in the same tick.

Preserve first-free selection, typed world-local holders, a result per
attempt and selective release as general [VFS operations](VFS.md#64-occupancy-claims).
The author supplies capacity policy, eligibility, repeat handling,
allocation order and consequences. A technical limit can stop a run.
It cannot choose the experiment's winner or discard excess work silently.

### Clocks and dates

**Owner clarification, 21 December 2026 · q10, q32, q46 and q62.**

The author builds time of day and dates from ordinary VFS primitives.
A likely convenience is a **VFS library**, written in the same declarations
available to authors. No calendar-specific implementation belongs in Python.
The performance goal is for compiled VFS to serve this use directly.
Investigate repeated cost in compilation and execution before considering
a missing general operation. No library name, calendar convention or
performance figure is decided.

The engine supplies the decision tick. Authors define time of day,
operating windows and progress in VFS at the appropriate scope. The
runtime can execute a compiled timer efficiently. The author determines
what advances, interrupts and completes the work. Preserve existing
timing, observations and reproducibility when changing the interface.
See [the clock example](PRIMITIVES.md#clocks-and-dates), [today’s
wiring](STRATA.md#9-time) and the [history of the split](CHANGES.md#time-in-vfs).

q32 chose the period source for the existing `time_in_window` helper.
q46 and q62 specify where the current level settings live and how to
classify edits. Those decisions still explain the format. A calendar
composed from VFS needs no level switch. Keeping time is independent of
scheduling delayed work, ending an episode or advancing a curriculum.

### What belongs in a VFS library

**Owner clarification, 21 December 2026 · q5, q10–14.** Inventory is the
reference example. An object is a group instance. A collection is a
bounded member holding references. The author defines ownership,
eligibility, carrying limits, stacking, splitting, sorting, transfer,
use and disposal. A supplied library and a user library have exactly the
same operations available as a hand-written pack. Each can be replaced
by its visible expansion.

The earlier acceptance of items as entities concerns the ability to
represent an object. It grants no special status to an item catalogue,
item-specific timers or inventory commands. Preserve capabilities
when replacing the [current specialised paths](UAC.md#64-inventory-as-an-authored-program).
[The general VFS rule](../design/authoring-from-primitives.md#prefer-vfs-for-definitions)
also covers the values, conditions and transformations in spawning,
interaction and effect programs. See [which settings belong in VFS](PRIMITIVES.md#which-settings-belong-in-vfs)
and [how the item system arose](CHANGES.md#items-and-inventory).

### Template defaults and execution limits

**Ruled by John, 22 December 2026.** A template may carry defaults for
its own settings, such as 24 hours in a day in `std/time`. They show in
the compiled pack before the run. A template never sets an execution
limit. Only the pack or its starter can. A limit covers the whole world,
so two templates could otherwise bring different values, and importing a
library must not change the experiment's own settings.

The execution limits themselves are required declarations with no engine
fallback, and starters carry the documented starting values. See the
[declared limits](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-complete-command-isolation-and-allocation/design.md#declared-execution-limits)
and [`std/time`](PRIMITIVES.md#41-the-standard-library-target-not-built).

### Agent rows in loops

**Ruled by John, 22 December 2026.** He accepted both defaults after
[a loop crossed worlds in a test](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-complete-command-isolation-and-allocation/design.md#the-cross-world-loop).

| Choice | Ruling | Policy it settles |
| --- | --- | --- |
| Which agents an expression can name | The compiler refuses a `for_each` agent row unless it provably names an agent of its own world, by the rule that already governs reference writes. | A pack never depends on how many worlds share the batch. |
| A null `agent_ref` | The loop visits nobody, as it does for an empty collection. | An author who treats an unset reference as a mistake tests `is_null` explicitly. |

### Move functions

**Ruled by John, 22 December 2026 · amends q31 in part.** Strata provides
a hook for each command and the author has to attach a move function to
it. The command sets the move vector. The function decides the real
movement, if any, and the standard move is times 1.0. The compiler takes
exactly one function per command. That function is ordinary in the C
sense: small, and free to call helpers, including one that records the
unmodified move in VFS. A physics template supplies gravity, drag and lift
as functions the author can call or replace.

John then accepted four [OBVIOUS] defaults.

| Choice | Ruling | Policy it settles |
| --- | --- | --- |
| Longer moves | A move function may send an agent further than the command asked, with no automatic charge. | Charging for distance belongs to the author. |
| Legal moves | The mask judges the move the agent asks for, not the one the function returns. | A list of legal choices does not reveal physics the brain has not been shown. |
| Helper writes | A function lists every variable its helpers write, checked by the compiler. | A library cannot begin changing an author's state without a line in the author's file. |
| Tick length | A pack declares the length of a tick once. Templates take it from there and never supply their own. | A tick has one real-world length, so time and physics templates cannot disagree. |

**What changes in q31.** The accepted wording said rules "can't teleport
around movement costs". The first half stands. Strata owns position, no
rule or function can set a coordinate, and walls and edges still block.
The cost half is superseded for move functions. A long move is free unless
the author charges for it. [q24](VFS.md#43-engine-dynamics-and-the-write-check)
had already made movement costs ordinary authored rules.

Built. See the [`functions`](../config-schemas/functions.md) and [`movement`](../config-schemas/movement.md)
references and the [side view example](../../examples/side_view/README.md). The [design](https://github.com/tachyon-beep/hamlet/blob/b40f5aa2206/openspec/changes/archive/2026-12-23-attach-move-functions/design.md)
gives the reasons for the engineering choices.

### Experiment values and level overrides

**Owner decision, 21 December 2026 · q10–18, q35, q46, q51 and q62.**
Authors must be able to implement any experiment state value in VFS.
World settings should generally accept VFS definitions, including
constants where the compiler needs a fixed value. The same principle
applies to each brain’s reward and teaching weights. If the author
cannot extend a clock into a shift system without Python, find the
missing [primitive or connection to a consumer](VFS.md#experiment-values).
The engine remains responsible for enforcing types, access, isolation
and the timing of reads and writes.

**A level may override a pack constant for a level-scoped product.**
If the change would also specialise a shared product, require an explicit
declaration that the product varies by level. Trace indirect dependencies
too. Refuse an undeclared split and identify the affected uses. Never let
compilation order select a value. Show the effect on geometry, layout,
identity and transfer before launch. This concerns compilation. It gives
no new authority to edit a definition during a run. Existing field
restrictions still apply. In particular, q29 keeps [exposure](VFS.md#44-experiment-wide-exposure-and-per-observer-masks)
at experiment scope even when a level specialises a related capacity.

See [constant resolution](COMPILER.md#constants-and-level-overrides)
and the [design examples](../design/compiler.md#level-overrides).
The [compiler quality pass](COMPILER.md#compiler-quality) describes how
to support this design. Declaration syntax and the choice of optimisation
algorithms remain engineering work.

<a id="choices-for-the-owner"></a>

## Decisions from the three audits

**John approved all eight recommendations on 21 December 2026.**
The first is built with [practice](../config-schemas/practice.md). Approval
settles intent for the rest. Each chapter records its implementation status,
and the [roadmap](../roadmap.md) covers later work.

**Authors must ultimately be able to define experiment behaviour in VFS.**
That includes the rules that decide who acts, which examples teach a
learner, what passes to a replacement and how evidence is selected.
Provide typed inputs and operations at the relevant boundary. An author
can change a policy without adding Python or choosing from a fixed list
of scenarios. The engine enforces permissions, compatible state, reliable
evidence and reproducible execution. The [design](../design/authoring-from-primitives.md#authoring-the-eight-decisions)
shows how to distinguish a rule the author controls from a guarantee
the engine must enforce.

### Changing lessons

**1. Replay after a lesson change.** Require an explicit
VFS eligibility rule over permitted evidence. Keep the collection
task, original payment and realised draws with each retained example.
Define in VFS what happens to applicable priorities and scaling history.
Permission to retain an example and permission to sample it are distinct. Recheck
rights, lifetime and compatibility when using it.

In the [fixed-reward example](CAC.md#two-tasks-in-one-run), keep
compatible, permitted examples from both tasks with their priorities
and scale. An author can instead select only examples from the active
task. Neither policy is automatic. [Practice progression](../../openspec/specs/practice-progression/spec.md)
requires an exact continuation under the declared rule. Resolve conflicting
controls explicitly under [the curriculum rules](CAC.md#5-the-compiler-checks-every-stage).

### Evaluation and participant decisions

**2. Last participant leaves · Step B.** A world may advance with no
actors when the author defines in VFS how unattended work advances and
how the world ends or receives a new participant. Honour an existing
world stop. Diagnose missing policy if the world can remain empty
without one. A departed worker makes no more decisions. See [the
Schoolyard example](../design/schoolyard.md#after-the-last-worker-leaves).

**3. Donor exposure · evaluation.** Preserve an otherwise admissible
descriptive comparison when exposure is unknown or overlaps evaluation.
Withhold an unseen-case claim unless relevant history is demonstrably
disjoint, including inherited training, teaching and selection evidence.
VFS can select eligible cases and apply stricter criteria. It cannot
certify missing history. [Comparison rules](EXPERIMENTS.md#4-comparing-experiments)
still apply independently.

**4. Hard vetoes · learning.** A constrained objective values only
world-legal successors permitted by the relevant brain. Apply that set
to [successor selection and valuation](../design/brains.md#which-choices-can-teach-a-value).
Require a separate explicit objective for an unrestricted estimate over
world-legal actions. VFS defines vetoes and their exceptions. An extra
estimate cannot override the acting veto, including during exploration.

### Later learning choices

**5. Shared live parameters.** Start with one accountable updater per
live parameter set. Several participants may share a model and several
permitted objectives may contribute to its update. VFS defines their
eligibility, timing, weights and freezes. [Update ownership](BAC.md#43-binding-and-scoping)
must remain unambiguous. Independent writers to the same live weights
are outside this first design.

**6. Direct Q projection · next head schema revision.** Reject
`activation`, `layer_norm` and `dropout` on a `q` head with `hidden: []`.
Require them independently of the encoder when the head has hidden
layers (q57). [Today](BAC.md#22-brain-slots) the direct variant requires
and hashes all three. [Version the change](COMPILER.md#122-refusing-what-parses-but-cannot-run-target-partly-built)
and reject obsolete declarations. VFS inputs remain subject to the
same applicability rules as literals.

### Later product scope

**7. Evolution.** Require explicit inheritance choices for parameters,
target state, optimiser, replay, memory and progress. Authors define
selection, replacement and inheritance in VFS. Check each choice for
compatibility, ownership and continuing access. Preserve lineage and
the effective decision for each component. See [evolution](EXPERIMENTS.md#6-evolution-in-the-box-target-not-built).

**8. External training.** Start with a stateless token-set encoder, a
Q head and one-step DQN. Demonstrate an update to inherited parameters
from new play through the developer's plugin. Preserve the experiment's
VFS-defined behaviour and its input, action, reward and training contracts.
The [first profile](EXPORT.md#which-combinations-can-travel) sets the
initial handoff scope. Flat models and recurrent memory remain separate
extensions.
