# VFS gap analysis

**[Hamlet gap analysis](GAP_ANALYSIS.md) · [Design walkthrough](vfs-review.md) · [Audience matrix](vfs-audience-matrix.md)**

**0.2.1 on main · `9febd1e72c8` · 20 December 2026.** These are targeted
CPU checks against the merge, including an isolated copy and temporary
packs in the main checkout. The numbers refer to
the walkthrough. [Design status and delivery](openspec-guide.md#how-to-record-gaps)
are independent. Historical results below identify the revision tested.

| Finding | What it changes about recovery |
| --- | --- |
| [Naming a fraction changes a decision](#which-stock-did-the-rule-read) | Investigate before exit. One worker can take the wrong branch today. |
| [Reusing eight calculations costs 255 additions](#what-one-rule-costs) and [one container reserves room for 512](#how-much-space-does-one-bag-need) | Examine the compiler plan and data layout while they can still change. The examples establish avoidable work, without setting a performance budget. |
| [Two ways to express fog work](#can-the-worker-see-a-coarser-report) | Preserve them. Check large editable lists and recipient validation separately. |
| [Compare two ways to report a transaction](#same-transactions-two-different-reports) | Even with matching amounts in both evaluation worlds and equal observation widths, the comparator refused the publication change. |
| [A deleted mechanism once ran](#what-survived-only-in-older-code) | The old tests establish specific library behaviour. Check author access and intent before calling a removal a regression. |
| [A second worker](GAP_ANALYSIS.md#the-second-worker) | Already placed first after recovery. Single-worker defects remain in view. |

## Which stock did the rule read?

**2–3 · WO2–3 · Approved semantics for pure reads · Divergent for a named fraction.**
The [schema reference](../../docs/config-schemas/variables.md#transition-phases-and-evaluation-order)
says pure calculations read the state visible to the consumer. The
[ordinary phase test](GAP_ANALYSIS.md#who-gets-the-last-unit) supports this.
The calculation below uses a bounded scalar, with no history or randomness.

The fixture uses **agent-scoped** episode variables to isolate timing.
The [schema](../../src/townlet/config/variables_config.py#L140-L157) permits
derived variables on agents and globals. A job can own stored stock.
A formula declared directly on an affordance falls outside this test.
Item variables also have an episode lifetime.

Start `stock` at 2 with bounds 0–10. Declare `raw = stock / 10.0` and
`portion = fraction(stock)`. Use [this pack builder](../../tests/test_townlet/unit/vfs/test_spatial_expression_variables.py#L35-L95).
Write 8, then record three results in separate `after_effects` rules on WAIT.

| When the write runs | Named `raw` | Named `portion` | Direct `fraction(stock)` |
| --- | ---: | ---: | ---: |
| Earlier, in `after_interactions` | 0.8 | **0.2** | 0.8 |
| Same phase as the readers | 0.2 | 0.2 | 0.2 |
| Following turn, stock already 8 | 0.8 | 0.8 | 0.8 |

Fresh compilation and a `CompiledUniverse` dictionary round trip agreed.
Both named variables read 0.8 at the end of the first turn. Looking only at
the final observation hides the error.

**Did the branch change?** I repeated both phase cases on the merge with
a Boolean `enough = fraction(stock) >= 0.5`. A rule wrote 1 or 0 from
`enough`. Another used the same comparison directly. After the earlier
restock the named version wrote **0** and the direct version wrote
**1**. Both wrote 0 in the same-phase control, then 1 on the next turn.
The results survived serialisation and reload. Unlike [sampling a Boolean
before incrementing a counter](uac-gap-analysis.md#the-rule-and-its-saved-answer),
no difference in read time was requested. This affects a single agent
and warrants correction independently of the two-worker milestone.

The [compiler](../../src/townlet/vfs/namespace.py#L761-L874) expanded `raw`
and marked `portion` as stored because `fraction` needs declared bounds.
The direct expression already has those bounds. The historical
[spatial expression test](../../tests/test_townlet/unit/vfs/test_spatial_expression_variables.py#L280-L295)
reflects an earlier restriction at `99a1b70b1ec`. Writers later gained
bounds in `bf3747d0c2b`. [Meter tests](../../tests/test_townlet/unit/universe/test_meters_as_variables.py#L644-L664)
exercise that capability.

**Correction to verify.** Preserve equivalent reads when a helper needs
static metadata. Keep the same-phase control and the bank example's
deliberately stored sample. Re-evaluating every derived value would change the meaning
of history, interaction state and random draws.

## What one rule costs

**15 · WO3, AU2, AU7 · Approved efficiency principle · Partial.** In the
same fixture set `x0 = 1`. Each named formula doubles the last by adding it
to itself. One rule writes the last result to `seen`. Count visitors inside
that rule’s evaluation only, after compilation, for one live world.

| Named formulas | Result | Reads of `x0` | Binary additions | Additions if each intermediate is evaluated once |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 16 | 16 | 15 | 4 |
| 8 | 256 | 256 | 255 | 8 |

[Substitution](../../src/townlet/vfs/vtc.py#L460-L482) can share expression
nodes. The [evaluator](../../src/townlet/world/expression/evaluator.py#L133-L194)
visits both operands on every use. For this chain, depth `d` gives
`2^d − 1` additions. These counts measure evaluator work. They give no
elapsed time, GPU throughput or memory estimate.

Compile an evaluation order that reuses pure results for equivalent
readers on a single snapshot. Vary the phase, active rows and draw site
before permitting reuse. A different arithmetic primitive would leave
the repeated evaluation problem intact.

## Can the worker see a coarser report?

**1, 4 · WO2, AG3 · Approved · Verified for static access.**
[Two worlds over two episodes](../../tests/test_townlet/integration/test_static_epistemic_access.py#L43-L74)
distinguished three cases. A registry read with the agent role returned 7
for an unpublished variable and refused the hidden score. Neither appeared
in the worker’s observation. An immutable value rejected an engine write. After ADVANCE and WAIT, hidden scores of 3 and 2 produced
rewards of 1.5 and 1.0. Only the published variables appeared in the
observation. A hidden input can still affect an observable outcome.

[Persistent state](../../tests/test_townlet/unit/demo/test_wp16_persistent_resume.py)
has a separate resume check. [Item visibility](../../tests/test_townlet/unit/environment/test_wp11_item_visibility.py)
also matters. The richer observers under q66 depend on several agents in
a world. Training privileges have their own [BAC boundary](bac-review.md#which-evidence-reaches-each-part-of-the-brain).

**5 · AU6, AG3 · Approved · Verified for ten fixed cases, Partial for reusable lists.**
In [the static access fixture](../../tests/test_townlet/unit/vfs/test_wp12_write_shapes.py#L29-L83)
use private integer `code`, Boolean `obscured` and public scalar `shown`.
Try each expression separately. In the second, `code_map` is a read-only
ten-element integer vector `[0,1,9,3,4,9,6,7,9,9]`.

```text
if obscured and any(code == 2, code == 5, code == 8) then 9 else code
if obscured then gather(code_map, code) else code
```

After serialisation and reload, one WAIT produced the following results
for **both** versions. The engine retained the original input and the
worker’s observation contained `shown / 9`.

| Input | 0 | 2 | 5 | 8 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Clear | 0 | 2 | 5 | 8 | 9 |
| Fog | 0 | 9 | 9 | 9 | 9 |

[Direct membership](design-review.md#masking-values-with-ordinary-vfs-expressions)
needs a separate check. `code in [2,5,8]` failed parsing, vector equality
inside `any` failed type checking and `contains(code_map, code)` expected
an item. Explicit comparisons grow with the list. A dense map grows with
the code range. For three codes far apart, can the author edit one list
and let the compiler prepare membership once? Check that before adding a
general operation. The test supplied local values. It exercised neither
message transport nor different views for two components.

**6 · AU4 · Approved · Partial.** With `minmax` clipping and a maximum of
8, a derived 9 remained 9 and published as 1.0. That is a valid scaling
choice. It establishes nothing about whether a downstream component
accepts 9. [Live domain errors](../../tests/test_townlet/unit/environment/test_expression_domain_at_runtime.py#L122-L232)
and [out-of-range indices](../../tests/test_townlet/unit/world/expression/test_gather_scatter_world_local.py#L80-L114)
are checked. Admission of the whole [recipient vocabulary](schoolyard.md#one-signal-in-place-of-three)
remains unverified. Try dropping 9 from that vocabulary while retaining
the fog branch.

**4–6 · AG3, AG5 · Approved isolation · Verified for the exposure checks.**
Changing the scalar’s normalisation to `rank_scaled`, `masked_value` or
`none` reached level compilation and failed with `TOKEN-EXPOSURE`. Clipped
`minmax` compiled. Ranking across the batch would leak information between
worlds. [Ranking agents in one world](../../docs/architecture/VFS.md#52-normalisation)
through `rank_scaled` is [approved after step B](../../docs/architecture/OPEN_QUESTIONS.md#b-the-obvious-batch-all-23-accepted-by-john-12-dec-2026)
under q25. That is an input to an agent. A [spectator leaderboard](uac-examples.md#schoolyard-with-two-workers)
can use operator-defined VFS criteria and disclose nothing to the agents.
Refusing the old `masked_value` spelling leaves both tested conditional
transformations available.

## Which object does the reading describe?

**8 · AG4 · Approved · Verified for the tested joins.**
[State rows](../../docs/architecture/VFS.md#92-identity-and-state) match
a visible item in the same world by the member’s `owner_slot` and the
item’s `item_slot`. The item’s own `owner_slot` describes the chosen
collection projection. Type visibility and attachment are separate again.
[Selectors](../../tests/test_townlet/unit/environment/test_group_selectors.py#L77-L202),
[member joins](../../tests/test_townlet/unit/agent/test_item_member_join.py)
and [identity checks](../../tests/test_townlet/unit/universe/test_item_join_identity.py)
cover distinct parts. Both join choices retain the coordinates under the
[19 December decision](../../docs/architecture/OPEN_QUESTIONS.md#a44-measurement-outcome).

**AU7 · Approved · Partial.** In `items_smoke`, apple and coin look alike
despite different programs. [The advisory test](../../tests/test_townlet/unit/universe/test_aliased_item_types.py#L341-L372)
found the warning in `check` alone. Neither `compile` nor `validate` printed
it. The compiled level carried no advisory. Surface it where the facts
become known and before the run. Preserve deliberately ambiguous designs.

## How much space does one bag need?

**9 · WO6 · Approved · Verified for tested lifetimes, Partial for efficient composition.**
[Authored collections](../../tests/test_townlet/integration/test_collection_authorship.py),
[editable library rules](../../tests/test_townlet/integration/test_collection_library.py),
[object lifetime](../../tests/test_townlet/integration/test_object_action_lifetime.py)
and [live references](../../tests/test_townlet/unit/vfs/test_object_collections.py)
have working paths. A bare [item row reference](../../docs/config-schemas/items.md#vfs-state)
can later refer to a new occupant. Keep that distinct from live membership.

In [items_smoke](../../configs/test/items_smoke/groups.yaml), set the item
pool and coin capacity to 512, medkit capacity to one. Add a collection
`contents` holding up to 256 coins to the medkit. Keep the existing three
static slots. Only one medkit can be live.

| Owner | Worlds | Collection storage in 64-bit integers |
| --- | ---: | --- |
| Medkit | 3 | Allocated `3 × (3 + 512 × 257) × 2 = 789,522` |
| Medkit | 4 | Refused at compile time. 1,052,696 exceeds 1,000,000. |
| Worker | 4 | Allocated `4 × (3 + 256) × 2 = 2,072` |

Moving the collection changes the experiment. It isolates how the
[layout](../../src/townlet/vfs/collections.py#L54-L87) charges every arena
row for the widest item owner and its identity. [Expiry](../../src/townlet/vfs/collections.py#L274-L282)
also scans that world’s references. The [compiler](https://github.com/tachyon-beep/hamlet/blob/9febd1e72c823f3d0002718a100244326e6b8ccb/src/townlet/universe/validation/limits.py#L101-L113)
uses the same shape. The million-element limit has since been removed.

**Recommendation.** Retain the pooled item arena. Try reserving collection
storage by the live capacity of eligible owners. In this example the payload
would need `4 × (3 + 257) × 2 = 2,080` integers before indexing overhead.
That is an estimate. Measure lookup, transfer, expiry, reuse and publication
costs before choosing the layout. Reducing the group cap alone cannot shrink
[every observation row](../../src/townlet/universe/dto/token_spec.py#L1682-L1740).

**10 · AG5, WO6 · Approved filtered reductions · Partial.**
[Agent reductions](../../tests/test_townlet/integration/test_agent_reductions.py)
work within a world under the one-agent baseline. [Counting apples](../../tests/test_townlet/integration/test_bag_counts.py#L104-L107)
can gate a loop that still visits every member. A [sequential loop](../../docs/config-schemas/effects.md#for_each-command)
can write a running total. Neither demonstrates a filtered sum of item mass
on the snapshot used for action eligibility. Try that and a filtered
route cost before choosing a [group extension](../../docs/architecture/VFS.md#102-primitive-and-proposed-group-extension).
The syntax and efficient implementation remain open.

## What survived only in older code?

**7, 11–12, 16 · AG1–3, AG5, OB4–5.** Seventeen selected historical tests
passed at `5290a0fb5e0`. They called Python directly. At `995a1e2137d`
several unconnected helpers disappeared. Keep the distinctions below
when assessing loss.

| Capability | Historical evidence | Assessment and next check |
| --- | --- | --- |
| Add and remove variable declarations during play | `src/townlet/vfs/registry.py:260–445` and `tests/test_townlet/unit/vfs/test_dynamic_variable_mode.py` exercised an opt-in mutation path. | **Retired** under q6 for arbitrary growth. Do not restore live schema edits to recover changing needs. |
| Change active needs within a fixed shape | `test_dynamic_needs.py:9–60` in the same test directory created ten vectors and checked the allocated slots. | **Proposed · Partial.** Test activation, publication, clearing and reuse of an ordinary bounded record. The old factory only supplied declarations. |
| Store directed relationships sparsely | `test_registry.py:986–1004,1058–1082` stored two directed edges for 1,000 agents. Asking for a mask allocated a 1,000 × 1,000 view. A separate three-agent test preserved values 0.25 and 0.75 in a dense diagnostic. | **Proposed · Unknown** for a complete author workflow. Try two live links, an absent link and a stored zero. Check storage, lookup, expiry and visibility independently. |
| Separate unseen labels from unseen causal combinations | `test_generalisation_harness.py:39–149` accepted renamed equivalents and rejected reused names or a rate change from 0.4 to 0.7. | **Proposed · Unknown** end to end. That checker deliberately rejected causal change. It could not establish the second experiment. |

The broader experiment appears at `00f971ec92f:docs/architecture/VFS.md:1870–1939`.
[Today’s summary](../../docs/architecture/VFS.md#36-abstract-variables-and-generalisation)
retains unseen names. Disjoint world IDs alone establish neither split.
Record which names, relationships and observable clues were withheld.

**Visible cues · Proposed · Unknown.** The example at
`a800da6a:internal/docs/architecture-archive/hld/review/review-06-cues-system.md:44–52`
asks how exhaustion becomes visible. At `3d5ae5dae03`, `config/hamlet.py:187`
and `universe/compiler.py:193–194,437` under `src/townlet/` loaded and
validated cues. A remaining validator disappeared in `bb43e024375`.
This evidence stops before delivery. A [viewer warning](../../src/townlet/config/presentation_config.py#L91-L105)
says nothing about what a second worker received.

**Addressed signals and contention · Approved.** See
[the old message tests](GAP_ANALYSIS.md#what-the-old-message-tests-covered)
and [the old claim tests](GAP_ANALYSIS.md#who-gets-the-last-unit).
Storing a send, finding a free slot and selecting a successful claimant
answer different questions. The [two-worker milestone](README.md#first-milestone-after-recovery)
covers the shared world and authored competition. It confers no deadline
on the complete signal design.

## Yesterday and the next draw

**13 · WO3, AU7 · Approved cost guidance · Partial.**
The [history tests](../../tests/test_townlet/unit/vfs/test_wp14_history.py#L262-L309)
show why a stored lag is intentional. Suppose stock at instant 4 is 2 and
stock at instant 5 is 6. At instant 5, `previous = lag(stock, 1)` holds 2.
During the transition to instant 6 a rule sees that stored 2, even if an
earlier phase has just raised stock to 8. The last observed stock was 6.
At instant 6 the lag updates to 6. Before history exists it uses the
source’s declared starting value. [Direct lag in a rule](../../docs/config-schemas/variables.md#history-operators)
is refused. This differs from a fraction needing only static bounds.

In that fixture `lag(public_state, 256)`
compiled with 100 declared worlds. Depth 257 failed resolution with one.
The [history store](../../src/townlet/world/expression/history.py#L38-L102)
and [expression checks](../../src/townlet/world/expression/functions.py#L418-L426)
enforce a fixed limit. Collections also have a separate
[256-member limit](../../src/townlet/vfs/collections.py#L10-L13).

Q6 requires the author to specify capacity. It supplies no universal
maximum. Distinguish technical constraints and operator budgets from
cost warnings. Keep the valid positive depth requirement. Show the
storage for each retained row and the work per read. A lag can select a
single entry while an average may scan a window.

**14 · EX3, TR1 · Approved · Verified for tested repeatability and isolation.**
[Expression draws](../../tests/test_townlet/unit/vfs/test_random_expressions.py#L259-L398)
repeated under a seed and survived changes to batch size and actions in
another world. Rules read the stored random expression. The
[draw context](../../src/townlet/vfs/random_draws.py#L80-L185)
and [checkpoint validation](../../src/townlet/training/checkpoint_utils.py#L345-L365)
carry the training seed, world IDs and episode sequences. The
[older explanation](../../docs/config-schemas/variables.md#random-draws)
mentions a process seed and episode counter alone.

**A shared draw has a scope.** A transition rule that reads a named
`whole = stock * uniform(0.0, 1.0)` reads the stored product. Name only
the draw `rate` and define `split = stock * rate` instead. The compiler
can expand `split` against current stock and reuse the stored rate.
[Expression binding](../../src/townlet/vfs/namespace.py#L811-L874)
determines which reading a rule sees. This check established binding,
not equality of draws from different declaration sites.

**Partial across consumers.** Commands use a [sequential stream](../../src/townlet/effects/streams.py#L1-L56)
per world and episode. In the [command fixture](../../tests/test_townlet/unit/environment/test_command_streams_without_effects.py#L53-L114)
run ROLL then INTERACT in world 0 and INTERACT twice in world 1. Append
an unused uniform sample to the end of ROLL. Recompile with the same seed.

| Reading | Original | With one extra sample |
| --- | ---: | ---: |
| World 0, first ROLL sample | 0.556038 | 0.556038 |
| World 0, next BED sample | 0.192377 | 0.992346 |
| World 1, accumulated BED samples | 1.839790 | 1.839790 |

Each version repeated exactly. A later command in the same world still
moved. Keep [independent VFS draws](design-review.md#determinism-within-a-seed)
stable by site. Identify deliberately shared sequences and restore their
live state under revised q34. The result limits claims about command draws.
It establishes no failure of cross-world isolation. In a separate
[evaluation with dropout](execution-gap-analysis.md#one-more-tick-in-another-world),
changing one world’s actions did move another world’s policy draws.

## One event with several readers

The [UAC handoff](uac-gap-analysis.md#what-to-carry-into-the-vfs-review)
identifies six questions for the [same operations](vfs-review.md#one-event-with-several-readers).

**2–3, 13 · EX1–2, WO2–3 · Approved · Verified for a single actor.**
A bank agent [trained without a world verdict](uac-gap-analysis.md#a-stream-with-no-verdict).
In separate variants the operator used VFS to [stop after 500 turns or
when fatigue cleared at 503](uac-gap-analysis.md#who-decides-when-to-stop).
The author could [pay on the same ending](uac-gap-analysis.md#one-condition-for-reward-and-stopping),
every eligible turn while ready, or only as readiness began. The
compiler rejected writes to the derived predicate. A separate Boolean
can [capture the answer in an earlier phase](uac-gap-analysis.md#the-rule-and-its-saved-answer).
This covers shared definitions. The release still couples declared
terminals to verdicts and terminal payments. One participant leaving
while others continue requires the shared world.

**1, 11–12 · EX1, AG1–2 · Approved optional participant results · Partial.**
The [current group check](../../src/townlet/config/groups_config.py#L131-L135)
limits the world to one agent. [Named endings](uac-gap-analysis.md#can-i-just-observe-the-world)
still attach a verdict. For Blue’s elimination on a continuing board, try
binding the result to the participant, opponent and turn, with the controller
at that turn recorded separately. Change controller and retire the participant.
Check that a new occupant of the slot never inherits the earlier result.

**4, 10 · AG5, OB3 · Approved neutral questions · Partial.** In the
static access pack add engine-only Booleans for the original roster,
survival and mobility. Use two hidden global expressions. These are
authored facts for this test, independent of movement geometry.

```text
all_over(survives and can_move, where: on_roster, empty: true)
all_over(can_move, where: on_roster and survives, empty: true)
```

| One starting worker after WAIT | Test the original roster | Filter to survivors first | Filter first, `empty: false` |
| --- | --- | --- | --- |
| Alive and mobile | true | true | true |
| Did not survive | **false** | **true** | false |
| Alive and immobile | false | false | false |

The engine returned these readings and the variable token roster stayed
unchanged. The worker remained physically present in the test. Retaining
a departed member, sampling a whole cohort and publishing a neutral
measure to a viewer are separate checks. Changing the empty result alone
cannot recover an excluded death when another mobile worker survives.

**3, 8 · WO3–5, AG4 · Approved progress · Partial.** The
[progress test](../../tests/test_townlet/unit/environment/test_interaction_expression_functions.py#L160-L249)
read ⅓, ⅔, 0 on completion and ⅓, 0 on interruption. The rule, observation,
viewer access and reward agreed. Pair progress with the successful tick
and completion facts. [One current target per actor](../../src/townlet/environment/vectorized_env.py#L635-L642)
is sufficient storage for this case. The [interrupted shift](uac-gap-analysis.md#an-interrupted-shift)
uses an extra scalar for one named job. Vary the target next. The generic
operation to test is following the chosen instance across phases, including
after a switch, without requiring a variable for every possible target.

**8–9 · WO6 · Proposed independent creation.** [UAC’s printer example](uac-gap-analysis.md#creating-and-carrying-objects)
requires creating an object when the floor is full but a collection has
space. The [container experiment](#how-much-space-does-one-bag-need)
isolates the storage issue even before creation. Neither case requires
built-in inventory behaviour.

**14–15 · EX2, BR2 · Approved final reward control · Missing for the
combined value.** The [environment](../../src/townlet/environment/reward_calculator.py#L81-L114)
passes realised novelty and its scale to the
[reward program](../../src/townlet/universe/compilers/rewards.py#L292-L346).
It records contributions and fixes delivery to `(extrinsic + intrinsic) + shaping`.
[Term expressions](../../tests/test_townlet/unit/universe/test_reward_program.py#L108-L209)
cannot supply the [missing final transformation](uac-gap-analysis.md#what-was-removed-from-reward).
Bind the actual paid components once for the BAC definition. Check a
stochastic term, replay and the learner target. The expression must never
resample the term or update curiosity a second time.

## Can these results be paired?

**17 · OB5 · [Approved on 20 December](vfs-review.md#what-did-the-worker-learn)
· Divergent for an otherwise eligible publication change.** In two copies
of the static fixture add the same agent-readable scalar. Publish it in
one with the required semantic type and scale. Omit those publication
fields in the other. Observation widths were 43 and 40. Among the
[level’s resume families](../../src/townlet/universe/compiled.py#L397-L405)
only `groups_hash` changed. The [earlier design](../../docs/architecture/VFS.md#44-experiment-wide-exposure-and-per-observer-masks)
anticipated a comparison across different publication declarations. Q29
settled where they live. The later ruling specifies what must match.

[Held-out evaluation](../../src/townlet/demo/live_inference.py#L526-L542)
includes that hash in world identity. [Comparison](../../scripts/compare_runs.py#L25-L85)
rejects differing world identities. The static fixture establishes the
identity change. I also tried a trained pair on the merged checkout.

### Same transactions, two different reports

In temporary copies of the [bank pack](../../examples/transaction-alerts/README.md),
I declared both the exact amount and a flag computed as
`where(amount >= 80.0, 1.0, 0.0)`. Both copies computed both values.
One published the amount, the other the flag. Each published fatigue.
Both observations had **seven values**. I added the same final fatigue
measure to both copies so the comparator had a score to pair.

Each run trained for 18 episodes and made 20 updates. Each checkpoint
evaluated against its own pack. An [evaluation observer](../../src/townlet/demo/policy_evaluation.py#L104-L131)
recorded the amount **before** each response. All 64 inputs matched by
world, episode and step across the two held-out worlds. With actions
fixed in a separate 32-step check, amounts, flags and fatigue matched.

| Pair | What varied | Actual comparison |
| --- | --- | --- |
| Exact amount and threshold flag | Publication and its required metadata only | Refused. Only `world_identity` differed in the evaluation protocol. The changed family was `groups_hash`. |
| Exact amount and a second exact-amount run | Reward penalty for fatigue changed from 1 to 0.25 | Accepted. This tests a reward comparison, a different question from the value of extra information. |

This establishes a comparison gap. It makes no claim about which policy
was better. No historical delivery of the newly approved option was
established.

**Keep the existing checkpoint boundary.**
[Rights-only edits](../../tests/test_townlet/integration/test_static_epistemic_checkpoint_identity.py#L82-L145)
already refused serving and resume even when dimensions matched. Keep q29
pack identities separate and q62 vision fixed. Excluding the entire groups
hash would also admit changes to physical state and write permissions.

**When checking a fix.** Hold the exact and coarsened calculations fixed. Vary
publication alone, verify both checkpoints independently and confirm
[the labelled comparison](vfs-review.md#what-did-the-worker-learn).
Then change one physical rule, one external draw or the evaluation cap.
Each change must prevent that paired claim. Distinct actions and outcomes
after observation remain valid.

## Scope of the checks

The selected tests at the merge covered access, expression evaluation, history,
draws, phase reads, domains, selectors, joins, collections, reductions,
interaction progress, reward terms and checkpoint identity.
The linked VFS review reported **623 passed and 19 skipped** on CPU
plus **17 historical passes**. The integration pass independently
reproduced the stock readings, checked the Boolean branch and counted
the additions. It also ran the bank comparison on 0.2.1. These targeted
checks leave the full suite, GPU performance, learning quality and
recovery exit open.
