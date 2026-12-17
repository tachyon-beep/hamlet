# Review of the 54 open issues for 0.2.1

At the 16 December handoff, 43 of the original 54 issues had closed on
`release-0.2.1` through [#212](https://github.com/tachyon-beep/hamlet/pull/212).
[#214](https://github.com/tachyon-beep/hamlet/pull/214) closed three more, so 46 are closed.
Three remain **fix now** and five **fix later**. The new [teaching-level
investigation](https://github.com/tachyon-beep/hamlet/issues/213) is tracked separately.

## Fix now

### Finished

[#101](https://github.com/tachyon-beep/hamlet/issues/101), [#160](https://github.com/tachyon-beep/hamlet/issues/160) and [#162](https://github.com/tachyon-beep/hamlet/issues/162) landed
through [#214](https://github.com/tachyon-beep/hamlet/pull/214). The changes cover obsolete
compiler paths, type names and typed family lookups. The one remaining check is a full
CUDA run; see the [handoff](WORKPLAN.md#handoff).

### Next priorities

Review item identity now. The other two tasks can proceed without a new agent
model. [Step B can start](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026)
independently of the teaching investigation.

| Issue | Plan | Remaining work |
| --- | --- | --- |
| [#135](https://github.com/tachyon-beep/hamlet/issues/135) | Q3, A44 | The [design review](../../docs/design/item-identity-review.md) is done and its recommendation accepted on 16 December: an author declares per item type whether its identity is observed. The [selector design](../../docs/design/item-identity-selector.md) is drafted with open owner questions. The build goes with A44. For 0.2.1, `check` reports item types that differ in behaviour and look the same to the agent, and the items reference explains it. No contract has changed. |
| [#89](https://github.com/tachyon-beep/hamlet/issues/89) | A47 | `run_demo.py --seed` runs a level on another seed without a pack copy, bit-identical to a pack that declares it. Each launch records the declared, overridden and effective seed and episode bound. Resume refuses another seed and still extends the run with a larger `--episodes`. See [launch overrides](../../docs/config-schemas/run.md#launch-overrides). The owner accepted on 17 December that no horizon override changing run identity is added: `--episodes` stays a stop bound. On 17 December the owner allowed a run-file format change so evaluation and transfer tools can read such runs without a pack copy, provided it has no other second-order effect. That analysis is in progress. |
| [#159](https://github.com/tachyon-beep/hamlet/issues/159) | A48 | A [prototype report](../../docs/experiments/required-field-consumers-159.md) traces required fields to their consumers and has run on the `rules` family. It classes `telemetry_label` on rule writes and `version` as read only by messages or identity, and both were confirmed by hand. The tracer is static and fragile, so it points a reviewer at a field and is not a gate. Both fields stay for 0.2.1 because the declaration schema is frozen. The compiler check and the fate of the two fields go to A48. |

## Fix later

Inventory and self references depend on [the next agent model](ACTIVITIES.md#phase-11-step-b-several-agents-per-world-3-tracks-after-the-gate).
The other issues need a template design or a decision about error handling.

| Issue | Plan | Remaining work |
| --- | --- | --- |
| [#108](https://github.com/tachyon-beep/hamlet/issues/108) | A44 | The lunchbox spends a serving. General held-item queries, iteration, decay, removal and freeing an occupied slot still need a shared inventory model. |
| [#115](https://github.com/tachyon-beep/hamlet/issues/115) | A44 | Define collections and their capacity, observation, isolation and identity before exposing inventory as a collection. |
| [#145](https://github.com/tachyon-beep/hamlet/issues/145) | A46 | Transition writes already know the actor. A comparable self reference in an agent expression needs the world-local instance key. |
| [#153](https://github.com/tachyon-beep/hamlet/issues/153) | A48 | A compiler query is available, but the meter and timer recipe expansion still needs the template design. |
| [#110](https://github.com/tachyon-beep/hamlet/issues/110) | Design | A declared exception policy needs a contract for each failure site, recovery and world isolation. Internal contract violations must still stop execution. |

## Closed on the release branch

| Issues | Implementation | Evidence |
| --- | --- | --- |
| [#150](https://github.com/tachyon-beep/hamlet/issues/150) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | One spelling for the empty action set. Migration preserves IDs and movement and item masks. |
| [#117](https://github.com/tachyon-beep/hamlet/issues/117), [#139](https://github.com/tachyon-beep/hamlet/issues/139) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | Filtered reductions use a typed empty value and respect finished worlds. Only `perlin_noise` remains for the gradient kernel. |
| [#88](https://github.com/tachyon-beep/hamlet/issues/88) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | Uniform legal actions and a constant action run on the same held-out roster as the checkpoint. |
| [#128](https://github.com/tachyon-beep/hamlet/issues/128), [#134](https://github.com/tachyon-beep/hamlet/issues/134), [#175](https://github.com/tachyon-beep/hamlet/issues/175), [#177](https://github.com/tachyon-beep/hamlet/issues/177) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | The learner declares transforms and curiosity settings. Tests cover novelty scale, outcome-dependent annealing, external cuts and resume. |
| [#164](https://github.com/tachyon-beep/hamlet/issues/164) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | Provider failures after a commit preserve the selectable checkpoint and publish no failed episode. |
| [#126](https://github.com/tachyon-beep/hamlet/issues/126), [#131](https://github.com/tachyon-beep/hamlet/issues/131), [#132](https://github.com/tachyon-beep/hamlet/issues/132), [#133](https://github.com/tachyon-beep/hamlet/issues/133) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | Item behavior is explicit. The defaults check covers the affected files with specific exemptions. |
| [#152](https://github.com/tachyon-beep/hamlet/issues/152) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | Writes use `telemetry_label` or the derived label. Cosmetic labels leave behavior and resume unchanged. |
| [#151](https://github.com/tachyon-beep/hamlet/issues/151), [#147](https://github.com/tachyon-beep/hamlet/issues/147) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | Matching profile references and located errors. Validation and identity tests distinguish hidden state, clock bindings and observations. |
| [#113](https://github.com/tachyon-beep/hamlet/issues/113), [#87](https://github.com/tachyon-beep/hamlet/issues/87) | [#207](https://github.com/tachyon-beep/hamlet/pull/207) | Use an explicit null to switch recording off. Checkpoint names identify save sequence and next episode. |
| [#109](https://github.com/tachyon-beep/hamlet/issues/109) | [#208](https://github.com/tachyon-beep/hamlet/pull/208) | Six runnable packs include eight mechanics with behavioral tests. The later expression work covers integer indices and a state-dependent buff. |
| [#168](https://github.com/tachyon-beep/hamlet/issues/168), [#143](https://github.com/tachyon-beep/hamlet/issues/143), [#154](https://github.com/tachyon-beep/hamlet/issues/154) | [#209](https://github.com/tachyon-beep/hamlet/pull/209) | The compiler fingerprints the captured source, tracks format dependencies and verifies cached declarations before reuse. |
| [#169](https://github.com/tachyon-beep/hamlet/issues/169), [#172](https://github.com/tachyon-beep/hamlet/issues/172), [#173](https://github.com/tachyon-beep/hamlet/issues/173) | [#209](https://github.com/tachyon-beep/hamlet/pull/209) | Frame capture checks coordinates, empty random and grid placements do not drive reachability, and replay hides live checkpoint progress. |
| [#137](https://github.com/tachyon-beep/hamlet/issues/137) | [#209](https://github.com/tachyon-beep/hamlet/pull/209) | The placement guide specifies sampling with replacement. The 1×1 test puts two items from a batch on an occupied cell. |
| [#102](https://github.com/tachyon-beep/hamlet/issues/102), [#155](https://github.com/tachyon-beep/hamlet/issues/155) | [#209](https://github.com/tachyon-beep/hamlet/pull/209) | Diagnostics name the stage and field. Tests cover duplicate keys, union variants, suppressed cascades, help and reliable edits. |
| [#156](https://github.com/tachyon-beep/hamlet/issues/156), [#157](https://github.com/tachyon-beep/hamlet/issues/157), [#158](https://github.com/tachyon-beep/hamlet/issues/158) | [#209](https://github.com/tachyon-beep/hamlet/pull/209) | Programmatic compilation with explicit cache policy, family schemas and the legal symbols for a chosen context. |
| [#144](https://github.com/tachyon-beep/hamlet/issues/144), [#142](https://github.com/tachyon-beep/hamlet/issues/142), [#163](https://github.com/tachyon-beep/hamlet/issues/163) | [#210](https://github.com/tachyon-beep/hamlet/pull/210) | Test nullity, infer vector widths and index `gather` and `scatter` with signed 64-bit variables. |
| [#129](https://github.com/tachyon-beep/hamlet/issues/129), [#136](https://github.com/tachyon-beep/hamlet/issues/136) | [#210](https://github.com/tachyon-beep/hamlet/pull/210) | Position fallbacks work with missing deployments. An agent can observe unfinished multi-tick interactions. |
| [#90](https://github.com/tachyon-beep/hamlet/issues/90), [#130](https://github.com/tachyon-beep/hamlet/issues/130) | [#210](https://github.com/tachyon-beep/hamlet/pull/210) | Durations can read state and intensity at spawn and renewal. The guide explains all four capacity scopes. |
| [#103](https://github.com/tachyon-beep/hamlet/issues/103), [#148](https://github.com/tachyon-beep/hamlet/issues/148) | [#212](https://github.com/tachyon-beep/hamlet/pull/212) | The checker branches from a snapshot. Token publishers share masks within one observation. Both changes preserve the measured outputs. |
| [#165](https://github.com/tachyon-beep/hamlet/issues/165) | [#212](https://github.com/tachyon-beep/hamlet/pull/212) | The training command checks the donor and receiving policies before launch. It preserves the transfer report beside the receiver's database. |
| [#138](https://github.com/tachyon-beep/hamlet/issues/138), [#161](https://github.com/tachyon-beep/hamlet/issues/161) | [#212](https://github.com/tachyon-beep/hamlet/pull/212) | Active label generation replaces unused helpers. Durable lane checks reject the obsolete checkpoint reason. |

### Scope of the findings

- [#137](https://github.com/tachyon-beep/hamlet/issues/137) asked about overlap in random placement. The existing rule and
  crowded-grid regression answer it. Designing group spawn rules, contention and
  cell capacity remains part of A46.
- [#109](https://github.com/tachyon-beep/hamlet/issues/109) tested whether mechanics could be built from a fixed number of generic
  operations. A single serving can be spent. Removing the item and enumerating
  everything held are separate requirements in [#108](https://github.com/tachyon-beep/hamlet/issues/108).
- [#90](https://github.com/tachyon-beep/hamlet/issues/90) covers expression-valued durations. The discussion also specifies writes
  to a live instance’s remaining duration, a readable total and a common end hook
  with an ending cause. Those changes to [effect lifecycles](../../docs/config-schemas/effects.md)
  remain separate follow-up work. A35 covers the initial and renewed duration.

See the [integration record](WORKPLAN.md) for the migration evidence and the
[learning study](../../docs/experiments/learning-0.2.1.md) for the evidence behind Q1.
