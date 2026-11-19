# Capability changes that require approval

Authority: the user's latest rule permits extending the design and adding features, complexity or options. Removal, degradation, restriction or capability consolidation must be surfaced for approval. This overrides earlier blanket deletion recommendations.

No reductive option has been selected or implemented. These are concrete alternatives for later implementation planning, not permission requests needed to finish this review. Consolidation of the defect lists was already requested.

| Surface | Additive direction that preserves capability | Approval required before choosing this alternative |
|---|---|---|
| Inactive architecture/optimizer/schedule presets | Preserve preset content, expose which settings are active, and separate authored identity from effective runtime semantics. | Rejecting inactive blocks, removing fields, collapsing variants, or restricting accepted preset content. |
| Mean token representation | Extend descriptor/value binding expressivity while retaining the mean family and existing useful modes; qualify with the authored swap witness. | Removing/renaming away mean, limiting it to an ablation, or requiring every pack to use attention. |
| Zero-width constant policy | Preserve and explicitly describe the working constant-policy capability; additional explicit modes may clarify it. | Rejecting currently working zero-width declarations or removing that capability. Negative dimensions that already crash are a separate invalid-input defect. |
| Replay/sampling and recurrent support | Add matching sampler/estimator modes and recurrent PER support, with explicit capacity/readiness semantics. | Removing PER, forcing a single sampler by consolidating options, narrowing accepted combinations, or dropping supported storage/window behavior. An early refusal is not automatically selected as the remedy for D21. |
| Exploration pacing and state | Add bounded FIFO service/tail continuation, or an explicit additional update-budget/retention policy. | Deleting/consolidating pacing choices or silently dropping observations as a replacement for service/state support. |
| Curriculum stages and adaptation | Define and implement adaptation-rate units and corresponding per-world dynamics; add stage/meter/reward-mode capabilities as useful. | Deleting inert accepted fields, narrowing stage behavior, or consolidating existing authoring choices. |
| Recording selection and public loaders | Extend accepted criteria and canonical discovery support; preserve public loader/evaluator capabilities or label their current status accurately. | Deleting exported loaders, removing criteria, retiring the evaluator, or consolidating entry points in a way that removes a usable interface. |
| Serving stochasticity | Correct deterministic inference semantics and, if useful, add an explicit stochastic/MC-dropout mode alongside it. | Removing a useful existing mode or reducing supported family/serving choices instead of making them explicit. |

Adding cognition graphs, registries, algorithms or options is not prohibited by this review. Current unbuilt/unqualified status is not a permanent scope restriction. Additions should address a concrete contract or feature goal and carry their own acceptance evidence.

The current review changed no production behavior, APIs, configurations or options.

