# PW08a staged scoped checkpoint consumer

Candidate commit `dd6f0898457ee15370a6306fbe5c2cd9bb0537b3` is based on `8757f0b0c4c45996b26eff3d0d85059d6f5b7eb4`. The tested tree is `0614ff19f904dc94a4352c32b2e34469dbd9fe6e`. The producer changes are confined to the checkpoint utility and its focused test.

`townlet.training.checkpoint_utils.prepare_scoped_curiosity_payload(payload, *, target_descriptor, load_mode, conversion_policy) -> CuriosityRestoreCandidate` takes the complete current exploration runtime envelope. The frozen `ScopedCuriosityRestoreTarget` carries six required fields.

| Field | Required authority or data |
| --- | --- |
| `descriptor` | Exact receiving BANK descriptor, including receiving order, scope, seed and geometry |
| `runtime` | Actual receiving ExplorationRuntime |
| `curiosity_owner` | Actual BANK registered with that runtime and its existing issuer |
| `accepted` | Actual accepted episode for live restore, or explicit None |
| `parent_restore` | Actual retained ENV world preparation where required, or explicit None |
| `validate_parent_restore` | Genuine parent comparator where required, or explicit None |

The adapter authenticates the runtime’s BANK receiver association and checks the supplied descriptor against that owner before preparation. Ordinary `initial`, `live_episode`, `completed_boundary` and `private_initialized` require `conversion_policy=None`; the runtime and BANK enforce the existing accepted-token and parent-pair rules. `initialize_private` requires either `fresh_private` or `clone_learned_archive_pending` and `accepted=None`. The runtime validates the owned source and determines the initial or private-initialized boundary from its preserved source phase. Unrecognized modes and incompatible mode/policy selections refuse. Scope and provider mismatch pass through the authoritative current validator. The checkpoint utility does not duplicate the provider parser or mutate replay.

`CuriosityRestoreCandidate` is an alias of the existing `PreparedExplorationRestore` capability. The same runtime consumes it through `runtime.install_restore(prepared=candidate)` under the existing parent custody protocol. The runtime owns native data and revisions; wrong receivers, foreign/expired handles and retries after consumption use the existing refusal rules. World, learner and replay restoration remain parental responsibilities.

The eventual bound ordinary preparation call belongs inside genuine `WorldRestoreAttempt` retained prepare custody and ahead of the active runtime call. The root supplier proved that the adapter's receiver check can execute there on the actual ordinary native episode-2 checkpoint path and then allow real continuation with Q step 4 to 7. That separate supplier was executed on the upstream tree. This package stages the adapter and exercises it against actual runtime/BANK owners; the current ordinary shared runner smoke follows its unchanged production route. PW08 must demonstrate the staged adapter on the actual private native path. PW09 owns explicit user-facing scope conversion and its identity allowance.

The last-world malformed fixtures first earn live Adam state and a nonempty tail within real private population stepping. Corrupting either causes off-side refusal with unchanged exported runtime state, followed by healthy preparation, installation and another actual step. Both explicit initialization policies exercise the real runtime and retain the original shared BANK archive. The final authored tests were also executed against unchanged upstream checkpoint utility bytes as the causal red. The ordinary shared runner remained green in that run.
