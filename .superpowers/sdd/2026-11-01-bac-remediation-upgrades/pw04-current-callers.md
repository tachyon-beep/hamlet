# PW04 current production callers — bounded migration handoff

2026-11-14. Read-only inspection by `/root/pw04_current_callers`; this document is the only write. No production edits, imports, tests, formatters, Git operations, branches, worktrees, execution copies or deletions. Root approved roster transport conceptually and deferred implementation until the current runner lifecycle/native slice. This is a durable planning handoff, not package qualification or execution evidence.

## Exact inspected source

Five whole bodies, 3,010 lines. Hashes rechecked unchanged before writing this handoff:

| Source | Lines | SHA256 |
| --- | ---: | --- |
| `src/townlet/demo/unified_server.py` | 616 | `626634171c744ecac9ac825f5db5727e3407031efd6c8fe0dcac5a1058e2a02c` |
| `scripts/check_episode_lanes.py` | 1,036 | `19e0b83130f2467a2bfd890dc79e95de6d7694e79f7fa996fa16c66b43e62eb7` |
| `scripts/l2_baseline.py` | 279 | `d282c731005614fea047bfb265774cbbb640be9aa0a66f950df5c578065e4c76` |
| `scripts/l2_token_regression.py` | 767 | `3dcca153423a484e4934194ccfbf7ec29836b44241d49fbb3d18dadf0d1509cb` |
| `src/townlet/config/world_roster.py` | 312 | `1c3f4ad0f29e663a3f7976b10593e08223bba2b46420b2d4472451a78c667f33` |

Read repository AGENTS.md and the current world constructor/identity contract prose. No runner, ENV, POP, compiler, manual-session implementation or external CLI body was opened. Runner's new required declaration and immutable manifest behavior are integration-owner supplied facts, not an independent source audit here.

## Six actual DemoRunner call sites

None currently supplies an authored world roster, and none exposes a roster authoring input.

| Current call site | Finite transport proposal |
| --- | --- |
| `src/townlet/demo/unified_server.py:418`, `_run_training` | Add required keyword-only `world_roster: WorldRosterDeclaration` to UnifiedServer's constructor, validate/retain the supplied declaration and forward it unchanged. Do not infer IDs from population size or agent names. |
| `scripts/l2_baseline.py:133`, `cmd_train` | Add required `--world-roster` JSON input. Parse the exact declaration before creating run artifacts. Pass it to DemoRunner; record declaration and canonical manifest digest in run metadata. |
| `scripts/l2_baseline.py:158`, `cmd_eval` | Load the existing run's canonical `run-world-roster.json` and pass its exact declaration. Missing/invalid/noncanonical manifests refuse; evaluation must not allocate replacement identities. |
| `scripts/l2_token_regression.py:456`, `cmd_train` | Add required `--world-roster`. Bind declaration/digest into `prepare_run`, `validate_resume_run` and normalized command provenance, before recording a training attempt. Forward the validated declaration to DemoRunner. |
| `scripts/l2_token_regression.py:507`, `cmd_eval` | Validate the existing canonical run manifest and forward its exact declaration. No generated IDs or compatibility fallback. |
| `scripts/check_episode_lanes.py:814`, `run_producer` budget-six branch | Author a literal pair of stable world IDs for the already fixed two-lane recipe. Use the same declaration in its direct ENV and actual runner paths. Keep world identity distinct from lane index and display agent names. |

The source-verified declaration decoder is `WorldRosterDeclaration.from_dict`: exact fields `schema` and `world_ids`, current schema `world-roster-v1`, a serialized list of unique nonempty exact strings. The immutable declaration exposes `to_dict`, `semantic_identity` and `manifest_digest`; the latter hashes canonical bytes plus newline. A launcher may parse a user-authored JSON file and pass the declaration, while the persisted run manifest must satisfy runner's exact-byte contract. Reading an existing run's authored manifest is transport, not identity inference.

## Consumer work beyond roster transport

1. **External UnifiedServer CLI is owed.** Its constructor migration is incomplete until its real launch caller accepts and forwards explicit roster authoring. `scripts/run_demo.py` is a likely entry point from repository guidance, but was not opened or freshly confirmed as the caller. A separate bounded source inspection must identify and migrate the actual call chain and affected tests. This handoff does not claim all production entry points are covered.
2. **Both greedy evaluation loops use obsolete manual ENV APIs.** Baseline `cmd_eval` and token `cmd_eval` restore through a shutdown-marked runner, then call bare `env.reset()` and `env.step(actions)`. They require a genuine supported manual lifecycle/session owner, preserving greedy masked-action evaluation and recurrent hidden-state behavior. Actual current manual-session API availability, signatures, restore ownership and completion/retirement semantics are unknown in this inspected scope. Do not invent a session API, synthesize receipts, or remove evaluation to claim caller coherence.
3. **Episode-lane producer has multiple current interface mismatches.** Its direct ENV constructor omits required world declaration/seed/binding; its POP/exploration construction is old; its reset wrapper accepts no reservation/retired-world inputs and returns no authentic reset result; its budget-six branch patches the removed runner `AdaptiveIntrinsicExploration` seam. Current policy authoring and genuine lifecycle transport must replace these together while retaining all independent lane/budget assertions and recipe functionality. Roster-only edits cannot qualify the producer.
4. **Current test callers remain separate.** No test body was inspected. This is the four production caller files requested by root, not the broader reported 24-file caller migration.

## Finite implementation and verification order

After the current runner lifecycle/native slice stabilizes: identify the real public launch chain in a separate bounded assignment; establish the genuine manual evaluation/session API; implement explicit roster transport and resume identity checks across the relevant coherent consumers; migrate manual evaluation and lane-recipe choreography using actual current owners; then run focused caller/CLI/identity-refusal tests and the applicable owner gates against the exact integrated candidate. Root owns runtime, source freezes, Git and publication. Source budgets remain at most five whole bodies and 5,000 lines per assignment, including growth.

Required negative cases include missing/malformed/duplicate-ID declarations, cardinality disagreement, changed authored order or membership on resume, and missing/tampered persisted manifest. Required positive cases include unchanged explicit declaration transport, actual training/resume, and preserved greedy/manual and budget-six behavior. These are proposed checks, all unrun in this handoff.

No new owner decision is identified for additive explicit authoring under the existing no-backwards-compatibility instruction. Any proposed removal, degradation or consolidation of evaluation, recipe or launch capabilities must be surfaced rather than silently accepted. No such reduction is proposed here.

Status: **paused pending root scheduling; no production edits authorized by this handoff; no package closure claim.**

## Resumed roster-only implementation after WIP26

Root authorized the independent construction/transport portion after durable checkpoint `357cd0c0d`; dependent manual lifecycle work remains parked. The four owned caller bodies were changed, with no runner/POP/ENV edits. Current inventory is five whole bodies / 3,095 lines:

| Source | Lines | SHA256 before root formatting |
| --- | ---: | --- |
| `src/townlet/demo/unified_server.py` | 624 | `6e1efad0f6a8625a2fa240ab52be83a627a6510c0bcb2a8ce7eab6fd77aa31de` |
| `scripts/check_episode_lanes.py` | 1,047 | `f6ae4c7a0cb4a660787c5466015072a5d2ede88832336763627174d8486b68dd` |
| `scripts/l2_baseline.py` | 304 | `250509a028ebbeb94b4d7ed9100b2486c0cbe515483f3303f4a3435d2dcb58d3` |
| `scripts/l2_token_regression.py` | 808 | `4868e36d3dcb087f2e0cdc79931024e59fb07bd7b061ca7732b484ce9ab90a70` |
| `src/townlet/config/world_roster.py` unchanged | 312 | `1c3f4ad0f29e663a3f7976b10593e08223bba2b46420b2d4472451a78c667f33` |

All six DemoRunner call sites now pass an explicit declaration. UnifiedServer requires a keyword-only actual `WorldRosterDeclaration` and retains it before configuration resolution. Both training CLIs require `--world-roster` and parse its exact DTO before run preparation; training metadata records declaration and canonical manifest digest. Evaluation reads the existing canonical manifest and checks it against the recorded metadata before constructing the runner. Token resume validates the supplied declaration against that same stored identity before appending a training attempt; normalized command provenance records the explicit input path. No generated identities or fallback paths were added.

The episode-lane recipe explicitly authors `episode-lanes-early-world` and `episode-lanes-late-world`, passes those same IDs to its runner and direct ENV, and supplies the recipe's authored training seed and exact lane binding. Its old population/exploration/reset/manual-step choreography is unchanged and still requires migration. Both greedy evaluation loops likewise retain their functionality and still owe genuine current manual lifecycle integration.

Root separately reports migration of the actual `scripts/run_demo.py` launch boundary to required `--world-roster`, parsed with the real declaration decoder before launch/server construction and forwarded to UnifiedServer. That source remains outside this agent's inspected scope; this is an attributed integration-owner update, not an independent audit.

No tests, application imports, formatters, staging or commits were performed by this writer. One read-only `git status --short` was inadvertently included in the initial resumed inspection despite root reserving Git; no Git mutation occurred. Root owns all verification and publication. Candidate source is frozen for root; no qualified-pass claim follows.

Suggested existing pytest file nodes (filenames discovered only; their bodies were not opened within this five-body scope):

- `tests/test_townlet/unit/demo/test_unified_server_unit.py`
- `tests/test_townlet/unit/scripts/test_l2_baseline.py`
- `tests/test_townlet/unit/scripts/test_l2_token_regression.py`
- `tests/test_townlet/integration/test_authored_episode_lanes.py` — known dependent lifecycle work must be repaired before interpreting this as a completed owner gate.

Current callers/fixtures must supply explicit declarations; no compatibility defaults are proposed. Add focused canonical-manifest/refusal/resume/transport assertions and run actual CLI collection/static checks under root's source freeze. All checks remain unrun by this writer, and package closure remains open.
