# BaC remediation/upgrade planning and review

User request: delegate the reviews into a remediation and upgrade implementation plan; have a fresh Astra agent at MEDIUM reasoning review it; iterate between planner and reviewer until technically APPROVED. Planning only: no production implementation, dependency installation, code/test edits, commits, PRs, or new training campaigns.

## Authority
- Pinned reviewed source: 4aa5363b5de54d9a112977c32c2975f37627197f, immutable /tmp/hamlet-bac-4aa5363b. Main checkout /workspace/hamlet remains at this SHA and has another documentation agent; never overwrite their files.
- DESIGN authority: /workspace/hamlet/docs/remediation/bac/2026-11-01-design-baseline.md (portable identical snapshot of Astra BAC-2026-11-01-r2; C01-C13).
- Finding authority: /workspace/hamlet/docs/remediation/bac/2026-11-01-findings.json (21 defect groups, 9 design gaps/qualifications, known/deferred items, candidate, refutations).
- Exact review inventory: /workspace/hamlet/docs/remediation/bac/2026-11-01-review-manifest.json.
- Supporting detailed reports B01.md..B12.md, CONSOLIDATED.md, APPROVAL-ITEMS.md and evidence: /workspace/bac-review-2026-11-01/.
- Root AGENTS.md applies; no Loomweave/Filigree tools or CLI were available. Do not claim unrelated tracker work.

## Binding user policy
The design is extensible. Add features, options and complexity when needed. Any removal, degradation, restriction or capability consolidation MUST be surfaced for user approval. Earlier blanket deletion instructions do not authorize such changes. Prefer additive solutions and preserve existing presets, mean family, zero-width constant policies, PER choices, accepted curriculum/recording options and public loaders. Do not turn implementation gaps into reduced scope by silently rejecting/removing them. Invalid values that already crash/corrupt are different from working capabilities.
Consolidation of defect lists is already requested and permitted. Reviewer technical approval is not user approval for a capability reduction. Keep any genuine reductive alternative explicitly unselected/approval-required; preferred plan should avoid blocking on those by choosing additive remedies.

## Output and ownership
- Planner owns ONLY /workspace/hamlet/docs/superpowers/plans/2026-11-01-bac-remediation-upgrades.md and its planning scratch notes under /workspace/bac-review-2026-11-01/plan-work/.
- Reviewer owns ONLY /workspace/hamlet/docs/remediation/bac/plan-reviews/round-NN.md.
- Coordinator owns portable authority snapshots, coverage checks and final index/review pointer.
- Do not mutate design authority or findings silently. If planning needs additive design choices, state them explicitly as proposals/decisions within the plan with rationale and acceptance; distinguish them from pre-existing C01-C13 requirements.

## Implementation-reading budgets
The user cap persists: each subagent may inspect at most FIVE implementation/test files totaling 5000 source lines. Specs/reports/YAML and generated planning/reference documents are outside the implementation inventory. Do not open any other source/test files, including via inspect.getsource or hidden broad source scans. Ask coordinator for interface inventory/owned boundary evidence instead of expanding.
Planner allowed:
- src/townlet/population/vectorized.py 1847
- src/townlet/config/brain_config.py 561
- src/townlet/training/prioritized_replay_buffer.py 758
- src/townlet/agent/networks.py 474
- src/townlet/demo/runner.py 998
TOTAL 4638 lines, five files.
Astra reviewer allowed:
- src/townlet/training/replay_buffer.py 651
- src/townlet/training/sequential_replay_buffer.py 543
- src/townlet/exploration/rnd.py 302
- src/townlet/demo/live_inference.py 1249
- src/townlet/recording/recorder.py 321
TOTAL 3066 lines, five files.
Read these from pinned checkout, not mutable main. Record actual inspected inventory. Prior reports already provide other source citations. No code execution needed unless a small signature/introspection query clarifies planning; no repeated test campaigns.

## Plan acceptance
Use writing-plans skill format and self-review. The user already supplied delegation/review method; do not ask them to choose a method or reapprove the r2 design before producing the plan.
- Cover all D01-D21 and G01-G09, every C01-C13 contract. Explicitly disposition K01-K06 and C01 finite-priority candidate (including qualification task where appropriate), with resolved/refuted items excluded from bug work.
- Exact file/task ownership, dependency DAG/order and coherent public/internal interfaces (names/types/units/shapes). Distinguish schema/data-contract steps from producers/consumers; do not leave undefined helper/types or placeholder 'handle X'.
- Each future implementation worker/reviewer task must have bounded read inventory <=5 implementation/test files and <=5000 projected lines. Include existing files and estimated new files/tests; task boundaries may share read-only interface references. Serial ownership for shared mutable files. Do not mask >5-files tasks by listing only modified files.
- Each task independently testable: meaningful regression/proof, red/green commands, numerical assertions from reviews, negative controls, cross-seam acceptance, commit boundary. Tests need not mirror implementation. No fake assertions/suites passing as acceptance.
- Concrete additive upgrade decisions for successor masks in historical replay/recurrent boundaries; mathematically correct PER estimators/sampling modes; recurrent PER and short-window/readiness/capacity; representation binding while retaining mean; effective/preset configuration identities; RND throughput/tail state; curriculum clocks/per-world application/adaptation; episode checkpoint modes/latest/schedules; transfer schema/fresh learner; deterministic/stochastic serving/eval isolation; content discovery; durable recording shutdown.
- Preserve genuine historical support and distinguish new guarantees from old code defects. Do not misstate D11 as observed native illegal draw, D15 as full-population proof, D17 as normal-producer corruption, exact RNG as currently promised, or inactive presets as confirmed defect.
- D21 additive recurrent PER is allowed; do not 'fix' by closing accepted authoring without user approval. Preserve zero-width support/presets/mean/options. Gamma-zero inclusion is adopted r2.
- Clocks: optimizer/target/LR schedules on successful updates; replay warmup/capacity in retained eligible transitions; epsilon/checkpoint batch episodes; stage dwell eligible lane transitions; predictor consumed minibatches. No blanket total_steps rename.
- Exit/acceptance: fresh other-model adversarial review per package, fixed-SHA detached verification, repairs before dependencies; full repository gate at final candidate, all-family support matrix and joint authored probes, then finite learning comparison. Reviewer test counts overlap; root baseline670 passed5 skipped is historical and does not prove future fixes.
- No categorical bans on cognition/algorithms/complexity. Unbuilt targets need honest roadmap disposition, not arbitrary scope cuts.

## Review protocol
Planner drafts/self-reviews then sends coordinator exact path, content SHA256 and coverage summary.
Astra medium evaluates exact file SHA256 and writes round-NN.md with verdict APPROVED or CHANGES REQUIRED, exact reviewed hash, blocking findings with precise plan section/line and required correction, plus nonblocking suggestions. No rubber-stamp; approve only an executable, consistent plan covering the material findings and preserving user policy.
Coordinator routes review feedback to the SAME planner, which revises and sends change summary/new SHA; SAME reviewer re-reviews. Repeat without arbitrary round cap until no blockers.
Final approval must apply to final byte-identical plan. Do not edit approved plan after approval without re-review. Technical approval can leave explicitly unselected reductive alternatives, but may not approve implementing them on behalf of user.

