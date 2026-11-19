# BaC review shared brief

User request: split Brain as Code into subsystems, with each subagent inspecting at most 5,000 implementation lines and five implementation/test files, and evaluate code against spec. Astra separately reviews architecture and direction. This is REVIEW ONLY; no remediation has been authorized.

Pinned checkout: /tmp/hamlet-bac-4aa5363b at commit 4aa5363b (verify full SHA). Main /workspace/hamlet belongs to another documentation agent: never modify it. All reviewers share a read-only pinned checkout; write only your own report Bxx.md under /workspace/bac-review-2026-11-01 and scratch probes in /tmp/bac-Bxx/. No source/test/config edits, git mutations, new worktrees, stash, commits or pushes. Do not delegate further.

Budget: only open implementation/test files in your manifest entry; never expand beyond five files or 5,000 source lines. Source line counts include blanks/comments. Spec documents, this brief, authored YAML and new scratch probes are reference/evidence material outside that code-inspection budget. Existing tests may be RUN without opening additional implementation/test files. Ask coordinator for boundary evidence instead of reading extra source. Record actual inspected files/lines and any limits.

Read /tmp/hamlet-bac-4aa5363b/AGENTS.md. Root found no nested AGENTS and no Loomweave or Filigree tools/CLI. Do not try to claim unrelated tracker work. Use existing /workspace/hamlet/.venv/bin/python; set PYTHONPATH=/tmp/hamlet-bac-4aa5363b/src, cwd pinned checkout, assert townlet.__file__. Use CPU, torch.set_num_threads(1), and no long learning runs or dependency installs. Existing pytest with --no-cov -p no:cacheprovider and bounded focused paths is enough where relevant. All probes and cache/output go to your own /tmp/bac-Bxx/. Immutable shared checkout must remain clean.

Spec authority and required references:
- README.md current product framing; docs/architecture/BAC.md separates the REALIZED layer2 (network/optimizer/loss/replay/Q-learning) from UNBUILT cognitive topology/named module registry/execution graph layers1/3. Do not mark intentionally unbuilt target designs as implementation regressions.
- docs/config-schemas/brain.md and training.md (heed warning banners), docs/config-schemas/declarations.md, docs/product/decisions/0027-brain-is-level-overridable-and-lineage-divergence-must-be-legible.md.
- docs/product/prds/0005-truthful-episode-lanes.md: active-on-entry eligible transitions including terminal successor; [2,5] deaths ->7 transitions/5 vector ticks; one completion per lane; no phantom replay/RND rows; cap/budget truncations bootstrap using valid successor; authored death/retirement do not bootstrap; dead outcomes frozen; curriculum/DB/TB/recording agree.
- docs/superpowers/specs/2026-08-22-token-observation-representation-design.md for token/network/RND/transfer contracts; prefer newer compact-token spec and current source where explicitly superseded, classify conflicts honestly.
- docs/remediation/STATUS.md sections3,4,7.4: independent single-agent worlds, no backwards compatibility, no hidden defaults, no branches on domain names; RNG resume gaps already known. User asks for no ceremony: no PDRs or evidence-receipt bureaucracy.
Docs establish claims to test, never prove code works. Source establishes current behavior; a doc/source disagreement is not automatically a defect in source. Separate product/design gap, implemented contract violation, documentation drift, and uncertain candidate.

Review method: pin SHA; read assigned files/spec; identify behavior promised and actual consumers for each accepted field. Attack claims with small AUTHORED-PACK compile/construct/reset/step/update probes. Reproduce every reportable defect or give exact source-derived mathematical proof if execution infeasible; never imply a source-only finding was run. Record negative/refuted hypotheses and coverage limits. Existing green tests are a baseline, not acceptance. No code fixes. Cross-package witnesses matter: accepted->effective config; disabled-next-action Bellman targets; clocks/terminal events; checkpoint/RNG/mode; train vs inference all families.

Severity: P1 wrong reachable behavior, crash/silent corruption, broken isolation/determinism; P2 broken claimed contract, compile accepts what runtime cannot serve, missing refusal, hidden defaults or domain-name branch; P3 cleanup/documentation/performance. Do not invent findings to fill a quota. Known risks should be classified and checked, not re-reported as new.

Report required (write Bxx.md and return concise result):
1. SHA, slice and exact inspected-file/line budget.
2. Verdict GREEN / NOT GREEN / INCOMPLETE against implemented scope (no P1/P2 for green); key spec contracts checked.
3. Findings severe-first: id, severity/classification, concise claim, exact spec citation, source file:line, executable repro and observed output vs expected, impact.
4. Contract coverage table (holds/violated/not covered), known items closed/open/superseded, refutations.
5. Boundaries requiring another reviewer, explicit tests run/limits. Final hand-back must distinguish recorded historical failures from current reproduced behavior.

Astra preliminary verdict: foundation is coherent layer2, needs seam corrections rather than cognitive-graph rewrite. Priority seams: authored/effective config; completion and learner clocks; checkpoint/RNG state; all-family train/inference parity. Do not wait for Astra to investigate your own scope.


## User clarification — required hand-back

Every agent must return separate explicit DEFECTS and GAPS lists for consolidation, even if either is empty. A verdict alone is insufficient. Defects mean implemented behavior violates an applicable contract; gaps mean missing capability, spec ambiguity, or architectural limitation. Each entry carries id, severity/priority, classification, spec reference, exact source location, evidence/probe and observed-vs-expected result, known/new status, and any owning/related slice. Keep unverified candidates separate from confirmed defects. Do not double-count a cross-slice root cause. Return these lists in your final message as well as your report.

## Updated review authority — latest user instruction

User explicitly asks to reconcile the codebase against Astra's updated design. DESIGN-BASELINE.md in this report directory is the revised contract baseline (Astra is making its contract IDs explicit). Use that design's supported scope and invariants over conflicting older prose; classify older documentation as superseded. Coordinator will map every returned defect/gap and every slice's coverage to the baseline without rerunning unchanged evidence. Preserve original evidence and distinguish any newly proposed design requirement from a defect in a previously promised contract. Do not invent implementation evidence for an untested new requirement.

## Latest binding user policy

The design is extensible: additions/features/complexity/options are permitted. Removing, degrading, restricting or consolidating capabilities/accepted options requires user approval. This supersedes older blanket deletion recommendations. DESIGN-BASELINE.md r2 and APPROVAL-ITEMS.md apply. Consolidation of defect lists was explicitly requested and remains authorized. No production changes are part of this review.
