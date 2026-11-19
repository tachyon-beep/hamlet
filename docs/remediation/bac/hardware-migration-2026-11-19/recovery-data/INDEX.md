# BaC review and design reconciliation

**Design baseline:** [Astra BAC-2026-11-01-r2](DESIGN-BASELINE.md). **Result:** [CONSOLIDATED.md](CONSOLIDATED.md).

Reviewed SHA: `4aa5363b5de54d9a112977c32c2975f37627197f`. All 12 reviewers returned explicit defect and gap lists; each report now includes a coordinator crosswalk against updated C01–C13. Main checkout and production code are unchanged.

21 consolidated existing-contract defects (5 P1, 16 P2), 9 design gaps/qualifications, plus separate known/deferred and refuted items. Inactive preset identity is a gap, not a counted defect. Additions are permitted; reductive choices are listed in [APPROVAL-ITEMS.md](APPROVAL-ITEMS.md).

| Slice | Subsystem | Implementation files | Lines | Report |
|---|---|---:|---:|---|
| B01 | Brain authoring and construction | 5 | 1,376 | [B01.md](B01.md) |
| B02 | Networks and token observation ABI | 5 | 2,994 | [B02.md](B02.md) |
| B03 | Learner and lane lifecycle | 5 | 2,331 | [B03.md](B03.md) |
| B04 | Replay and sequence storage | 5 | 2,060 | [B04.md](B04.md) |
| B05 | Exploration and intrinsic reward | 5 | 857 | [B05.md](B05.md) |
| B06 | Curriculum and progression | 5 | 945 | [B06.md](B06.md) |
| B07 | Brain compilation and effective configuration | 5 | 2,788 | [B07.md](B07.md) |
| B08 | Artifacts, checkpoint identity and transfer | 5 | 2,594 | [B08.md](B08.md) |
| B09 | Training runner and live inference | 5 | 2,836 | [B09.md](B09.md) |
| B10 | Training outcomes and persisted telemetry | 5 | 1,655 | [B10.md](B10.md) |
| B11 | Environment-to-learner boundary | 5 | 2,264 | [B11.md](B11.md) |
| B12 | Launchers, baseline evaluation and configuration loaders | 5 | 1,555 | [B12.md](B12.md) |
| Astra | High-level architecture + revised design | 5 | 4,354 | [Updated design](DESIGN-BASELINE.md); [historical first pass](architecture.md) |

The caps are five implementation/test files and 5,000 source lines per reviewer. Shared specifications, YAML reference material and generated probes are outside that code-inspection inventory. The 12 implementation slices cover 52 unique files, including every non-initializer module in agent/training/population/exploration/curriculum. Shared boundary files are deliberately assigned to more than one slice, within each budget.

## Source assignments

### B01 — Brain authoring and construction

Declared architecture, optimizer, loss, replay/Q-learning and training overrides: every accepted field must change behavior or refuse; required/extra fields; invalid combinations; actual optimizer/loss/schedule behavior.

- `src/townlet/config/brain_config.py` — 561 lines
- `src/townlet/config/training_v2_config.py` — 440 lines
- `src/townlet/agent/network_factory.py` — 171 lines
- `src/townlet/agent/optimizer_factory.py` — 162 lines
- `src/townlet/agent/loss_factory.py` — 42 lines

### B02 — Networks and token observation ABI

Flat, dueling, token-set and recurrent networks; compiled token ABI, masks/empty sets, mean/attention aggregation, hidden state shape, static context, permutation/visibility and transfer identity.

- `src/townlet/agent/networks.py` — 474 lines
- `src/townlet/agent/token_input.py` — 116 lines
- `src/townlet/agent/token_diagnostics.py` — 180 lines
- `src/townlet/universe/dto/token_spec.py` — 2,093 lines
- `src/townlet/universe/token_hashes.py` — 131 lines

### B03 — Learner and lane lifecycle

Real Q updates, vanilla/Double DQN, successor action legality, recurrent targets/burn-in/padding/hidden state, learning clocks, target sync, clipping, eligible lanes, completion exactly once, checkpoint state. PRIORITY: Astra sees action selection masked but Bellman targets unmasked at population lines894-917,999-1000: run disabled-successor-action high-Q witness for feedforward/recurrent and both DQN variants. No claim without runtime proof or fully explicit source-derived proof.

- `src/townlet/population/vectorized.py` — 1,847 lines
- `src/townlet/population/base.py` — 69 lines
- `src/townlet/population/runtime_registry.py` — 134 lines
- `src/townlet/training/state.py` — 261 lines
- `src/townlet/training/episode.py` — 20 lines

### B04 — Replay and sequence storage

Uniform/PER sampling, alpha/beta/importance weights/priorities, zero/NaN/invalid refusals, terminal vs truncation, recurrent sequences/padding/episode separation, restore validation/atomicity/RNG. Coordinate with B03 on missing next-action legality mask in replay and targets.

- `src/townlet/training/replay_buffer.py` — 651 lines
- `src/townlet/training/prioritized_replay_buffer.py` — 758 lines
- `src/townlet/training/sequential_replay_buffer.py` — 543 lines
- `src/townlet/training/episode_accounting.py` — 75 lines
- `src/townlet/numeric.py` — 33 lines

### B05 — Exploration and intrinsic reward

Action legality, all-invalid mask and epsilon edges; RND predictor/normalization eligible samples, intrinsic scale, annealing gates/clocks, episode events, determinism/resume; accepted knobs with actual consumers. Inspect algorithm correctness, not claims of convergence.

- `src/townlet/exploration/action_selection.py` — 93 lines
- `src/townlet/exploration/base.py` — 118 lines
- `src/townlet/exploration/epsilon_greedy.py` — 118 lines
- `src/townlet/exploration/rnd.py` — 302 lines
- `src/townlet/exploration/adaptive_intrinsic.py` — 226 lines

### B06 — Curriculum and progression

Authored curriculum/thresholds, declared stages, progression/regression/progress windows, per-lane completion events vs batch updates, static vs adversarial behavior, checkpoint coverage, no survival-world special cases.

- `src/townlet/curriculum/base.py` — 86 lines
- `src/townlet/curriculum/factory.py` — 70 lines
- `src/townlet/curriculum/static.py` — 143 lines
- `src/townlet/curriculum/adversarial.py` — 565 lines
- `src/townlet/config/curriculum_config.py` — 81 lines

### B07 — Brain compilation and effective configuration

Content-based brain/training discovery, full level overrides, five effective brain overrides, provenance/location of refusal, compiled vs runtime semantics; current brain and training contracts across all four network families. Restrict compiler review to BaC-facing logic; VFS was already reviewed.

- `src/townlet/universe/compiler.py` — 965 lines
- `src/townlet/universe/raw_configs_v21.py` — 190 lines
- `src/townlet/universe/declarations.py` — 626 lines
- `src/townlet/universe/compilers/metadata.py` — 165 lines
- `src/townlet/universe/validation/semantics.py` — 842 lines

### B08 — Artifacts, checkpoint identity and transfer

Effective brain identity/lineage, artifact and cache round-trip, checkpoint strict validation, same-universe identity vs explicit cross-universe token transfer, token/schema vs flat/layout checks, atomic load/refusal. Source state owners B03/B09 share seam; request their evidence.

- `src/townlet/universe/compiled.py` — 1,566 lines
- `src/townlet/training/checkpoint_utils.py` — 777 lines
- `src/townlet/universe/token_hashes.py` — 131 lines
- `src/townlet/universe/pipeline.py` — 29 lines
- `src/townlet/config/base.py` — 91 lines

### B09 — Training runner and live inference

Authored configuration actually used by production runner, four-family train/inference parity, budgets/caps/resume state/RNG, checkpoint lifecycle, effective brain reconstruction. PRIORITY Astra sees unconditional episode5000 generalization randomization runner543-565 and always-AdaptiveIntrinsicExploration runner423-441: reproduce declared-vs-effective mismatch cheaply without a 5000-episode run.

- `src/townlet/demo/runner.py` — 998 lines
- `src/townlet/demo/live_inference.py` — 1,249 lines
- `src/townlet/demo/unified_server.py` — 540 lines
- `src/townlet/determinism.py` — 29 lines
- `src/townlet/training/episode.py` — 20 lines

### B10 — Training outcomes and persisted telemetry

Truthful persisted steps/transitions/survival/reward/completion, per-lane vs vector units, checkpoint step/curve linkage, recorder transitions after death, no duplicated completion/curriculum updates, consumers distinguish completed/interrupted/failed.

- `src/townlet/demo/database.py` — 639 lines
- `src/townlet/training/tensorboard_logger.py` — 486 lines
- `src/townlet/recording/recorder.py` — 321 lines
- `src/townlet/population/runtime_registry.py` — 134 lines
- `src/townlet/training/episode_accounting.py` — 75 lines

### B11 — Environment-to-learner boundary

Only BaC boundary, not a new VFS audit: reset/step observation alignment, eligibility on entry and terminal successor, action legality, termination vs truncation, agent/world independence and reset/resume ownership. Minimal authored lifecycle witness [2,5] ->7 transitions; send mismatches to B03/B04/B09.

- `src/townlet/environment/vectorized_env.py` — 1,702 lines
- `src/townlet/environment/action_mask_builder.py` — 206 lines
- `src/townlet/training/state.py` — 261 lines
- `src/townlet/training/episode_accounting.py` — 75 lines
- `src/townlet/training/episode.py` — 20 lines

### B12 — Launchers, baseline evaluation and configuration loaders

CLI-to-runner semantics, train/eval toggles and declared choices, baseline comparability, direct YAML readers vs declaration content discovery, flags/knobs ignored or late crashes, runnable authored workflow. Historical baseline script is not automatically current authority.

- `scripts/run_demo.py` — 242 lines
- `scripts/l2_baseline.py` — 279 lines
- `src/townlet/config/exploration.py` — 23 lines
- `src/townlet/config/curriculum.py` — 13 lines
- `src/townlet/demo/runner.py` — 998 lines

## Review artifacts

- [Updated design contracts](DESIGN-BASELINE.md)
- [Consolidated defects/gaps and coverage](CONSOLIDATED.md)
- [Machine-readable findings](findings.json)
- [Approval-dependent alternatives](APPROVAL-ITEMS.md)
- [Manifest and counts](manifest.json)
- [Root baseline log](baseline-tests.log)
- [Evidence bundle](evidence)

Root baseline:670 passed/5 skipped. Focused reviewer counts overlap and are not added. Coordinator independently reran learner and checkpoint witnesses. CPU-only review; no new learning campaign or full-suite qualification.
