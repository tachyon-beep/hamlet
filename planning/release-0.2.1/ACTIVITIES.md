# Hamlet: one activity list (13 Dec 2026)

> **Order superseded.** The activities, their rulings, issues and done-checks stand. The order of work is now `NEXT-STEPS.md`: urgent bugs first, and every pack-breaking change (A05, A07, A08, A10-A16, A18, A19) in one migration, with the learning check (A09) after it.

Merges two plans into one ordered list for an implementation agent:
- the reconcile of the 66 rulings against `main` at `00f971ec` (`RECONCILE.md` in this folder, tracks 0-12), with the owner's 13 Dec rulings applied;
- The 13 Dec issue triage (branch `plan/issue-triage-2026-12-13`, commit `51a37ca65be`): issues #126-#178 filed, #95/#102/#108/#110 updated, 18 items dropped.

It also covers the 16 older open issues (#87-#117) and the 7 open PRs (#179-#185).

**How to run it.** An implementation agent builds each activity; a separate reviewer checks each PR before it lands. Everything lands on `release-0.2.1`, including small fixes; nothing merges straight to `main`, and `release-0.2.1` merges to `main` at the release. Merging to `release-0.2.1` is at the agent's discretion under the landing gates. Because GitHub closes issues only on merges to `main`, "closes #N" takes effect when the release merges (or close each issue by hand when its PR lands). Within a phase, activities marked *parallel* can run as separate implementation tracks. No backward compatibility anywhere. Schema changes are pre-approved when they're for sound technical reasons, under the no-tech-debt rule. The repo is public: issue and PR text uses no internal ids (qNN ids only where `docs/architecture/` defines them), no machine names or home paths.

**Status key for issues.** "closes #N" means the activity's PR should close it. "updates #N" means the issue's scope changes and the agent edits it.

---

## Phase 0. Land what is already open (4 activities)

**A01. Land the decided docs (PR #185).** *Track 0.*
- Status, 13 Dec: done apart from the DECISIONS.md fold in NEXT-STEPS.md P0. PR #185 merged into `main` with the edits below, and PR #187 landed the same commit on `release-0.2.1`. The owner ruled to leave `main` as it is; nothing to retarget.
- Do: retarget PR #185 (draft, CI green) to `release-0.2.1` and review it. Before merge, mark as built what landed 12-13 Dec (meters as variables, `structure` token, v3 stamps, learning check, pack-scope level families), and mark q27, q30, q32, q58 as "built against the ruling, being undone". Keep the two VFS.md blocks that `test_vfs_doc_transition_rule_examples.py` and `test_verify_r12_repairs.py` read byte-for-byte. Fix the repo doc lines listed in reconcile §3.
- Depends on: nothing.
- Done when: the 13 docs, CHANGES and OPEN_QUESTIONS are in `docs/architecture/`; the README has the intent-vs-actual table; both byte-for-byte tests pass; CI green; merged.

**A02. Review and land the six small fix PRs.** *parallel*
- Do: retarget #179 (closes #171), #180 (closes #170), #181 (closes #149), #182 (closes #127), #183 (closes #174), #184 (closes #178) from `main` to `release-0.2.1`, review each, and merge under the gates.
- Note: #183 adds a test of curriculum-disabled movement; A16 (level fold) moves that field, so the test moves with it. #184 adds version checks to actions/environment/experiment declarations; the Phase 3 activities (A10-A15) will bump those versions.
- Done when: all six merged into `release-0.2.1` or sent back with a reason.

**A03. Repo housekeeping after review.**
- Do: delete branch `plan/issue-triage-2026-12-13` (its content is now in `issue-triage/` in this folder, so nothing is lost). Replace the blanket `*.json` rule in `.gitignore` (line 98) with the specific JSON patterns it was meant to catch, so JSON under `planning/` and `docs/` is not silently skipped. Leave the untracked `openspec/` folder in the local checkout alone (it predates this work); the owner decides.
- Done when: branch gone; `git check-ignore` passes for a test JSON under `planning/`; CI green.

**A04. Rewrite #117 to match q27.**
- Do: #117 still states the 10 Dec ruling (build `sum_agents` and family). q27 (12 Dec) replaced it with general filtered `*_over` reductions. Edit #117's body to the q27 spec, or close it in favour of a new issue that A05 closes.
- Done when: no open issue asks for `*_agents`.

## Phase 1. Undo what landed against a ruling (1 activity, one implementation track)

**A05. Fix the expression and run surface.** *Track 3; q27, q32, q58.*
- Do, in one PR (packs break once):
  1. Replace `sum_/min_/max_/mean_/any_/all_agents` (`world/expression/functions.py:1600-1648`) with `*_over(var, where:, empty:)` over the world's agents; `empty:` is required (no hidden default). Design it so step B's `group` argument can be added without renaming (q27).
  2. `time_in_window(time, start, end)` reads `day_length`; remove the `period` argument (q32).
  3. Derive the training roster `w0..wN-1` in the run, show it in `inspect`, record it in the run; remove `--world-roster` and its JSON (q58).
  4. Give the gradient-noise expression one public name (closes #139).
- Covers: q27, q32, q58; closes #117 (after A04), #139.
- Depends on: A01 (docs say what to build).
- Done when: shipped packs migrated; `expressions.md`, `variables.md`, `run.md` and CHANGELOG updated; tests for `where:`/`empty:` and for a `day_length` other than the default; CI green.

## Phase 2. Close the step B gate: evaluator and measures (4 activities)

**A06. Evaluation names the terminal and its outcome.** *Track 1a; q53.*
- Do: every evaluation record names the terminal that fired and its declared outcome (`demo/policy_evaluation.py:91`); capped episodes count as 0 on the success curve. Report declared terminal outcomes in curriculum completion metrics too.
- Covers: q53 (evaluator fix 1); closes #176.
- Depends on: A01.
- Done when: an evaluation of a pack with two terminals shows which fired; a capped episode scores 0; test covers both.

**A07. Add a `measures` family.** *Track 1b; q16 (part), q19 prerequisite.*
- Do: declared measures, user tier, separate from reward. No measure is built in.
- Depends on: A01. *parallel with A06.*
- Done when: a pack can declare a measure, the run records it per episode, and `check` validates it.

**A08. Held-out world set.** *Track 1c; q56, q53 (evaluator fix 2).*
- Do: each experiment declares one evaluation world set, disjoint from training; compile refuses an overlap. Evaluation stops reusing the checkpoint's training roster (`demo/policy_evaluation.py:107-114`). Add declared baseline policies (uniform random over legal actions; constant action) as evaluation config.
- Covers: q56; closes #88.
- Depends on: A05 (roster derivation), A07.
- Done when: evaluation runs on the declared held-out worlds; a baseline is declared, not coded; README gap marker for held-out evaluation removed.

**A09. Re-run the learning check on the new evaluator.** *Track 1d; q53 (#8 check).*
- Do: the learning check uses held-out worlds, a declared measure and the declared baselines. Report L0_0, L0_5, L1 and the Delirium A/B contrast.
- Depends on: A06, A07, A08.
- Results are in the [README](../../README.md#held-out-learning-check). [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Step B may start. Track [teaching-level quality](https://github.com/tachyon-beep/hamlet/issues/213) separately.

## Phase 3. The one schema break (6 activities, one release)

All six land in one release so packs and checkpoints break once. A16 (Phase 4) should ship in the same release. Run them as parallel implementation tracks on one integration branch; A reviewer checks the combined migration before it lands.

**A10. Declare the Q head.** *q57.* Activation, layer norm and dropout become required fields of `QHeadConfig` (`agent/networks.py:414`). Done when: no hard-coded value remains; checkpoints from before refuse with a clear message.

**A11. Structure tokens per region, capped.** *q30.* One `structure` token per blocked region with a declared cap, replacing one per blocked cell (`environment/token_publishers.py:529-545`). Done when: a large blocked area yields one token; the cap is required and over-cap refuses at compile; README and CHANGELOG updated.

**A12. Item token gets its own slot field.** *q53a, ruled 13 Dec.* Add a field on the item token for the item's own slot, beside the existing holder slot (`token_publishers.py:322`). Done when: a test joins a ground item's `variable_element` rows to its token; v3's four bans still hold (no per-slot embedding, no slot index in `IdentityKey`, no branching on the names `item`/`effect`, no one-owner assumption).

**A13. Remove the remaining hidden defaults.** *q18; reconcile §4.*
- Do: make required (or delete) the defaults in actions (`actions_config.py:37,44`), items (`items_config.py:43,87-107,163,169,400,407,440`), rules (`rules_config.py:89,94,101,142`: derived `phase`, `priority`, `telemetry_label` must be shown as derived or made required) and variables (`variables_config.py:76`). Then shrink the no-defaults whitelist to specific entries.
- Covers: closes #126, #131, #132, #133.
- Note: #131 and #132 polish the source lint, which q18 replaces with a compiler check (A48). Do them only as far as removing the defaults removes the exemptions; don't extend the lint.

**A14. Cut what parses but never runs.** *q25.*
- Do: cut item `tags`; refuse an effect budget of 0 on a scope with declared effects, and cap budgets (closes #95, which already has the upper bound); move `compile` ADVISORY lines into `check` (`universe/__main__.py:198`); settle write labels (#152): keep one label field if telemetry reads it, cut the rest.
- **Verify first:** `clamp` and `last_write_wins`. The reconcile found they take the same storing path as `overwrite` (`vfs/vtc.py:646`); the triage dropped this as "implemented and documented" (`test_wp17_s8_rule_fields.py:246`). Read that test and `transition_schedule.py:292`. If each composition has behaviour `overwrite` doesn't, keep it and document the difference; if not, cut it (q25).
- Covers: q25; closes #95, #152.

**A15. Other schema renames that should ride this break.** *parallel*
- Use consistent field names for item state profiles (closes #151).
- Make semantic type meaningful on hidden variables or drop the field (closes #147; it touches resume identity).
- Delete `recording.enabled` (closes #113).
- Name checkpoint files by what the number means (closes #87).
- Done when (whole phase): one schema version bump; every shipped pack migrated; old checkpoints and packs refuse with a message naming the change; CHANGELOG lists every break; CI green.

## Phase 4. Level fold (1 activity)

**A16. One `level.yaml` per level.** *Track 4; q46, q62.*
- Do: fold `curriculum` into `level.yaml`, with vision and clock facts as defines; migrate all 80 `curriculum.yaml` files in one step; remove the family from `universe/families.py`. While moving `enabled_actions`: refuse unknown names in `enabled_actions.custom` (closes #92) and keep one spelling for "no custom actions" (closes #150).
- Depends on: A01; ship in the Phase 3 release.
- Done when: 0 `curriculum.yaml` remain; docs listed in reconcile §3 updated; #183's test still passes in its new home.

## Phase 5. Comparison, measured clock, curiosity in the learner (3 activities)

**A17. Run-against-run comparison.** *Track 5; q20.* Minimal compare command: one declared measure, two runs, the held-out worlds. Depends on A08. Done when: comparing two runs of one pack gives the measure for each with the seeds and worlds named.

**A18. Clock and curiosity annealing read a declared measure.** *q19.* Replace survival reads in `curriculum/completion.py:177`, `curriculum/static.py:20`, `exploration/adaptive_intrinsic.py:211-225`. Closes #175. Depends on A07, A16.

**A19. Move curiosity to the learner.** *q59.*
- Do: move `drive.intrinsic` to the learner; require explicit adaptive curiosity settings at construction (closes #134); test curiosity reward failure after a committed checkpoint (closes #164); define and measure novelty scaling across ICM and RND (closes #177); add declared reward clipping and running scaling on the learner (closes #128) since it edits the same config.
- Depends on: A18. Live RNG custody stays (q34 revised), so nothing to remove there.
- Done when: no curiosity field in the drive; learner config holds them all; docs updated.

## Phase 6. Reference packs in CI (1 activity)

**A20. Reference packs.** *Track 6; q22.* Zyjkl first (0-D, one agent, one meter, needs measures), then an A-against-B pair compared with A17. Then the config-only mechanics catalogue from #109 as further packs (updates #109). Schoolyard waits for step B; the Stellaris-like pack is its solitaire subset. Depends on A07, A17. Done when: packs compile in CI and the A/B pair's comparison runs in CI.

## Phase 7. Real bugs (11 activities, all *parallel*, any time after Phase 0)

Each is a small task with a regression test. None depends on the schema break unless noted.

- **A21.** Freeze expression variables after their world finishes (closes #146). Fix per world now; step B generalises to per instance (q7).
- **A22.** Explicit generator for prioritized replay sampling, captured in RNG custody (closes #141).
- **A23.** Anchor recording cleanup to verified directories (closes #166).
- **A24.** Make recording-root admission durable before capture (closes #167).
- **A25.** Check position tensor dtype before capturing recording frames (closes #169).
- **A26.** Ignore zero-count random and grid item rules in reachability checks (closes #172).
- **A27.** Hide live checkpoint progress during replay in the viewer (closes #173).
- **A28.** `config_snapshot/` excludes the compiled cache and a failed snapshot stops the launch (closes #99).
- **A29.** Verify cached declarations against the current pack on a cache hit (closes #168).
- **A30.** Document today's overlap behaviour for random item placement (updates #137); the full spawn contract moves to step B (A46, q33).
- **A31.** Remove the silent skip for unknown compiled item types (closes #140).

## Phase 8. Authoring and language gaps (5 activities, after Phase 3)

- **A32.** Typed null test for references (closes #144).
- **A33.** Infer vector widths through expression calls (closes #142); integer scalar variables as expression indices (closes #163).
- **A34.** Shared spatial expressions in levels with different affordances (closes #129). Do after A16, since the level fold changes where these live.
- **A35.** Effect duration accepts an expression (closes #90).
- **A36.** Readable multi-tick interaction progress (closes #136). This is the primitive q13 needs, so A48's affordance template builds on it.

## Phase 9. Tooling, diagnostics, performance (6 activities, after Phase 3)

- **A37.** Compiler diagnostics: right locations, no follow-on errors, labelled stages (updates/closes #102), with severity and help metadata (closes #155).
- **A38.** Structured compile result, schema lookup by family, legal symbols per context (closes #156, #157, #158). #157 is most of q23 (front-end schema from DTOs); build it from the DTOs so q23 is met.
- **A39.** Compiler cache: track format-relevant dependency versions (closes #143); reuse parsed YAML for the fingerprint (closes #154).
- **A40.** `check` cost: snapshot and restore instead of replay from tick 0 (closes #103).
- **A41.** Reuse entity visibility masks across token publishers (closes #148). After A11, which rewrites the structure publisher.
- **A42.** Expose policy transfer through the training CLI (closes #165), reusing transfer's checks, which q36's export will also use.

## Phase 10. Hygiene (1 activity)

**A43.** Delete dead code: unreachable checks and unused paths (closes #101), legacy action-label helpers (closes #138), obsolete version names in compiler config types (closes #160), unused checkpoint episode-completion path (closes #161), typed accessors for compiler family lookups (closes #162); add effect capacity to the field reference (closes #130). One sweep, split by PR if large.

## Phase 11. Step B: several agents per world (3 tracks, after the gate)

A09 is complete. [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Step B may start. Track [teaching-level quality](https://github.com/tachyon-beep/hamlet/issues/213) separately.

- **A44. Groups and capacity.** *Track 7; q5, q6, q11.* One group mechanism for agents, items and affordances; compile-time capacity; named collections of live references on group instances; agent key within the four v3 bans. Fold in the collection variable type (updates #115) and held-item reads and item removal (updates #108).
  - Done-check added 16 Dec (#135, [review](../../docs/design/item-identity-review.md)): an instance token carries a selector for its group where the author declares the group's identity observed; item traits compile; the item-state join is re-measured on a set brain and its encoding decided.
  - Built for 0.2.1. See the [implementation table](../../docs/design/a44-groups-and-capacity.md#72-steps) and [editable collection examples](../../examples/collections/README.md). Membership, placement and projection are independent. A pack supplies all inventory verbs.
- **A45. The world axis.** *Track 8; q31, q7, q3, q42, q54.* Agent axis inside every world (the 77 S1 sites); location keyed by instance as a read-only variable; presence and "leaves"; per-agent reward and declared team terms; `per_agent: shared` only. Add the `group` argument to A05's `*_over`.
- **A46. Space and contention.** *Track 9; q33, q38, q8, q39, q66.* Cell capacity in the stratum; blocking and spawn on the group (extends the overlap rule documented for #137); declared, seeded, recorded tie-break; exposure to other agents filtered by vision; richer actor set. Decide the typed self reference here (#145; see conflicts).

## Phase 12. Tiers, templates, CAC (3 tracks; can start beside step B once Phase 3 lands)

- **A47. Tiers.** *Track 10; q15, q16.* Per-field tier; drive term list define, weights user tier; operator config outside the pack, recorded. Fold in a recorded seed/budget override for quick runs (closes #89).
- **A48. Templates.** *Track 11; q14, q60, q61, q18, q17, q12, q13.* `std/` library and pack-local templates; compiler-enforced no hidden defaults replacing the lint, including the "required field with no behavioural consumer" check (closes #159); starters; bars kit; affordance as a template over a brainless group (needs A44, A36). Reusable authoring recipes are templates (closes #153).
- **A49. CAC.** *Track 12; q45, q47, q48, q49, q51, q55.* Sixth pillar; drift limit by contract hashes; capacity from the plan; manual stages; user-tier plans; reward drift with per-term replay and ramp.

## Phase 13. Step A and later (not for this round)

q4, q2, q40, q41, q43, q44, then q21 evolution, q64; later q36 export, `rank_scaled`, continuous walls, filter pipeline (q9). #110 (declared exception policy for author-space errors) is a design question with no track yet; it belongs here until someone takes it up.

---

## Overlaps merged

| Activity | Track / ruling | Issues it absorbs |
| --- | --- | --- |
| A05 | Track 3, q27 | #117 (rewritten), #139 |
| A06 | Track 1, q53 | #176 |
| A08 | Track 1, q56 | #88 |
| A13 | Track 2, q18 | #126, #131, #132, #133 |
| A14 | Track 2, q25 | #95, #152 |
| A16 | Track 4, q46 | #92, #150 (and #174's test moves) |
| A18 | Track 5, q19 | #175 |
| A19 | Track 5, q59 | #134, #164, #177, #128 |
| A20 | Track 6, q22 | #109 |
| A38 | q23 | #157 (with #156, #158) |
| A44 | Track 7, q5/q11 | #115, #108, #135 |
| A46 | Track 9, q33 | #137, #145 |
| A47 | Track 10, q15 | #89 |
| A48 | Track 11, q14/q18 | #153, #159, #136 (via A36) |

## Issues that conflict with a ruling

1. **#117 asks for `sum_agents` and family.** q27 replaced it. A04 rewrites it; A05 undoes the landing.
2. **#135 asks for an item identity signal in item observations.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Review [item identity](https://github.com/tachyon-beep/hamlet/issues/135) now. The v3 observation rule still applies. The review covers distinguishing types and transferring between packs.
3. **#145 asks for a typed self reference in agent expressions.** Not a direct conflict, but it puts agent identity into expressions before step B designs the agent key, which v3 ban 4 protects. Moved into A46.
4. **Triage drop of the `clamp`/`last_write_wins` part of one triaged item** disagrees with q25 and the reconcile's evidence. A14 verifies before cutting.
5. **#131, #132 (and #159)** improve the source lint that q18 replaces with a compiler check. Kept only as far as A13's default removal needs; #159 moves into the compiler check (A48).

## Track work with no issue

Track 1 (terminal in evaluation records, measures family, held-out worlds), all of Track 2 except q18/q25 (Q head, structure regions, item slot field), Track 3's q32 and q58, Track 4's fold itself, Track 6's Zyjkl and A/B pair, Tracks 7-12, and Phase 13. Whether to file them is question 4.

## Issues with no track

Bugs and hygiene that no ruling covers: #87, #90, #99, #101, #102, #103, #110, #113, #129, #130, #138, #140, #141, #142, #143, #144, #146, #147, #148, #151, #154, #155, #156, #158, #160, #161, #162, #163, #165, #166, #167, #168, #169, #172, #173. All are placed in Phases 3 and 7-10 above.

## Counts

| Phase | Activities |
| --- | --- |
| 0. Land what is open | 4 |
| 1. Undo landings against rulings | 1 |
| 2. Step B gate | 4 |
| 3. Schema break | 6 |
| 4. Level fold | 1 |
| 5. Comparison and curiosity | 3 |
| 6. Reference packs | 1 |
| 7. Bugs | 11 |
| 8. Authoring gaps | 5 |
| 9. Tooling | 6 |
| 10. Hygiene | 1 |
| 11. Step B | 3 |
| 12. Tiers, templates, CAC | 3 |
| 13. Step A and later | not scheduled |

Phases 0–10 (43 activities) cover this round. The [16 December decision](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026) allows work after the gate to start.

## Questions only the owner can answer

1. **Q1.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Step B may start. Track [teaching-level quality](https://github.com/tachyon-beep/hamlet/issues/213) separately.
2. **Float32 terminal timing.** [Decided 15 Dec](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026). Keep float32 and add an advisory to `check`.
3. **Q3.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Review [item identity](https://github.com/tachyon-beep/hamlet/issues/135) now. The v3 observation rule still applies.
4. **Q4.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Open only the [teaching-quality issue](https://github.com/tachyon-beep/hamlet/issues/213). Other unfiled activities stay in this plan.
