# Hamlet: the 66 decisions against the repo (13 Dec 2026)

> Snapshot as of 13 Dec. Rulings made later that day are noted inline; `ACTIVITIES.md` is the current work list.

Checked against `tachyon-beep/hamlet` main at **00f971ec** (PR #125, the close-out, merged 13 Dec 01:55 UTC). Read only: nothing was committed, pushed or opened. The decided design is the document set that PR #185 brings into `docs/architecture/`. Evidence is file:line at that commit; paths are under `src/townlet/` unless they start with another folder.

## 1. Where things stand

- **Counts across the 66:** 7 built, 13 partly built, 33 not built, 4 contradicted by code that landed after the ruling, 9 with nothing to build (direction or process rulings).
- **The rulings are not in the repo.** None of the 66, OPEN_QUESTIONS, CHANGES, or the seven new docs (AGENTS, CAC, EXPERIMENTS, EXPORT, PRIMITIVES, REFERENCE_EXPERIMENTS, RUNTIME) is anywhere in it. The six architecture docs the repo has (VFS, COMPILER, UAC, HLD, STRATA, BAC) are the old pre-revision text with small patches from later PRs. The remediation session asked "Where do they live?" on 13 Dec and got no answer.
- **The repo is one agent per world throughout.** 77 "S1" comments in 32 files; `num_worlds = num_agents` (`vfs/registry.py:184-190`); `positions` is `[num_agents, dim]` (`environment/vectorized_env.py:586`). Step B has not started. Nothing found blocks its design; it is the work step B has to do.
- **The step B gate (q53) is half open.** The token hash move and the #8 learning check have landed. Both evaluator fixes have not, so by the 11 Dec ruling step B can't start yet.
- **Four landings went against a ruling made a day or two earlier:** unfiltered `sum_agents` and family (q27), one `structure` token per blocked cell with no cap (q30), `time_in_window` with an explicit period (q32), and a separate world-roster JSON file (q58).
- **One defect in a ruling's premise:** v3 §2.4 (and VFS.md §9.2) says an item's `variable_element` rows carry "the same `owner_slot` number the `item` token carries". In code they don't: the token's `owner_slot` is the holder's inventory slot, -1 on the ground (`environment/token_publishers.py:322`, `environment/vectorized_env.py:1183-1190`, `docs/config-schemas/items.md:800`); the rows' `owner_slot` is the item's own slot (`universe/dto/token_spec.py:387,1185-1188`). A set brain can't join a ground item's rows to its token, and no test covers the join.
- **The learning check landed but two of three levels don't learn:** L0_0 beats random and wait-only; L0_5 and L1 only tie a wait-only policy; the Delirium A/B contrast is untested (README.md:44-56). Its evaluation reuses the training roster and scores extrinsic return, so it isn't held out (q56) or measured (q19).

## 2. Decision by decision

Status key: BUILT, PARTLY, NOT BUILT, CONTRADICTED, N/A (nothing to build).

### A. Proposals
| q | Ruling | Status | Evidence | What's missing |
|---|---|---|---|---|
| 55 | Reward weights drift only as a CAC step (per-term replay rescoring, ramp, measure, fixed term list) | NOT BUILT | Replay stores one scalar reward (`training/replay_buffer.py:41`); per-term reward is telemetry only (`environment/vectorized_env.py:1606`) | Per-term replay columns, weight fields, CAC, measures |
| 56 | One held-out world set per experiment, disjoint from training | NOT BUILT | Evaluation takes the checkpoint's training roster (`demo/policy_evaluation.py:107-114`); no world set in `config/evaluation_config.py` | Docs call evaluation "held-out" and "Shipped" (README.md:355, `docs/config-schemas/evaluation.md`), which is not true |

### B. The [OBVIOUS] batch
| q | Ruling | Status | Evidence | What's missing |
|---|---|---|---|---|
| 3 | Each agent's reward from its own row; team terms only where declared | PARTLY | True only because row = world = agent (`training/reward_calculator.py:40`); no team term in src | Reward indexed by world and agent; declared team term (with q40) |
| 4 | One learner per brain, own γ, shaping per brain | NOT BUILT | γ required, one per level (`config/learner_config.py:14-31`); shaping binds it (`universe/compilers/rewards.py:70`) | Step A |
| 5 | One group mechanism for agents, items, affordances | NOT BUILT | Items and affordances are separate core families (`universe/families.py:394-520`) | Step B base; q11, q13 wait on it |
| 6 | Instance capacity fixed at compile | PARTLY | `item_capacity` fixed at compile (`universe/dto/token_spec.py:1396`) | No groups yet. README.md:232 still promises "variables created at run time" |
| 8 | Others seen only through declared exposure, filtered by vision | PARTLY | `exposed_to` admits only the agent itself (`vfs/access_policy.py:21`); vision filters spatial tokens | No "exposed to other agents" vocabulary; agent token capacity is 0 |
| 12 | Bars are a template over rules | PARTLY | `bars` family deleted; meters are variables + rules + terminals | No template brings the vocabulary back (needs q14) |
| 15 | Tier is per field; operator config may live outside the pack, recorded | NOT BUILT | Roles are per family (`universe/families.py:395-520`); only per-field flag is `identity: False` | Blocks q16, q51, q55 |
| 16 | Drive and terminals are define; measures user; weights user-tier | PARTLY | Drive and terminals gate resume (`universe/families.py:486-487`) | No measures family; weights can't be split from the term list |
| 18 | Compiler, not a lint, enforces no hidden defaults; item and affordance defaults go with the hash move | PARTLY | Still a source lint (`scripts/no_defaults_lint.py`, `.defaults-whitelist.txt` exempts whole config DTO files) | Affordance defaults gone; item, action and rule defaults remain (list in §4). The hash move already landed without removing them |
| 19 | Clock and curiosity annealing read a declared measure | NOT BUILT | `curriculum/completion.py:177`, `curriculum/static.py:20`, `exploration/adaptive_intrinsic.py:211-225` read survival | Needs a measures family |
| 22 | Reference experiments as packs compiled in CI, plus an A-against-B pair | NOT BUILT | Only `configs/reference/model_pack`; no Schoolyard, Zyjkl or Stellaris-like pack | CI already validates every pack under `configs/`, so new packs get CI free |
| 23 | Front-end schema generated from DTOs | NOT BUILT | No `model_json_schema` use anywhere | Later; front end is a viewer today |
| 24 | `writable_by` binds the engine's own dynamics | BUILT | `universe/validation/static_access.py:120-126`; `vfs/registry.py:1126,1138` | Only `engine` can be a writer until q66 |
| 25 | Refuse or cut what parses but never runs; advisories only in `check` | PARTLY | `for_each … as:` cut; bad normalisations refused at exposure | Still parse and never run: item `tags`, effect budget 0, `clamp`/`last_write_wins` (same as overwrite, `vfs/vtc.py:646`), write `telemetry_label` and rule `effect` label. `compile` still prints ADVISORY lines (`universe/__main__.py:198`) |
| 26 | Raw thresholds; costs on any bounded variable | BUILT | Price is a `requires` conjunct plus a command | |
| 38 | Simultaneous actions on one thing: declared, seeded, recorded tie-break | NOT BUILT | Claims are per world and never contend; earlier claim wins (`vfs/vtc.py:1224-1279`) | Step B. Docs still describe "first valid claimant" |
| 39 | As q8 | PARTLY | As q8 | |
| 41 | One tick of latency between cooperating brains | N/A | Observation built once per step | Step A; today's step order fits |
| 47 | Nothing may move the brain's contract hashes | NOT BUILT | No drift plans; `brain_hash` and `token_type_schema_hash` gate resume and can serve as the limit | Needs CAC |
| 48 | Capacity derived from the plan at compile | NOT BUILT | No CAC plan | As q6 |
| 51 | Drift plans user tier; no stage changes a define | NOT BUILT | No tiers, no plans | Needs q15, q45 |
| 57 | Q head declares activation, layer norm, dropout | NOT BUILT | `QHeadConfig` has `type` and `hidden` only; hard-coded `relu`, `layer_norm=True`, `dropout=0.0` (`agent/networks.py:414`) | Was meant to share the token hash move so checkpoints break once; it didn't |
| 58 | Training roster may derive `w0..wN-1`, shown by `inspect`, kept in the run | CONTRADICTED | `--world-roster` JSON required (`scripts/run_demo.py:57-60`); `docs/config-schemas/run.md:16-17` says it is "not an index synthesized from the world count" | Derive in the run; drop the file |

### C. Calls that block step B
| q | Ruling | Status | Evidence | What's missing |
|---|---|---|---|---|
| 7 | Finished instance: required per-group setting; "leaves" first | NOT BUILT | `dones` are per world | Groups and a presence mask |
| 27 | General filtered `*_over` reductions first; `sum_agents` not built | CONTRADICTED | `sum_/min_/max_/mean_/any_/all_agents` landed 13 Dec (`world/expression/functions.py:1600-1648`), no `where:` or `empty:` | Replace with `*_over` |
| 31 | Location is substrate state keyed by instance, read-only variable | PARTLY | Only movement actions change position; no rule writes it | Key by instance within a world; expose as read-only variable. README.md:218,371 and STRATA.md:297 still promise authored position writes |
| 33 | Stratum says what space allows; group says whether it blocks and how it spawns | NOT BUILT | Blocked cells and a per-level `spawn` in `config/arena_config.py` | Cell capacity, blocking flag, spawn on the group |

### D. Direction
| q | Ruling | Status | Evidence | What's missing |
|---|---|---|---|---|
| 10 | The primitive test | N/A | No primitive/template split in code | Would show as a primitive registry |
| 11 | Object array starts as a group member (`bag`) | PARTLY | Built-in per-agent inventory (`config/items_config.py:220`) | Fixed engine feature, not a declared member; needs q5 |
| 13 | Affordance is a template; multi-tick progress is the primitive | NOT BUILT | Core family with `instant`/`multi_tick` | Needs q5, q14 |
| 14 | Versioned `std/` library; pack-local templates | NOT BUILT | No template code | Blocks q12, q13, q17, q60, q61 |
| 17 | Starters expanded at compile, plus a write-out command | NOT BUILT | No `starter` anywhere | The beginners' on-ramp |
| 20 | Minimal run-against-run comparison after the evaluator fix | NOT BUILT | No compare command; learning check compares ad hoc | Needs q56 and measures |
| 28 | Neutral meter vocabulary; meters can be hidden | BUILT | Meters are variables; `meter` token is now `variable_element`; `exposed_to` separate | |
| 29 | Exposure per experiment | BUILT | `variables` is pack scope with per-variable `exposed_to` | Repo VFS.md:624,889 still teach exposure by level |
| 45 | CAC is a sixth pillar | NOT BUILT | `curriculum/` is a static one-stage clock | |
| 49 | Hand changes logged as a manual stage, run marked hand-steered | NOT BUILT | | Needs CAC |
| 50 | Evolution stays out of CAC | N/A | No evolution code | |
| 52 | Keep YAML | BUILT | | |
| 59 | Curiosity moves to the learner | NOT BUILT | Still `drive.intrinsic` (`config/drive_config.py:118-150`) | Annealing also reads survival (q19) |

### E. Several brains (step A)
| q | Ruling | Status | Note |
|---|---|---|---|
| 2 | Random brain set, required `per_run`/`per_episode`, seeded | NOT BUILT | Seeded draw machinery exists |
| 21 | Evolution set, after per-brain learners | NOT BUILT | Nothing blocks |
| 40 | Shared team reward and per-brain reward, each declared; shared first | NOT BUILT | With q3 |
| 43 | Frozen opponents from the last N checkpoints | NOT BUILT | Nothing blocks |
| 44 | Arbiter general, fixed priority first; losers learn off-policy | NOT BUILT | Nothing blocks |

### F. Housekeeping
| q | Ruling | Status | Evidence / note |
|---|---|---|---|
| 9 | Three-layer topology retired; filter pipeline after 0.2.0 | N/A | Repo `docs/architecture/BAC.md:230-282` still presents the three layers as "the direction" |
| 30 | `structure`: one token per blocked region, capped | CONTRADICTED | One slot per blocked cell, no cap (`environment/token_publishers.py:529-545`), landed 12 Dec |
| 32 | `time_in_window` period from `day_length` | CONTRADICTED | `time_in_window(time, start, end, period)` (`world/expression/functions.py:2408-2420`) |
| 35 | Cache keyed by pack content; level named at launch | BUILT | `universe/compiler.py:720-743`; `config/resolved_launch.py:38-89`. The key also folds in path and tool versions |
| 36 | Export reuses transfer's checks | NOT BUILT | No model export; `training/transfer.py` has the checks to reuse |
| 37 | No `internal/` audits in the repo | N/A | None in repo, but VFS, HLD and UAC still cite `internal/` as sources |

### G and H. Follow-ups and late finds
| q | Ruling | Status | Evidence / note |
|---|---|---|---|
| 60 | A molecule may use molecules, pinned | NOT BUILT | Needs q14 |
| 61 | User libraries usable outside their pack | NOT BUILT | Needs q14 |
| 53a | Join key: items through `owner_slot`; no agent key; four must-not-build items | PARTLY (defect) | Rows keyed `profile:var` (as ruled). The four bans are all respected. The `owner_slot` join is broken (see §1) |
| 53b | Twin rule per brain under `slot_identity: none` | BUILT | `universe/compilers/observation.py:240-292`; tests in `test_binding_findings.py`; stamps reach run records |
| 62 | Vision and clock facts are defines, move into `level.yaml` | PARTLY | Act as defines today (family gates resume); not moved (needs q46) |
| 63 | Mixed axes refused | BUILT | `SubstrateConfig.type` is one literal (`config/stratum_config.py:121`); no explicit message |
| 64 | Privileged reads for training only, per brain | N/A | DQN only |
| 65 | No separate access boundary for brains | N/A | Consistent: roles closed to engine and agent |
| 66 | Richer actor set with step B | N/A | Consistent: nothing built ahead |

### Rulings decided 11 Dec (in CHANGES.md)
| q | Ruling | Status | Evidence / note |
|---|---|---|---|
| 1 | Step B before step A | N/A | Neither started; nothing contradicts the order |
| 34 | Resume re-seeds at episode boundaries | PARTLY | Effect streams re-derive per episode (`effects/streams.py:28-45`), but the runner still captures and restores live Python, Torch and CUDA state (`training/native_rng.py:163-165`, `demo/runner.py:943`); CHANGELOG claims "exact resume". Revised 13 Dec: live custody stays, so this needs no work |
| 42 | Shared or separate network: required user setting | NOT BUILT | No `per_agent` anywhere |
| 46 | Fold `curriculum` into one `level.yaml` per level | NOT BUILT | 80 `curriculum.yaml`, 0 `level.yaml`; family still in `universe/families.py` |
| 53 | Before step B: hash move, join key, evaluator fixes, #8 check | PARTLY | Hash move built; #8 built; join key has the defect; evaluator fixes not built (`demo/policy_evaluation.py:91` names no terminal; `:109` uses the training roster) |
| 54 | Step B ships `per_agent: shared` only | NOT BUILT | One shared `q_network` already (`population/vectorized.py:403`) is the base |

## 3. Where the repo's docs and the decided docs disagree

**Decided docs missing from the repo:** AGENTS, CAC, EXPERIMENTS, EXPORT, PRIMITIVES, REFERENCE_EXPERIMENTS, RUNTIME, CHANGES, OPEN_QUESTIONS. `.gitignore:153` ignores a root `/AGENTS.md`, so the name needs a home under `docs/architecture/`.

**Repo docs that state something a ruling reverses:**
- Survival vocabulary as baseline ABI: `docs/architecture/VFS.md:1820-1835` ("eight canonical bars"), `:322-327`, `:976`, `:1597` (q12, q28). VFS.md:19 says the opposite.
- Exposure by level: `docs/architecture/VFS.md:624`, `:889` (q29).
- `curriculum.yaml` as a level family: `UAC.md:112,119,164`, `HLD.md:32`, `COMPILER.md:82,359`, `README.md:197`, `docs/concepts-index.md:74` (q46, q62).
- Three-layer topology as the direction: `docs/architecture/BAC.md:230-282` (q9). Curiosity from the drive: `BAC.md:151` (q59).
- No hidden defaults enforced by a lint: `CONTRIBUTING.md:106-110`, `UAC.md:171` (q18).
- Separate roster file: `README.md:114-121`, `docs/config-schemas/run.md:16-17` (q58).
- Evaluation called held-out and shipped: README.md:355, `docs/config-schemas/evaluation.md`, `learner.md:70` (q56).
- Survival-based annealing: `docs/config-schemas/drive.md:170-177`, README.md:339, `docs/vision.md:148` (q19).
- `sum_agents` family as the reduction surface: CHANGELOG, `docs/config-schemas/expressions.md:518-527`, `variables.md:115,126,513` (q27).
- Per-cell structure tokens: README.md:216, CHANGELOG (q30). `time_in_window` period: `docs/config-schemas/expressions.md:557` (q32).
- `clamp`, `last_write_wins`, `effect` label, item `tags` taught as working: `docs/config-schemas/rules.md:62,100-102`, `items.md:198` (q25).
- Authored position writes promised: README.md:218,371, `STRATA.md:297` (q31). Variables created at run time: README.md:232,372 (q6).
- "First valid claimant" for claims: `VFS.md` §13.2, `docs/config-schemas/enabled_actions.md` (q38). New `household`/`faction` scopes: `VFS.md` §5.2 (q5).
- `internal/` cited as sources: VFS.md:2730-2737, HLD.md:9,207, UAC.md:8,205 (q37).
- Internal inconsistency: `HLD.md:242` says the learning check is pending; README.md:44 reports its results.

**Where the repo has moved past the decided docs** (landed 12-13 Dec; the decided docs still call these open or describe the old state): meters as variables with bars, `meter` token, cascades, `costs` and `opening_hours` removed; the `structure` token; one artifact per pack and `primary_level` gone; agent reductions; the `presentation` family holding meter display; token identity v3 stamps and traits; the learning check; pack-scope level families. The decided docs need these marked built (or, for q27 and q30, marked as built against the ruling).

**CHANGES.md "noticed outside" list, still true at 00f971ec:** curriculum fold not started (now 80 files); `variables.md:721` cites schema 1.29 (it is 1.93); `token_hashes.py:9,124` say four terms (five); `vfs/registry.py:152` shows `position` as a VariableDef; orphans `EFFECT_OBS_SLOTS` (`vectorized_env.py:347`) and `bind_manual_execution`; two tests read VFS.md byte-for-byte (`test_vfs_doc_transition_rule_examples.py:34`, `test_verify_r12_repairs.py:662`), so the revised VFS.md must keep those blocks.

## 4. Hidden defaults still in the DTOs (q18)

Omitting these is accepted and means something:
- Actions: `config/actions_config.py:37` `source_affordance=None`, `:44` `writes=[]`.
- Items: `config/items_config.py:43` verb `effects=[]`; `:87-107` `on_pickup`, `on_use`, `on_drop`, `local_commands`, `inventory_commands` all `[]`; `:163` `duration=None`; `:169` `cooldown=None`; `:400` `max_total=None`; `:407` spawn `when=None`; `:440` level `items=[]`.
- Rules: `config/rules_config.py:89,94,101,142` derive `phase`, `priority`, `telemetry_label` and rule priority when omitted, not shown as derived anywhere.
- Variables: `config/variables_config.py:76` `expression=None`.
- Network builder: the q head's activation, layer norm and dropout (q57).

## 5. Build list in dependency order

Each track is sized for one implementation agent, with a separate review. Tracks within a step can run side by side.

### Step 0: put the rulings in the repo (docs only, first)
- **Track 0, Docs home.** Bring the 13 decided docs, CHANGES and OPEN_QUESTIONS into `docs/architecture/` (the owner's ruling, 13 Dec), updated for what landed 12-13 Dec. Keep the VFS.md blocks two tests read. Fix the repo docs listed in §3 and the "noticed outside" items. The README describes what Hamlet is meant to do, with gap markers or a table of intent against actual (ruled 13 Dec), so claims such as held-out evaluation, authored position writes and run-time variables get a gap marker rather than being dropped.

### Step 1: the rest of the step B gate (q53), plus fixing what went against rulings
- **Track 1, Evaluator and measures.** (a) Each evaluation record names the terminal that fired and its outcome (`demo/policy_evaluation.py:91`), and the success curve counts capped episodes as 0. (b) A `measures` family (user tier per q16): declared measures separate from reward. (c) A held-out world set declared once per experiment, disjoint from training (q56). (d) Make the learning check use it. This closes q53.
- **Track 2, Second schema move, all at once so packs and checkpoints break once (ruled 13 Dec; schema changes are pre-approved for sound technical reasons):** q57 (declare the q head), q30 (structure per region with a declared cap), the item `owner_slot` join fix (a new field on the item token for its own slot, beside the holder's slot; ruled 13 Dec), the remaining item, action and rule hidden defaults (q18, §4), and q25's leftovers (cut `tags`, `clamp`, `last_write_wins`, unread labels; refuse budget 0; move compile advisories into `check`).
- **Track 3, undo the landings that went against a ruling (ruled 13 Dec; no schema move):** replace `*_agents` with `*_over(group, var, where:, empty:)` (q27); `time_in_window` reads `day_length` (q32); derive the roster `w0..wN-1` in the run, shown by `inspect`, drop the JSON (q58).
- **Track 4, Level fold:** one `level.yaml` per level (q46), with vision and clock facts as defines (q62); migrate the 80 `curriculum.yaml` files in one step (no backward compatibility).

### Step 2: comparison and the measured clock (after Track 1)
- **Track 5:** minimal run-against-run comparison on one measure over the held-out worlds (q20). Clock and curiosity annealing read a declared measure (q19). Curiosity moves to the learner (q59). Live RNG custody stays (q34 revised 13 Dec), so nothing to remove.
- **Track 6, Reference packs in CI (q22):** Zyjkl first (0-D, one agent, needs measures), then the A-against-B pair; Schoolyard after step B; the Stellaris-like one as its "solitaire" subset.

### Step 3: step B, several agents per world (after Steps 1 and 2's gate items)
- **Track 7, Groups and capacity:** one group mechanism (q5), compile-time capacity (q6), `bag` as a group member (q11), agent key built within the four v3 bans.
- **Track 8, The world axis:** an agent axis inside every world (the 77 S1 sites); location keyed by instance, read-only variable (q31); presence and "leaves" (q7); per-agent reward and declared team terms (q3); `per_agent: shared` only, `separate` refused (q42, q54).
- **Track 9, Space and contention:** cell capacity in the stratum, blocking and spawn separation on the group (q33); declared, seeded, recorded tie-break (q38); exposure to other agents filtered by vision (q8, q39); richer actor set for `readable_by`/`writable_by` (q66).

### Step 4: tiers, templates, CAC (can start in parallel with step B once Step 1 lands)
- **Track 10, Tiers:** per-field tier (q15); drive term list define, weights user tier (q16); operator config outside the pack, recorded.
- **Track 11, Templates:** `std/` library and pack-local templates (q14), molecules of molecules (q60), shared libraries (q61); compiler-enforced no hidden defaults replacing the lint (q18), landed with starters (q17); bars kit (q12); affordance as a template over a brainless group (q13, after q5).
- **Track 12, CAC:** sixth pillar with its own compile step and record (q45); drift limit by contract hashes (q47); capacity from the plan (q48); manual stages and hand-steered marking (q49); user-tier plans that never change a define (q51); reward drift with per-term replay and a ramp (q55).

### Step 5: several brains (step A) and later
- q4 per-brain learners and γ; q2 random brain sets; q40 team and per-brain reward; q41 one tick of latency; q43 frozen opponent pools; q44 fixed priority arbitration; then q21 evolution; q64 privileged training reads with a learner beyond DQN. Later still: q36 export through transfer's checks, q23 front-end schema from DTOs, `rank_scaled` (q25), continuous walls (q30), filter pipeline (q9).

## 6. Questions for the owner

The owner ruled on questions 1, 2, 3, 4, 6, 7 and 8 on 13 Dec; question 5 is open.

1. **[OBVIOUS] Ruled 13 Dec: the 66 rulings and the 13 docs live in docs/architecture/.** Default: `docs/architecture/`, replacing the six old files, with OPEN_QUESTIONS and CHANGES kept as a decisions log. Policy it hides: once they're in the repo, the repo docs become the yardstick and the project-folder copy stops being the source of truth; whoever edits the repo can change a ruling's text. The remediation session asked this on 13 Dec and it's still unanswered.
2. **[OBVIOUS] Ruled 13 Dec: the four landings that went against a ruling are undone (q27, q30, q32, q58).** Default: yes, the ruling wins, and with no backward compatibility it's cheap. Policy it hides: whether a merged PR can quietly overrule a decision made the day before. A no on any of them means recording a changed ruling.
3. **[OBVIOUS] Ruled 13 Dec: q57, q30, the item join fix and the leftover hidden defaults go in one more schema move. Standing rule: schema changes are pre-approved when they're for sound technical reasons, under the no-tech-debt rule.** Default: yes, so packs and checkpoints break once more, not four times. Policy it hides: every trained checkpoint so far, including the learning check runs, stops matching.
4. **Ruled 13 Dec: the item token gets its own slot field beside the holder's slot (option a), because v3's premise doesn't hold in code.** The token's `owner_slot` is the holder's inventory slot; the rows' `owner_slot` is the item's own slot. Options: (a) give the item token a separate track for its own slot, keeping holder slot as it is; (b) make the rows carry the holder's inventory slot, which leaves ground items unjoinable; (c) rename one of them so they aren't mistaken for one number. I suggest (a), since it keeps both facts and makes the join explicit.
5. **Does the learning check count as passed for the step B gate?** It landed, but L0_5 and L1 only tie a policy that waits. Options: gate passed because the check exists and was run; or step B waits until those levels learn (or are reworked as teaching levels). I suggest treating the harness as the gate and logging L0_5 and L1 as a teaching-level problem, since step B doesn't depend on those two levels.
6. **[OBVIOUS] Ruled 13 Dec: the README describes what Hamlet is meant to do, with a gap marker where it falls short, or a table of intent against actual. So the held-out claim stays as intent, marked as not yet built.** Default: yes. Policy it hides: whether the README describes what Hamlet does or what it's meant to do.
7. **Ruled 13 Dec, revising q34: keep live RNG custody, since it works. The 11 Dec re-seed ruling meant "nice to have, but we have other priorities", not a wish to remove working code.** The ruling says re-seed at episode boundaries, but bitwise mid-episode resume works today and is tested; the CHANGELOG advertises it. Options: remove it as ruled (simpler, smaller checkpoints, loses exact mid-episode resume); or keep it alongside episode-boundary re-seeding. I suggest following the ruling, since step B multiplies the state to carry.
8. Ruled 13 Dec: triage, merge or split the 57 defects at will and file them as GitHub issues, or update ones already there; done in the 13 Dec issue triage (#126-#178).

