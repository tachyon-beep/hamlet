# Remediation status and handoff

**Updated:** 2026-12-08.
**Branch:** `release-0.2.0` (local, the 0.2.0 target branch; renamed from `project-recovery-bac-2026-11-01` on
2026-12-07; its history is not pushed, and work reaches `main` as single-commit `land/*` PRs). VFS and the compiler were called
green on 2026-10-31 (§5).

**Current position (2026-12-07, late; supersedes the phase table below where they disagree).**
- BAC, Strata and the compiler packages are done and landed. `main` carries version 0.2.0 (PR #79) and the
  UAC packages 3a/3b (inert surface deleted, `check`, REST/MEDITATE removed), 4 (`when`/`available_when`
  legality) and 5 (pack-scope level families), landed as PR #80 (`20e9c126`). The release branch's tree
  equalled the landed tree after the merge-back.
- Rewards as expressions (absorbs #18). Design: `hamlet-bac-salvage/DESIGN-uac-rewards.md` (local, outside
  the repo); its "Review amendments" bind. Integrator-owned, locked acceptance references live in
  `hamlet-bac-salvage/parity/` (reward-trace probe and base capture-3, the R2a reward-program structure, the
  R2a resolved curiosity settings); lanes run them and may not edit them.
  - **Merged into `release-0.2.0`, gated, not yet landed:** R0 (`composition` and the unused DAC
    surface deleted), R1 (`completed`/`interacted`/`fraction`; substrate-aware affordance geometry), R2a
    (each level's drive compiles to a `reward_program`; `DACEngine` deleted) and R2b (the drive is
    authored as `extrinsic`/`shaping` terms with `kind: step|terminal`, `when` and `value`, plus a
    weighted intrinsic; the strategy DTO, modifiers and `terminal_rewards` deleted; every drive file
    rewritten; recipe pack `configs/test/drive_recipes`). Compiled schema 1.78.
  - **Merged:** R3 (`kind: potential` in `shaping`, γ bound from `learner.algorithm.gamma`, −Φ(s) on any
    terminal including lethal; compiled schema 1.79), merged with `deps/frontend` (npm overrides for glob and
    minimatch) and `deps/python` (floors raised, `setup-uv` v10.4.2, Python stays 3.14) under one gate. The
    rewards package is complete; the flagship potential approach variant stays deferred. The README (with
    status and gaps) and the owner-approved `docs/vision.md` edits are merged.
  - **Landed on `main` 2026-12-08** (PR #81, one commit whose tree equals the release tip; every CI row
    green). That landing also carried:
    - the live server sends canonical `action_names` beside the display labels, so a pack that relabels
      INTERACT keeps the aspatial log's affordance column;
    - `docs/concepts-index.md` (old named mechanic → how it is written now → proving test);
    - drift fixes in HLD, BAC, UAC, `terminals.md` and `docs/README.md`;
    - `vision.md` names potential shaping;
    - the defaults ratchet is 414.
  - **Now: meters as variables.** The design is reviewed and the owner approved the token payload and
    its hash (§3). Done:
    - two shipped bugs found by the review: the phase-commit clamp touched every world's row (an S1
      isolation defect, latent on shipped packs), and `sigmoid` and `**` gave results that depended on
      batch size (`**` now evaluates per row in float64, agreeing bitwise with `torch.pow` on its special
      values);
    - locked reference traces (CPU, CUDA, a 72-world leg and the training path) that every later step
      must equal bitwise, or explain;
    - general maths functions (`exp`, `log`, `sqrt`, `sin`, `cos`, `floor`, `ceil`, `round`, `sign`, `lerp`,
      `step`, `xor`);
    - required `encoder.slot_identity` (`none` or `learned`);
    - affordance-scope variables exposable to the agent, with per-affordance initial values and own-row
      reads;
    - two shipped GPU defects: an LSTM brain with dropout did not resume bit-exactly on CUDA, and a
      checkpoint trained on CUDA could not be evaluated or served on a machine without it.
  - In progress:
    - general VFS (named transition phases, `rules`, `requires`, `acted()`);
    - arithmetic overflow raising as a domain error (a shipped bug: `+ - *` could produce an unflagged
      infinity), and position functions served at every site that compiles them (a shipped bug: item
      commands read an infinite distance, affordance commands and `available_when` crashed).
    - Then, in order: one store; names; then dynamics, affordances and the hash move as one landing.
  - **Intended, not scheduled:** a learner reward transform (clip or running scale), after meters unless the
    learning check shows reward-scale trouble.
- After rewards: meters as variables (moves `token_type_schema_hash`; a recorded design decision since 2026-12-10), then #19 (done:
  one artifact per pack, `primary_level` dropped, every consumer names its level), then #8 (final gate and learning check). `docs/remediation` and this file are folded into
  normal homes and deleted at the end.

Read this first when resuming on another machine or in a cloud session. It is self-contained:
everything that used to live only in a local session scratchpad is in the repo now (see
[§9 Records](#9-records-in-the-repo)).

> **Update this file at the end of the current section.** When VFS and the compiler are called
> green, fill in [§5](#5-the-current-section-vfs--compiler-to-green), set "State recorded at" to
> the green SHA, and move the closed rows of [§7](#7-open-items-register) to §8.

---

## 1. Resume checklist

```bash
git checkout release-0.2.0   # local branch; not pushed
uv sync --extra dev --extra recording
git log --oneline main..HEAD          # the sprint's commits, newest first
```

Then:

1. Read §3 (rulings and rules) and §4 (method). They are binding.
2. Read §5. It says exactly what is left before VFS and the compiler are green.
3. Run the gate (§4.3) once at the tip to confirm the environment matches.

---

## 2. The plan and where we are

The owner approved this order (2026-10-24, "lock subsystems before integration"). A subsystem
is **done when a fresh review finds nothing material** (§5.1 defines "material").

| # | Phase | Status |
|---|---|---|
| 1 | VFS + compiler sprint: VFS round-2 WP9–WP17, compiler WP5–WP7 folded in | **Done** |
| 2 | VFS + compiler re-review, then call VFS and the compiler green | **Done: green (2026-10-31)** |
| 3 | Open a PR to `main`, every CI row green at the tip, merge | Deferred until the BAC remediation lands |
| 4 | Training-loop review and remediation (BAC) | **In progress**, §2.1 |
| 5 | UaC: items, affordances, rewards (`uac-items-affordances-rewards.md`) | Queued |
| 6 | Strata (`strata.md`) | Queued |
| 7 | Effects and expressions (`uac-effects-expressions.md`) | Queued |
| 8 | End-to-end shakedown: config in, behaviour out, a training run | Queued |

The per-subsystem plans for phases 5–7 are in this directory. Their source review is in
`review-2026-10-24/`.

### 2.1 BAC remediation (current)

Findings, with each fix commit and every open item, are in
[`bac/findings.md`](bac/findings.md); that file is the one home for BAC state.

Landed on `project-recovery-bac-2026-11-01`: curriculum fixes (merge `7ba9717364`), learning fixes
(`8d1de903b3`: sound compile trainability refusals, the declared-horizon zero-update rule with a
persisted verdict, eval-mode Double DQN selection, PER beta annealed over declared episodes), and
the reward ledger (`136804aeab`: exact composition component, non-finite rewards fail the run,
DAC defect fixes, schema versions bumped), and checkpoint-as-authority resume (`65db8a0e0e`: the
latest checkpoint is the only resume authority; every sink is truncated to it; a refused launch
changes nothing but lock files; reopening a judged boundary writes nothing; the output-history
machinery is deleted; explicit `--rewind-to-sequence`). Each merge was gated by the full suite, a
static review, learner-state parity probes against the previous tip, failure-path probes, GPU
runs and interleaved timing; checkpoint-as-authority also by red probes for every review finding
(`hamlet-bac-salvage/parity/redprobe_*`), failing on the pre-fix tip and passing at the merge.

Compiler step 0 (`9598d82287`: refuse unknown `spawn_effect` ids, located parse diagnostics, one
grammar with an interned parse, `OptimizationData` deleted, no declaration mutation) and step 3
(the merge below: `check_expr` is the only path from text to an expression; every consumer
takes the checked tree; `_expression_sites` deleted) are merged with every hash unchanged and
learner parity identical. One home per fact (the merge below) deletes `training.bac_options` and
its resolution table: curiosity scope, provider parameters and annealing are authored once in
`drive.intrinsic` (scope required; shipped packs `per_world`); replay is a tagged
`training.replay_buffer` union and flat capacity below the population refuses; `evaluation:` and
`token_encoder` are explicit; no initial checkpoint and a final one on every clean stop; the
adversarial curriculum and the lane checker are deleted. Its three open review items are fixed
(`10647f2febd`). Compiler step 1 (the merge below) registers every declaration family once
(`universe/families.py`: wrapper key, schema, scope, merge rule, identity role, hooks); discovery,
artifact codec, hashes and the checkpoint gate derive from it, and every pack file is wrapped by
its family key (`items` and `items_appearance` are distinct). Open nit: a stage-marker log test derived
from `CompilationStage`. The learner/run/evaluation split is merged: `training` is deleted; `learner` (algorithm, optimizer, loss,
replay, update, behaviour), `run` (identity: seed, worlds, declared episodes, gated; envelope: interval,
recording, output, never gating) and `evaluation` (recorded, not gated) are families; the curriculum holds the
episode time limit and enabled sets; `EffectiveRunConfig` and the execution hash are deleted and the world
identity derives from every resume-gating family hash. Recording recovery uses only admitted roots.
Brain slots are merged: a brain declares `encoder` (flat_mlp | token_set), `memory` (none | lstm) and
`head` (q | dueling_q), and rules that keyed on the old architecture type key on a slot (replay kind on memory;
token identity, observation contract and transfer on the encoder). All eight combinations train, save and
resume. Separate later packages: drive lowering under UAC, and one artifact per pack (#19, since done).
Compiler step 4 is merged: affordance, item and effect lifecycle commands and spawn predicates are checked
and lowered by the compiler; the artifact carries checked trees (origins pack-relative) and load re-checks each
declaration and binds every tree to exactly one site before lowering; runtime modules compile nothing. Drive still
compiles at runtime until UAC. Open: load still trusts some derived products (findings, save/resume table).
Strata 1 is merged. Each spatial level declares an `arena` (per-axis extent and boundary; aspatial refuses one).
The pack `stratum` keeps the kind of space. The substrate is built per level, and `arena_hash` gates resume.
Recordings carry their arena (format 4), and replay and export use it. Aspatial refuses partial vision. Inert
substrate surface is deleted. Open from it: the video renderer hardcodes meter names (findings).
Compiler step 5 is merged. Every family hash is derived from the resolved declaration, and fields marked
non-identity are excluded. On load, the artifact rebuilds every family hash, derived runtime product and metadata
field, and refuses a stored value that disagrees. The clock period travels as its authored `period_of` reference.
Equal-priority writes and rules tie-break by declaration order, never by telemetry label. Resume is gated by family
role (GATES_RESUME / RECORDED), pinned by a test. Compiled schema 1.67.
Strata 2 is merged. Affordance layouts are world-local; layout and spawn are counter draws keyed on the run seed,
world ID and that world's episode sequence. Checkpoint format 28 omits the layout and re-derives it on restore. The
live viewer and each recording show one world's map.
Strata 3a is merged: each spatial level's `arena` owns placement (one random or fixed entry per enabled affordance)
and spawn; `affordances.deployment` and `curriculum.randomize_affordances` are deleted, with behaviour bit-identical.
Strata 3b is merged: arenas declare zones, mixed fixed/random placement, spawn (fixed, or random in a zone with
declared avoidance) and `resample: every_episode | never`; capacity is checked per zone at compile.
Strata 3c is merged: grid arenas declare walls (`blocked`, or a rank-2 `map` with a legend), enforced by the action
mask and the executor. Placement, spawn and items never land on a wall. Reachability is refused at compile over the
level's enabled moves, both ways. The observation is unchanged (Stage A). Compiled schema 1.70.
Strata 3d is merged: every substrate states its shape through `describe()`. The viewer, recordings and replay use it
in place of class names, and rank-2 grids draw walls. Replay admits any recording whose description equals the
served one, for every substrate kind. Recording format 5 stores the description, the meter names in compiled order
and positions in the substrate's dtype. Checkpoint format 29 drops the class-name substrate metadata. The ratchet
is 450.
The frontend has vitest coverage of the grid; run it with `cd frontend && npx vitest run` after `npm ci`.
Open Mediums from the 3d review are recorded in `docs/remediation/bac/findings.md`.
L0_0 and L0_5 now ship real content: the low-energy-delirium pair (a 3x3 grid with SLEEP and an energy x health
reward and no suppression, against a 7x7 grid with four affordances and a constant base with energy_crisis). The
behavioural contrast is authored and unmeasured; the lean learning check (#8) owns it. The fingerprint baseline
for future parity checks is `hamlet-bac-salvage/parity/tip-l0-fingerprints.json` (59 levels).
Next: the UAC general language.

Rule from these merges: a commit that changes a persisted shape moves that shape's version
constant in the same commit, and tests pin versions through the constant.

**Deferred owner rulings: not to be implemented until the owner confirms.**
- Meters become VFS variables. **Superseded in part (owner-approved redesign, 2026-12-05):** the meter
  token type stays, fed by variables; only its lethal lanes go (§3, 2026-12-07). The cascade DTOs and
  the `bar.` spelling are settled in the meters package.
- Bounds and breach policy.
- The nine-field variable declaration redesign.

Sources: `design-review-vfs.md`, `design-review-compiler.md`.

### Commits on the branch since `main` (`11c74398`)

| SHA | Content |
|---|---|
| `b4bd60a0` | Compiler WP6/7: CLI never tracebacks; cache keyed on pack path and compiler source; residue deleted |
| `e7113e15` | WP10: expression identity; `variables_hash` checkpoint-gated |
| `46ca2372` | Token-spec refusals located; identity rule only where the encoder is blind |
| `67b6dc5e` | WP12: writes and rules shape-proved; writes to expression-owned variables refuse |
| `58e0a475` | WP9: every clock agrees; reset evaluates expressions; one spawn-predicate resolver |
| `4906e23a` | WP11: item-state rows share the item token's visibility mask |
| `9afa4184` | WP16: persistent-lifetime VFS state survives resume (checkpoint format 7) |
| `c76c1bed` | WP15: pair, message and agent_private deleted (S1) |
| `2a7ead8d` | CLAUDE.md corrections (owner-authorized) |
| `cfee624c` | WP13: `global` is per world |
| `de821e29` | Items are per world |
| `f045ffcb` | CI: no-defaults ratchet |
| `381cfb07` | Every effect lives in one world |
| `d3de07e8` | Affordance state, references and reductions are world-local |
| `76a3060e` | WP14 history operators, S4 same-tick expressions, S8 derived rule reads, dead features deleted |
| `ca2eeab5` | WP17 S5: one spelling per reference, one resolver for every consumer |
| `2e0d1622` | Reserved engine names, per-profile item state, compile-time refusals for runtime crashes |
| `dcf09db1` | Architecture docs match the one-spelling grammar, Cut B and the token cut |
| `559dd0f9` | Typed switch cases, located item-profile refusal, `self`/`target` reserved |
| `39825727` | Re-review repairs R1 and R2 (see §5) |

At `39825727`:
- the full suite gives `5415 passed, 17 skipped`;
- `COMPILED_SCHEMA_VERSION` is 1.40;
- `CHECKPOINT_FORMAT_VERSION` is 8;
- the no-defaults ratchet is at 618 (653 at the start of the sprint).

CI runs on every `land/*` PR to `main` (the first, #61, merged 2026-12-07 with every row green). The
working branch itself is never pushed.

---

## 3. Owner rulings and standing rules (binding)

**Rulings made in this sprint**
- **S1 (2026-10-25): the batch is N independent single-agent worlds.**
  - `global` is per world, shape `[num_worlds]`.
  - The item arena is flat `[N*C, V]`, with row = `w*C + slot`.
  - Effect stores and RNG are per world. Affordance storage is `[N, A, ...]`. `agent_ref` and
    `item_ref` are world-local.
  - The `pair`, `message`, `group`, `zone` and `agent_private` scopes are deleted until
    agents-per-world is declarable.
  - The check: a world-0 differential. Two runs differ only in world 0's actions, and worlds
    1..N-1 must stay bitwise identical.
- **One spelling per reference (WP17).**
  - `x` is a registry variable, read in this world by its declared scope.
  - `bar.m` is a meter, including as a write target.
  - `item.x` is the bound item's state.
  - Engine names are `tick` (everywhere, read-only), `agent_id` (in writes and rules,
    read-only), and `intensity`/`elapsed_ticks`/`duration_remaining` (in effects only).
  - These are reserved, together with `self`, `target` and the expression keywords.
  - Every other spelling refuses at compile, naming the one to use.
- **The token identity rule is brain-gated (S3).** Two entities identical in every declared
  parameter are refused only for `token_set`/`recurrent` brains.
- **Hash movement is free.** No checkpoints exist; note moved hashes in the commit message.
- **Token schema, terminal tooling and vision (owner, 2026-12-07).**
  - **The meter token's lethal lanes are deleted** when meters become variables, the last UAC package.
    Terminals are then the only fact about how an episode ends, and observations carry no lethality hint.
    This moves `token_type_schema_hash`. Superseded 2026-12-10: the owner lifted the hash gate; moving it
    is a design decision recorded in the commit with before/after values and the reason, and transfer
    still checks schema compatibility at load.
  - **A wall/structure token type** was deferred to be decided with the lethal lanes; decided 2026-12-08: a
    `structure` token arrives in the same single hash move (below).
  - **No Textual inspector yet.** `python -m townlet.universe check` comes first, in the inert-surface
    package: it steps random legal actions and reports actions that never change state and terminals
    that never fire. Revisit the inspector after #19.
  - **`docs/vision.md` edits:** changes of meaning (commitments, anti-goals, direction, audience) go to the
    owner as one diff. Wording, naming and stale-fact corrections that keep its meaning go straight in and are
    reported ("power of the pen", owner, 2026-12-07).

- **Responsibilities and the meters frame (owner, 2026-12-07).**
  - **Ours (engine and compiler):**
    - general machinery that turns any well-formed design into a correct, reproducible, trainable RL
      problem;
    - every declaration means one thing and runs exactly that way;
    - observation and action space compiled with no plumbing, through a fixed, transferable token schema;
    - sound ML;
    - honest diagnostics: refuse only what mechanically cannot work, and `check` reports what looks wrong;
    - zero domain knowledge.
  - **The designer's:** what the world is:
    - variables, names, bounds and labels (used responsibly);
    - what changes them and when;
    - actions, affordances, terminals and rewards;
    - what the agent sees;
    - the brain and learner;
    - presentation.
  - **The bridge:**
    - UAC is the designer's world language, which the compiler lowers into one artifact.
    - VFS is the typed boundary between world and brain: declared state, access and exposure, compiled
      transitions, and exposed state becoming tokens.
    - BAC is the designer's brain and learner, compiled against the world's contract.
  - **No engine dynamics concepts.** "The engine shouldn't have code called `tick_drain`; it should allow the
    user to define a VFS effect called `tick_drain` that drains x every tick." Meters of all kinds are
    variables. Reference packs' needs never justify engine schema.
  - **Designers' needs are ours to name.** A design may call out general, domain-free additions that
    designers need or that add large value (for example waveform and maths functions).
- **Meters as variables (owner, 2026-12-08).**
  - The `meter` token type folds into `variable_element` (this reverses "the meter token type stays"); a
    `structure` token is added; opening hours fold into `available_when`; `encoder.slot_identity` becomes
    required and lands before the hash move. `learned` binds a static slot's embedding before pooling; it
    is refused on a linear row encoder under `mean`, which has no point to bind it (that brain cannot tie
    any value to its entity even under `none`: measured). Dynamic types (effects, items, agents) get no
    slot embedding, so declared twins among them stay refused under `learned`.
  - The affordance token's compiler summary of its commands is cut: the token carries declared lanes only.
    "What might have otherwise been a sensible default actually strips the user of an option." Anything the
    engine decides on its own about what the agent is told is a hidden default: make it declarable, or delete
    it. Conveniences may come later as helpers that expand into ordinary declarations, never special tokens.
  - Affordance-scope variables become exposable in this package, so a designer can tell the agent what each
    affordance yields. A binding of such a fact that transfers across universes is a recorded gap, not this
    package; here a `token_set` brain binds it per universe through `slot_identity: learned`.
  - **Approved payload and hash.** `token_type_schema_hash` moves once, from
    `de093a6e9f59924ee54c01c150a9c4e7781a06d57f4c603380dcf3ab2062b022` to
    `1bfd0b775e0034eb1d8ba2b1442118f7fff52d6b53fe5d4e05b33440eb967709` (encoding `token-2.0`; types `self`,
    `affordance`, `agent`, `item`, `effect`, `variable_element`, `structure`). The hash move passes only on
    compiled equality with that payload. Since 2026-12-10 this pin is the lane's acceptance test, not an
    owner gate: a better payload is a design decision, recorded with before/after values and the reason.
- **Approval (owner, 2026-12-07).** Two cases need no approval:
  1. no new meaning and no new risk;
  2. correction of a bug or mistruth, where the risk is limited to the correction itself.

  Case 2 overrides case 1, except where issuing corrections before the extent of a problem is known would
  damage credibility.
- **Dependencies (owner, 2026-12-07):** Python stays 3.14 unless a 3.15 feature is compelling; everything else
  tracks latest stable. tui-sdk.dev was evaluated and not adopted.

- **Standing policies (owner, 2026-12-07).** Decide these without asking:
  - **vision.md may state direction, but anything it states as current fact must be true.** Status lives
    in README and STATUS.
  - **The author declares what success means, never the engine.** Survival is example content.
    Annealing, curriculum and any "did it work" signal read declared terminal outcomes, not episode length.
  - **Correctness outranks parity.** Parity checks catch moves nobody intended; they never freeze a defect.
    "Preserve interesting failures" covers what agents learn, not engine arithmetic.
  - **Design authority covers growing VFS** (for example, an integer variable type) when it serves the general
    language.
  - **Merging to `main` is at the agent's discretion**, still behind every CI row green at the tip and the
    README re-verification (PDR-0101). A landing is one commit on `origin/main` whose tree equals the
    integration tip, opened as a `land/*` PR; the working branch's history is never pushed. `main`'s ruleset
    requires the `lint` and `unit` rows, so a landing always waits for CI.
  - **A full suite passed locally on the exact tree is the Tests gate for merges into integration**; don't
    wait for CI's Tests row there. Run it in a git worktree, never an archive export. Before a landing the
    README quickstart is re-run on the landing tree: in full on CUDA, and as a short check on CPU (about 20
    episodes, then resume and serve). A full QA certification on both devices comes at the end of the
    remediation (owner, 2026-12-07).
  - **Implementation and review lanes are Opus subagents** (owner, 2026-12-07: the Codex budget is spent);
    design and risky review stay on the strongest model.
  - **Python 3.14 is the floor**, with the latest locked dependencies. Fold open Dependabot updates into the
    next landing rather than merging them one by one.
  - Before surfacing a question, check STATUS §3, the approved 2026-12-05 design reports and the rulings above.
    Survival-pack content choices are tactical: pick whichever better demonstrates the authoring surface.

**Standing rules (CLAUDE.md)**
- **Zero backwards compatibility.** Delete; never dual-path. Old configs fail loudly.
- **No-defaults.** `extra="forbid"`, everything explicit. The ratchet
  (`scripts/no_defaults_lint.py --ratchet .defaults-ratchet`) fails if the whitelisted count
  rises *or falls* without the file being lowered. Lower `.defaults-ratchet` whenever the count
  drops.
- **Never branch on a variable's name (PDR-0045).**
- **Work only in `src/townlet/`.**
- **Merging.** Run `gh pr merge <n> --merge` as a plain command, never in a `;`/`&&` compound.
  Autonomous merge to `main` is allowed under PDR-0101 once every CI row at the tip is green and
  the README is re-verified. Tags, releases and `gh pr close` escalate to the owner.
- **`git stash` is hard-blocked by an operator hook,** even inside a compound or as
  `git stash list`.
- **Check `git status --short` before committing.** The index is shared with any parallel agent.
- **Commit attribution:** `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
  PR bodies end with `🤖 Generated with [Claude Code](https://claude.com/claude-code)`.

---

## 4. Working method

### 4.1 Coordinator and packages (lean, revised 2026-12-07)
- One coordinator session plans, gates, commits and merges. Codex lanes implement (`gpt-6.2-sol`);
  reviews are independent of the implementer.
- **Design pass only where the approved 2026-12-05 reports leave a real design question.**
  Otherwise the package goes straight from the reports to a brief.
- **Review is proportional.** Every package gets one independent review. Use a stronger reviewer for
  risky areas: resume, RNG, checkpoint and replay formats, and S1. A fix round gets a review scoped
  to the fix diff only. A refusal-only fix that the coordinator has mutation-checked needs none.
- **Packages that touch disjoint files may run in parallel** (the briefs name file ownership).
  They merge one at a time; a later merge reruns the gate on the combined tree.
- **Validation is ordinary professional engineering.** The test suite can be as rigorous as it needs to be;
  nothing is hoarded around it (no evidence trees, kept logs or provenance records). Per merge: CI green, a
  review sized to the risk, and a small smoke. Run deep probes only when a change targets that property.
- **Every defect a review finds routes to a fix round** before the next package builds on it.

### 4.2 Severity bar
- **P1:** wrong behaviour, a crash or silent corruption reachable from an authored pack, or a
  broken determinism or isolation contract.
- **P2:**
  - a claimed contract that doesn't hold;
  - a compile that accepts what the runtime can't serve (a crash at step);
  - a missing refusal;
  - a no-defaults or name-branch violation;
  - an unlocated error.
- **P3:** nits, doc drift, dead code, perf. Logged, never blocking.

### 4.3 The gate

Statics and the owning suites run before every commit. The full suite runs **once per merge**,
on the merged tree. A lane's own full suite counts if nothing else lands before the merge. Don't
rerun it for the three viewer socket tests: run those alone.

```bash
CUDA_VISIBLE_DEVICES= uv run pytest tests -q --no-cov -p no:cacheprovider -n auto --dist worksteal   # under 10 minutes even on 4 workers
uv run ruff check .
uv run black --check src tests scripts
uv run mypy src/townlet
uv run python scripts/no_defaults_lint.py src/townlet/ --whitelist .defaults-whitelist.txt --ratchet .defaults-ratchet
uv run python scripts/validate_compiler_cli.py
uv run python scripts/gen_expression_functions_doc.py --check
```

The full suite hides the GPU, and CI has none, so the CUDA paths run in a separate command once per
merge on a CUDA machine. It covers every CUDA-gated test, the curiosity suites and real training on CUDA
(`test_cuda_training`):

```bash
uv run pytest -q --no-cov -p no:cacheprovider -n 2 tests/test_townlet/integration/test_cuda_training.py \
  tests/test_townlet/unit/exploration $(grep -rl "cuda.is_available" tests --include='test_*.py') \
  tests/test_townlet/regressions/bac/test_pw_*.py
```

Invariants checked alongside the gate:
- **Every compilable shipped level shares one `token_type_schema_hash`** (today prefix `de093a6e9f59924e`).
  It identifies the transfer contract; the property is cross-level equality, not the value. A change that
  moves it records before/after values and the reason in its commit (owner, 2026-12-10, gate lifted).

---

## 5. The current section: VFS + compiler to green

### 5.1 How the re-review works
- Three fresh reviewers, one per lens, review a fixed SHA against the bar in
  `rereview-2026-10-31/BRIEF.md`:
  - `vfs_runtime` (step-time correctness and isolation);
  - `compiler` (stages, hashes, cache, artifact, CLI; owns the full gate);
  - `authoring` (docs vs DTOs vs behaviour; 15 designer mechanics; principle violations).
- Each lens classifies every known item and closes out the original 2026-10-24 findings.
- **Green means:** no P1, no P2, and no gap in VFS or compiler scope that makes a reasonable
  mechanic unauthorable without Python.

### 5.2 First pass at `559dd0f9`: all three lenses NOT GREEN
The contracts held in every lens:
- world isolation (differential over 33/33 compilable levels; RNG never diverged);
- same-seed determinism;
- cache round-trip (a 40-step run bitwise equal from a fresh and a cached artifact);
- the access policy on every write path;
- reset ordering;
- dying-agent freezing;
- persistent save/restore.

Almost all of the original review's VFS and compiler findings are closed (closure tables are in
each lens's `REVIEW.md`).

The blocking findings, and where they went:

| Lens:id | Severity | Finding | Fix |
|---|---|---|---|
| authoring:A1 | P1 | A transition rule on a meter compiled and crashed at step | **R2:** implemented through the existing bars commit path |
| runtime:N1 | P2 | bool/ref item state read through the float32 arena; `not item.flag` crashed | **R2** |
| runtime:N2 | P2 | A vector target written with a per-row expression crashed (actions) or broadcast (rules) | **R2:** constant-only in both |
| runtime:N3 | P2 | `clamp` on a ref or bool target corrupted it | **R2:** refused |
| compiler:N1 | P2 | Compile accepted packs that env construction refused (action name, item arena, positions, deployment) | **R1** |
| compiler:N2 | P2 | Substrate rank refusals were a bare ValueError | **R1:** in the DTOs |
| compiler:N3 | P2 | A custom action named like a substrate action was silently dropped | **R1:** refused |
| compiler:N4 | P2 | Infinite continuous bounds gave NaN positions | **R1** |
| compiler:N5 | P2 | Effects and `items_appearance` were outside checkpoint identity | **R1:** `effects_hash`, `items_appearance_hash` |
| compiler:N6 | P2 | `true`/`false` and non-identifiers were declarable as ids | **R1:** identifier grammar from the parser |
| authoring:A4 | P2 | `time_in_window` hardcodes a 24-tick day | **R1:** refuse opening hours when period ≠ 24 (minimal; full design in §7) |
| authoring:A2 | P2 gap | No random draw can reach VFS state | **R3 (in flight)** |
| authoring:A3 | P2 gap | Spatial and vector functions refused in variable expressions ("distance to nearest food" unauthorable) | **R3 (in flight)** |
| authoring:A5 | P2 gap | An affordance closed by a variable | **moved to UaC** (§7.1) |
| authoring:A6 | P2 gap | An action masked unless a condition holds | **moved to UaC** (§7.1) |

R1 and R2 also closed P3s: located diagnostics, dotfile discovery, sorted evaluation marks,
error codes, and doc examples made loadable. The authoring lens's doc-example test now
**steps** every example in a real pack. Before, it compiled against a mock, which is how four
doc examples shipped as crashes.

### 5.3 State of the remaining steps

| Step | State at the time of writing |
|---|---|
| R1 + R2 committed (`39825727`) | ✅ full suite green |
| **Verifier of `39825727`** | ✅ done; record in `rereview-2026-10-31/verify_R12/RESULTS.md`. 4 defects, **repaired in R4** |
| **R3 expressions** (`636192e0`) | ✅ full suite green on exactly that tree (`5438 passed`) |

**R1+R2 verifier defects (repaired in R4; kept here for the record):**
- **D1, P1: keyword prefixes misparse.** The parser matches `not`, `true` and `false` with
  `Literal`, not `Keyword` (`world/expression/parser.py:61-62`, plus the unary `not`).
  - Effect: an id `notable` parses as `not able` and silently reads the wrong value, and
    `true_count` is accepted and then fails at first use.
  - Fix: use `Keyword` for those tokens. Don't refuse keyword prefixes in `is_identifier`, since
    `order` is legal.
- **D2, P2: placement silently falls back to declared positions.**
  `vectorized_env.py:1630-1650` switches randomization off and uses declared positions when
  affordances + `num_agents` exceed capacity. It counts every world's agent on one grid, a
  pre-S1 assumption.
  - Effect: off-grid positions are used, and shipped `static_epistemic_access` crashes at
    `num_agents=61`.
  - Fix: delete the fallback, and check capacity at compile as affordances + 1 agent per world.
    R1's randomize-conditional position check is then correct.
- **D3, P2: a meter rule can leave a meter out of bounds.** A meter rule before
  `clamp_and_validate` leaves an out-of-bounds meter for the rest of the tick, and cascades
  read it raw.
  - Fix: clamp `bar.` rule targets to the meter's declared bounds at commit, as depletion and
    cascades do.
- **D4, P2: one substrate refusal is still unlocated.** `interaction_radius` larger than the
  bounds raises a bare ValueError from `substrate/continuous.py:79` (and `continuousnd.py:99`),
  via stage 3's `SubstrateFactory.build`.
  - Fix: move it into the stratum DTO validator.
- **P3s:**
  - the stratum DTO says ranks 4–100, but the token spec caps at `MAX_POSITION_RANK=8`;
  - `DAC-REF-001` and `CLOCK_REFERENCE` locations moved one line up;
  - `effects_hash` moves when a fragment moves to an earlier-sorting file, and on `1.0` vs `1`;
  - `checkpoint_utils.py:473-476` docstring counts are stale;
  - action writes commit before rules within a phase, which is undocumented;
  - leftover doc nits: `variables.md:370`, `expressions.md:585/785/980`, VFS.md illustrative
    names.

**R3 verifier defects (repaired in R4):**
- **V1, P1:** a draw on an affordance-scope target filled `[W]` and broadcast along the affordance axis
  (cross-world leak at N == A, crash otherwise).
- **V2, P2:** compile-time constant folding evaluated draws from torch's global generator.
- **V3, P2:** draw order followed declaration order, so moving a declaration or adding an
  unrelated random variable re-rolled every draw.
- **V4–V6, P2:** three things compiled and crashed at reset: `gather` over a `tensor1d` static
  with an initializer mode, vector `==` into a bool, and a position function naming an unknown
  affordance.

**R4 design calls (the owner endorsed the placement and undeployed-affordance calls on 2026-10-31):**
- **Counter-based randomness** (`vfs/random_draws.py`). Each value is splitmix64(seed, episode,
  tick, site, world, element), vectorised, keyed on a stable draw-site identity
  (`var:<id>`, `rule:<id>:<write>`, `action:<name>:<write>`).
  - There is no generator state: checkpoints carry `vfs_random_state = {seed, episode}`, and
    `CHECKPOINT_FORMAT_VERSION` is 9.
  - The effects and items generators capture the seed at construction but are still stateful
    and not checkpointed (§7.4).
- **Placement is per world (S1).** The capacity check is affordances + 1 per world, at compile
  (`GRID_CAPACITY_EXCEEDED`). Strata 2 stores positions as `[N, A, rank]` in compiled slot order
  with a shared deployment mask. Randomized placement and spawn draw from the run seed,
  world ID and that world's episode sequence. There is no batch layout draw.
- **Undeployed affordances refuse in position functions.** A position function naming an
  affordance that some level of the pack does not deploy refuses at compile
  (`EXPRESSION-AFFORDANCE-UNDEPLOYED`).
  - This is stricter than the old documented "infinity".
  - It bites a curriculum whose early levels deploy fewer affordances than a pack-scope variable
    names. Revisit in UaC if that pattern is wanted.
- **One canonical form for the effects hash.** `effects_hash` sorts definitions by id, and
  `1` vs `1.0` still moves it, as in every other canonical-AST hash, because the type checker
  distinguishes them.

| Step | State at the time of writing |
|---|---|
| R3 verifier | ✅ done; record in `rereview-2026-10-31/verify_R3/RESULTS.md`. 1 P1 and 5 P2s, **repaired in R4** (below) |
| **R4 repair** (D1–D4, aspatial position functions, V1–V6, P3s) | ✅ `f3a6d115` |
| R4 verifier | ✅ **no P1, no P2**; all eight areas hold, including resume through a real `DemoRunner.run()` and statistical checks of the counter-based draws. Record: `rereview-2026-10-31/verify_R4/RESULTS.md` |
| **Green call** at `f3a6d115` | ✅ runtime lens **GREEN**; authoring lens **GREEN** after A9; compiler lens NOT GREEN on R1/R2 only. Records: `rereview-2026-10-31/<lens>/RERUN.md` |
| Final fixes, then **GREEN** | ✅ in the green commit (below) |

**The final fixes (green commit):**
- **A9 (authoring, P2):** `if (c) then …` refused, because `if (` parsed as a call to a function
  named `if`. The parser's identifier rule now excludes every keyword.
- **R1 (compiler, P2):** an empty `experiment_name` compiled and failed at env construction; it
  now has `min_length=1`.
- **R2 (compiler, P2):** continuous bounds beyond float32 range compiled and overflowed on step
  1. Each bound and the span must fit in float32 (`FLOAT32_MAX` in `config/stratum_config.py`).
- **PDR-0045 (found by the CLAUDE.md audit):** `compilers/actions.py` labelled WAIT passive
  because of its name. The label now comes from the declaration: no writes and no source
  affordance means passive. Nothing at runtime reads the label.

**Verdict: VFS and the universe compiler are green.** No P1 or P2 remains in either, and no
mechanic in VFS or compiler scope is unauthorable without Python.

R3 covers:
- `uniform`/`normal_dist` admitted in variable expressions, rules and writes, with one draw per
  row from each world's own generator;
- function output shapes derived from `FUNCTION_SPECS` instead of the hand list in
  `vfs/profiles.py`, so spatial and vector functions work in variable expressions;
- a defined value for spatial expressions at the reset instant (reset evaluates profiles before
  spawn; WP9);
- `elapsed_ticks()` deleted;
- refusal messages that name the fix.

**If you resume and R3 is not on the branch,** the session ended before it was committed. Its
brief is reproduced in §5.4; re-run it from `39825727`.

Then phase 3: open the PR, read every CI row at the tip, re-verify the README, and merge with
the plain `gh pr merge <n> --merge`.

### 5.4 R3 brief (reproduced in case it must be re-run)

**A2: random draws in VFS**
- Admit `uniform` and `normal_dist` in global and agent profile expressions, transition rules
  and action writes.
- Each draw is one independent value per row of the expression's shape.
- Draws must come from each world's own generator; never `torch.rand` or the global generator.
- Tests:
  - a world-0 differential (N≥4, 64 steps, random global plus random agent expression plus a
    rule writing a random value);
  - same-seed A/A bitwise identity;
  - whether per-world RNG state is checkpointed.

**A3: shapes from the registry**
- Replace the hand allow-list in `vfs/profiles.py` (`pointwise`) with a declared shape rule on
  each `FUNCTION_SPECS` entry.
- Admit spatial and vector functions wherever the consumer's `ReadContext` serves positions.
- Make the first observation after reset carry the correct `distance_to_affordance`.
- Delete `elapsed_ticks()`.
- Make the shape refusals name the fix.

**Acceptance**
- An exposed "distance to nearest food" variable is correct from the first observation.
- Per-world random weather is authorable and reproducible per seed.
- Re-run `rereview-2026-10-31/authoring/probes/f_matrix.py` and report the delta.

---

## 6. Designer-mechanics scorecard (the product number)

The authoring lens tried 15 mechanics in YAML only, at `559dd0f9` and again at `f3a6d115`:

| Mechanic | At `559dd0f9` | At green (`f3a6d115`, measured) |
|---|---|---|
| Ticks since the agent last ate | works | works |
| Resource regenerates toward a cap | works | works |
| Reward on a rising edge | works | works |
| Variable persists across episodes | works | works |
| Private variable drives a reward | works | works |
| Moving average of a meter, exposed | works | works |
| Item state decays while held | awkward (through effects) | awkward |
| Per-world weather every K ticks | awkward (deterministic) / gap (random) | works (per world, per seed) |
| Hunger decays faster at night | gap (A1) | works |
| Terminal condition on a variable | gap (A1) | **Closed in UAC terminals.** A level can declare a boolean predicate over a raw meter or a variable. |
| Distance to nearest food, observed | gap (A3) | works (correct from the first observation) |
| Opening hours on a declared non-24 clock | gap (wrong silently) | refused at compile; full fix in §7.2 |
| Cooldown on an action | awkward / gap (no mask) | awkward; the mask half is UaC (A6) |
| Action masked unless a condition | gap | UaC (A6) |
| Affordance closed by a variable | gap | UaC (A5) |

At green: 9 work directly, 3 work awkwardly, 1 is refused by design, and 2 are UaC items. At
`559dd0f9`, 6 worked directly.

---

## 7. Open items register

Items still open at green, grouped by the phase that owns them. "Owner" marks a decision
only the owner can make.

### 7.1 UaC phase (phase 5): first items
- **A5: an affordance closed by a variable.**
  - Add a declared field on the affordance DTO (e.g. `available_when: <bool expression>`),
    lowering to the existing VTC affordance-gate rules.
  - Context: the old runtime store `affordance.<NAME>.available` and its `affordance_overrides`
    plumbing were deleted at `2e0d1622` because no authored spelling reached them. This is a
    capability gap, not a cleanup.
- **A6: an action masked unless a condition holds.**
  - Add a declared predicate on `CustomActionConfig`, lowering to the existing
    `compute_action_legality_masks` phase. A cooldown needs this.
  - Moving A5 and A6 here was a coordinator call, reversible by the owner.
- **Placement has one home (Strata 3a).** Each spatial level's `arena` declares `placement`
  (one `random` or `fixed` entry per enabled affordance) and `spawn`. `affordances.deployment` and
  `curriculum.randomize_affordances` are deleted; the fixed positions that randomising levels carried
  were inert and are gone, and every declared `fixed` position is checked at compile. Strata 3b adds
  zones, mixed placement and `resample: never`.
- **Items, carried state:**
  - a carried EXCLUSIVE item has no item token and no state row;
  - a shared carried item reports its ground position, not its holder's;
  - items never spawn on continuous substrates.
- **DAC role fields** (`money_bar`, etc.) don't go through the one-spelling resolver. Decide
  whether they should.
- **Hidden defaults reachable from YAML behind blanket waivers.**
  - `config/drive_as_code.py:573-610`: e.g. a drive without `composition:` silently gets
    `normalize: false`.
  - `config/items_config.py:266-362`: spawn schedule and placement defaults.

### 7.2 Strata phase (phase 6)
- **Opening hours on a declared clock period (A4, full fix).**
  - Proposed design: an hour is 1/24 of the declared day, `hour = floor(tick_in_day * 24 /
    period)`. [Superseded: hours fold into `available_when` in the affordances package, and the hours lanes are deleted.]
  - Sibling 24-tick sites: `universe/dto/token_spec.py:390`,
    `effects/affordance_identity.py:162-184`, `config/affordances_v2_config.py:44`.
  - R1 refuses period ≠ 24 until then.
- No `docs/config-schemas/` page states the substrate rank rules now in the stratum DTOs.

### 7.3 Effects phase (phase 7)
- **Identical effects alias:** effects with identical payloads but different writes alias under
  every brain. Depends on "declared dynamics in the descriptor" (`design-review-vfs.md`,
  change 3).
- **Budget 0:** an effect scope with budget 0 silently refuses every spawn. Candidate for a
  compile refusal.
- **Unbounded capacity:** `max_active_effects` has no upper bound (1e6 takes 21 s and 3.9 GB at
  compile).
- **Structural defaults** remain in `config/effects_config.py:119-159` (original C12).
- **Unreachable lanes:** `affordance_identity` self/all lanes are always zero; cutting them is a
  token-schema change.

### 7.4 Training-loop phase (phase 4)
- The torch global RNG is not checkpointed: spawn positions, affordance randomization,
  `random_*` initializers and epsilon-greedy. "Exact checkpoint resume" is therefore not
  literally true. Check this against what R3 finds for per-world RNG.

- After R4, VFS draws are counter-based and resume from `{seed, episode}`. Still stateful
  and not checkpointed: the effects and items generators, `random_*` initializers and spawn
  positions (the last two also draw from the global stream, so their values depend on N).
- Bar writes made by `effects.tick` are not clamped at commit (R4's D3 clamp covers VTC action
  writes and rules only). Effects phase, or here.

### 7.5 P3 backlog (non-blocking)

**Found at the green call (the P3 sweep after green takes the cheap ones):**
- The `EXPRESSION-AFFORDANCE-UNDEPLOYED` check ignores declaration scope. A level-scoped
  interaction is refused when some *other* level doesn't deploy the affordance
  (`semantics.py:282`).
- The stage-3 static-facts pass parses every string leaf, descriptions included, so a
  description reading `distance_to_affordance("NOPE")` is refused (`semantics.py:241`).
- Expression-produced vector widths and computed `gather` indices are checked only at reset
  (documented at `expressions.md:484`).
- `uniform(5.0, 2.0)` and `normal_dist(0, -2)` are admitted.
- DemoRunner saves its final checkpoint after `current_episode += 1`, so a resume skips one
  runner episode index (the draw counter stays consistent).
- Continuous affordance positions are `list[list[int]]`
  (`affordances_v2_config.py:81`), so a fractional position is refused (UaC).
- A negative `max_active_effects` is refused at `effects.yaml:1`, not at the budget's own line.
- `max_active_effects` has no upper bound (compiler N7).
- Provenance ignores pyyaml/msgpack/numpy versions.
- From the CLAUDE.md audit:
  - `substrate/base.py:143-162` docstring claims INTERACT is at `[-2]` and WAIT at `[-1]`
    (false; WAIT is custom). STRATA.md §5 and the enabled_actions.md banner repeat it.
  - Two DAC shaping classes share `type: vfs_variable` (`drive_as_code.py:362`, `:536`).
  - `StructuredQNetwork` (`agent/networks.py:478`) has no references.
  - Annealing is declared in both `drive.yaml` and `training.yaml`; only `training.yaml` is read.
  - `enabled_actions.md` says "omit the field to enable the entire vocabulary" (a default).
- The runtime-lens P3s carried from 559dd0f9:
  - N4: references can't be compared to null;
  - N5 (closed in UAC terminals): the late-write phase `evaluate_terminal_conditions`
    was deleted. All rules now commit before profile expression evaluation.
  - N6: exposure composes through expressions (now documented);
  - N7: dead-world expressions shift once, and random ones keep drawing;
  - N9: boolean compositions;
  - the division-by-zero-at-publish doc sentence.

**UAC expression world axis**
- Expressions use explicit world and row axes with declared element ranks at every site.
  Terminal predicates and rewards share the same checker and may use vector or tensor
  subexpressions. Domain violations raise only where the site uses the lane. The
  generated batch-versus-single-world gate includes coincident world, row and element extents.
- Bracket indexing is removed. `gather` and `scatter` address elements within a world.
  Declared integer scalar variables remain the next UAC package.
- Publishers write positive zero to masked lanes. The token schema and layout are unchanged.

**UAC terminals follow-ups**
- Lethal lanes: answered by the §3 ruling (2026-12-07). The meters package deletes the meter token's lethal
  lanes; the token type stays. Until then the flags feed the meter tokens and lower into zero-paying
  failure terminals.
- `survival_time` treats a fast success as an early death. Curriculum and annealing still consume survival,
  not terminal outcome. Decided under §3 "the author declares what success means": they will read declared
  terminal outcomes, in the rewards/#18 work.
- Float32 drift can delay a `<= 0.0` threshold by one tick, including a lowered lethal check. Decided under
  §3 "correctness outranks parity": fix it in the meters package.
- A terminal cannot read `item.x` because it has no bound item. Use an item hook to write an
  agent variable. See [the BAC findings](bac/findings.md#uac-terminals).

**Carried from earlier:**
**Hashing and the artifact**
- Hash false moves:
  - `initial_value: 2` vs `2.0`;
  - `affordances_hash`/`items_hash` hash expression text (respacing moves them), not the
    canonical AST.

  No semantic edit fails to move a hash.
- `CompiledUniverse.from_dict` ignores unknown payload keys.
- Artifacts are not byte-identical across processes (`compiled_at`).

**References and variables**
- References can't be compared to null or `agent_id` (`aref == -1` refuses). A global
  `agent_ref` sentinel works. "Is this claim mine" becomes real once agents-per-world exists.
- `effect_ref`/`affordance_ref` with `lifetime: persistent` are not refused (the same dangling
  shape as `item_ref`, which is refused).
- Bool compositions are boolean algebra (additive = OR, multiplicative = AND).
- `semantic_type` is required but consumed only at exposure and in the hash for hidden
  variables.
- An agent-shaped read into a global target refuses, while global into agent runs world-locally
  (consistent under S1).

**Runtime**
- A dead world's expressions shift once after death, then freeze.
- The WP11 visibility mask is computed twice per tick (cache it on `TokenPublishContext`).

**Diagnostics and dead code**
- The namespace's undeclared-target message is ungrammatical ("targets 'x' names no variable").
- `ActionSpaceBuilder.get_enabled_actions` has zero callers.
- Docstrings in `test_content_hash_checkpoint_guard.py`/`test_meter_bounds_runtime.py` say
  provenance uses `git rev-parse HEAD` (stale).
- The namespace's `_LEGACY_*` table feeds refusal text only (acceptable).

**Moot under S1**
- The expression language has no cross-agent reduction. A global can't aggregate agent
  quantities, but with one agent per world that's moot until agents-per-world exists.

---

## 8. Closed in this sprint (summary)

The detail is in the commit messages and the lens closure tables.
- **Original review, VFS:** phase-graph truth, eager evaluation deleted, shape-proved writes, the
  extents/zone/group/pair/message/agent_private deletions, `vfs_hash` coverage, same-tick
  expressions, typed registry/VTC/effects storage, meter-name collisions.
- **Original review, compiler:** `items_appearance` round-trip, pack hashes stamped and compared,
  CLI tracebacks, the cache fingerprint, located refusals.
- **S1 complete:**
  - per-world globals, items, effects, affordance state and references;
  - per-world RNG;
  - `for_each all_agents` world-local;
  - dead-world freezing on the dying step.

  The world-0 differential holds over every compilable level.
- **WP17:**
  - one spelling, one resolver;
  - interactions and item hooks compile at stage 6 with locations;
  - spawn predicates inline pure expressions;
  - history operators refuse in spawn predicates;
  - one temporal-function list derived from `FUNCTION_SPECS`;
  - profile refusals located at the declaration.
- **The B4 verifier's defects:**
  - the reserved-name clash between compile and runtime;
  - cross-profile `item.x`;
  - writable `tick`;
  - `additive_delta` on references;
  - `delay` on timeless levels;
  - switch case bodies;
  - the unlocated item-profile refusal.
- **Docs:** the architecture docs (`VFS.md`, `UAC.md`, `STRATA.md`, `COMPILER.md`) match the
  grammar, Cut B and the token cut. Every loadable example is validated, and the transition-rule
  examples are stepped by a test.
- **Other:** `velocity_*` name branch deleted; `exclusive` hidden default made required; the
  CLAUDE.md identity rule confirmed by the owner.

---

## 9. Records in the repo

| Path | Content |
|---|---|
| `docs/remediation/README.md` and the per-subsystem plans | The 2026-10-24 gap analysis and work packages for every phase |
| `docs/remediation/design-review-{vfs,compiler}.md` | Design reviews behind the deferred owner rulings |
| `docs/remediation/review-2026-10-24/` | The original review: `REVIEW_SYNTHESIS.md`, `findings_*.md`, `gaps_*.md` |
| `docs/remediation/rereview-2026-10-31/BRIEF.md` | The re-review bar, scope and method |
| `docs/remediation/rereview-2026-10-31/<lens>/REVIEW.md` | Each lens's full record: findings, known-item classification, closure tables |
| `docs/remediation/rereview-2026-10-31/<lens>/probes/*.py` | The lens probes used for the green call |

About the probes:
- They are frozen evidence, excluded from ruff.
- Several hard-code paths from the original session, such as
  `/tmp/claude-1000/.../scratchpad/...` worktree and pack paths. Repoint `ROOT`/worktree
  constants before re-running.
- The `review-2026-10-24/` reproduction scripts cited by the per-subsystem plans were not copied
  (only the findings were). Each plan states its repro inline well enough to rebuild it.
