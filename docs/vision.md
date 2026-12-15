# Vision

This page says what Townlet is for, who it serves, what it deliberately refuses to be, and what
has been demonstrated so far. It condenses the project's product record as of December 2026; the
full decision history is in git.

## From playing a game to writing one

Townlet started as a teaching tool: students would learn graduate-level reinforcement learning
by playing something that felt like The Sims. Its purpose has since moved one level up. **The
interesting activity is no longer playing the simulation but authoring it.**

Townlet is a deep-RL substrate expressed as configuration. The whole universe (variables,
observations, spatial topology, affordances, effects, items, rewards and curriculum) is declared
in YAML, compiled into a frozen, hash-stamped `CompiledUniverse`, and executed on PyTorch tensors
(on a GPU when one is available). Someone with an idea for a game mechanic should be able to
turn it into a running, trainable and reproducible environment by writing config: no environment
subclass, no observation-tensor plumbing, no reward-function code.

Each major subsystem exists to move one category of "you must write Python for this" into "you
can declare this":

| Subsystem | What becomes declarable |
| --- | --- |
| Universe compiler | Discovery, validation and compilation of a whole config pack |
| VFS (variable and feature system) | Typed state, scopes, access policies and observation exposure |
| VTC (transition compiler) | Action writes, transition rules (passive dynamics and how one variable drives another) and terminal conditions |
| Drive | Reward as authored terms: extrinsic and shaping terms (`kind: step` or `terminal`, each a `when` gate and a `value` expression; shaping may also use `kind: potential`, which pays γ·Φ(s′) − Φ(s)) and a weighted intrinsic term (ruled q59 to move to the learner; not built yet) |
| Strata | The kind of space, from aspatial worlds to eight-dimensional grids, and each level's arena: extent, walls, zones, placement and spawn |
| BAC (brain as code) | The brain's encoder, memory and value head, and the learner: algorithm, optimizer, loss, replay, update schedule and behaviour policy |

The longer arc has three steps. First, the world is config, written in one general language.
Typed variables, expressions, transition rules, action writes, authored success and failure
terminals and rewards written as terms have shipped, and the demonstration world is written in
that language: its meters are bounded variables, its cascades are transition rules and its
deaths are failure terminals. Second, the
agent's mind is config too. Today a brain declares its encoder, memory and value head, and a
separate learner declares how it trains. The design is a fixed pipeline (perceive, remember,
evaluate, filter, act) whose overrides and vetoes are an ordered list of declared action filters,
not a free-form execution graph; the filters are not built yet. Finally, world and mind pass
through one compiler into one content-addressed artifact per pack. Since 13 Dec 2026 (#124) a
pack compiles to one hash-stamped artifact that serves every level, each level carrying its own
`brain_hash`.

## The demonstration world

`configs/default_curriculum`, the survival "town", is the first-class demonstration of the
substrate, not its limit. It has to make two claims at once:

1. **Power:** this is an impressive thing you can build.
2. **Generality:** you could equally build anything else.

The two claims pull against each other: a demonstration that impresses because it was
special-cased destroys the second. The demonstration is therefore bound by a **dogfooding rule**:
it must be authored the same way as any user's pack, in config, through the standard compiler,
with no privileged Python path. Anywhere it needs Python that an outside author could not use is
an authorability gap, and the most telling kind.

## Who it serves

- **The researcher-builder** who runs their own experiments on it. Trustworthiness and fast
  iteration come first.
- **The prototyping modeller:** anyone working on game development, simulation or abstract
  models of the real world who wants a trained agent for their own system. They author a
  simplified scenario, train against it, and leave with a model plus an interface contract. The
  contract is the declared variables and actions, not the substrate, so a policy trained on a
  coarse world should drop into a higher-fidelity one that exposes the same telemetry. A
  model-export path does not exist yet and is the main gap for this user.
- **The novice author,** someone with a mechanic idea and no RL engineering background. They are
  the standard the framework is judged by rather than a current user. Every barrier that needs
  Python is a defect against them.
- **Students and instructors,** now as authors rather than players.
- **Later, three entry paths:** learner, gamer and researcher, each with its own authoring
  grammar and tooling over the same substrate and compiled artifact. None is designed yet.

It is **not** for teams that want a production RL training platform, an agent-serving runtime or
a Gym-compatible environment zoo. Townlet favours expressiveness, authorability and provenance
over generality and API stability.

## What it refuses to be

- **Backwards compatible before 1.0.** Old configs and checkpoints fail loudly. A compatibility
  shim is a defect.
- **A carrier of technical debt, including in "experimental" RL code.** Failing gates, accepted
  but inert config, computed but unused outputs and known-wrong docs are all debt. Something that
  has not been built yet is not. An accepted option that nothing consumes is deleted, not
  kept for later.
- **A producer of production-ready agents.** The goal is understanding, not benchmark scores.
- **A bug-fixer of interesting failures.** Reward hacking and pathological emergent strategies
  are preserved and documented as teaching material. This applies to what agents learn, not to
  engine arithmetic: an engine defect is fixed even when the fix changes results.
- **Implicitly defaulted.** Every behavioural parameter is meant to be explicit, because hidden
  defaults make universes irreproducible. The defaults that remain in code are counted and being
  removed.
- **Domain-aware in the runtime.** The engine never branches on what a variable means or is
  called. Domain meaning lives in compiled artifacts.
- **The judge of success.** The author declares what winning and losing mean, through success
  and failure terminals. Survival is example content, not the engine's yardstick.

## What has been demonstrated

**Changing the world's dimensionality is a config edit.** In August 2026 the survival world was
moved onto a six-dimensional grid by changing about six lines of `stratum.yaml` (`grid` to
`gridnd`, `dimension_sizes: [4, 4, 4, 4, 4, 4]`) and no source code. It compiled, reset and
stepped; the movement actions expanded automatically to twelve (`DIM0_NEG` to `DIM5_POS`); and
every meter, affordance, item, effect and reward carried over unchanged. Partial observability on
N-dimensional grids was not supported at the time, so the partially observable levels had to be
switched to full vision. That is supported now, and each level's extent has since moved from
`stratum.yaml` into its own `arena.yaml`, so the same change today also edits each level's arena.
This is one hand-run witness of one axis, not a measured authoring success rate.

**The token observation transfers across worlds.** Observations are typed tokens with a fixed
per-type schema. Measured on 2026-12-07, all 60 compilable shipped levels (2-D and 3-D grids,
N-dimensional grids, continuous and aspatial worlds) share one token type schema hash, while the
flat observation width ranges from 4 to 474. Transfer is a property of the type schema rather
than of a fixed width. What a brain learns about a particular thing travels the same way: learned
slot identity is keyed by the declaration it binds, so the embedding a brain learned for `energy`
carries to any pack that declares `energy`, and roles a designer names as traits carry by name.

**The token regression gate does not discriminate.** A frozen L2 (partial observability)
baseline trained on the old raster observation reached a seed-level IQM of 98.99 mean greedy
survival steps across five seeds. In September 2026, at the same environment-step budget and on
seed 45, all four token architectures cleared the 80% acceptance floor (79.19):

| Architecture | Aggregator | Mean greedy survival | Parameters |
| --- | --- | --- | --- |
| Token feedforward | mean | 98.99 | 62,095 |
| Token feedforward | attention | 99.00 | 128,143 |
| Token recurrent | mean | 97.32 | 194,191 |
| Token recurrent | attention | 99.00 | 260,239 |

This gate cannot tell a learning brain from one that ignores its observation: a policy that only
waits survives exactly 99.00 steps on it, and a uniformly random one 36 (measured in December 2026). So
these cells are no evidence for or against any token brain. Both mean cells also used a linear row
encoder, which sees only per-type sums and cannot tell which token holds which value; the
benchmark's brain templates now use learned slot identity with an interaction MLP. It is not a
multi-seed convergence study of the current default scenarios. That study has not been done, and
the gate has not been re-run since its templates changed.

## Known gaps

- **Brain as code** beyond network and training choices: declared action filters (ordered
  overrides and vetoes) and a decision trace.
- **Model export** for the prototyping modeller.
- **A second, genuinely different world** authored entirely in config, to test the generality
  claim along the domain axis as well as the spatial one.
- **The curriculum's lesson, measured.** L0_0 and L0_5 are now authored as the "Low Energy
  Delirium" pair. The learning check of 13 Dec 2026 trained both, but its agents kept energy
  above the crisis threshold for the whole evaluation, so the predicted contrast had no room to
  appear: it is untested, not refuted (see the README's learning check).
- **Success read from declared measures.** Intrinsic-reward annealing and the curriculum's
  completion metric still judge an agent by how long it survives. Ruling q19: they read a
  measure the experiment declares, and annealing that names no measure is refused at compile
  *(pending for the learner, with [episode measures](config-schemas/measures.md) already
  recorded during training and evaluation)*.
- **Held-out evaluation.** Each experiment is to declare one held-out world set, disjoint from
  training, that scores every run in it (q56) *(not built yet: evaluation reuses the training
  roster)*.
- **A measured authoring rate:** a fixed corpus of mechanic ideas, each attempted in config
  only, with `git diff --stat src/townlet/` checked afterwards.
