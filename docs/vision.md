# Vision

This page says what Hamlet is for, who it serves, what it deliberately refuses to be, and what
has been demonstrated so far. It condenses the project's product record as of December 2026; the
full decision history is in git. Hamlet is the project. `townlet` is its Python package, so
commands and code use that name.

## From playing a game to writing one

Hamlet started as a teaching tool: students would learn graduate-level reinforcement learning
by playing something that felt like The Sims. Its purpose has since moved one level up. **The
interesting activity is no longer playing the simulation but authoring it.**

Hamlet is a language for composing machine learning experiments as configuration. The whole universe (variables,
observations, spatial topology, affordances, effects, items, rewards and lessons) is declared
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
| Drive | Extrinsic and shaping terms with a `when` gate and a `value` expression for each step or terminal. Potential shaping pays γ·Φ(s′) − Φ(s). |
| Strata | The kind of space, from worlds with no map to grids with many axes, and each level's arena: extent, walls, zones, placement and spawn. The pack writes the functions that decide how each action moves an agent. |
| BAC (brain as code) | The brain's encoder, memory and value head. The [learner](config-schemas/learner.md) declares the algorithm, optimizer, loss, replay, update schedule, behaviour policy, curiosity bonus and target reward transform. |
| Practice | [Lessons](config-schemas/practice.md) that move one learner forward and back on evidence from its own training, and [which model to keep](config-schemas/candidate.md) |
| Evaluation | Ordered held-out worlds, baseline policies and [declared measures](config-schemas/measures.md) shared with training |

The longer arc has three steps. First, the world is config, written in one general language.
Typed variables, expressions, transition rules, action writes, authored events and stops,
measures of success and rewards written as terms have shipped, and the demonstration world is
written in that language: its meters are bounded variables, its cascades are transition rules
and its deaths are events that stop the world. Second, the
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
  coarse world should be a usable starting point in a higher-fidelity one that exposes the same
  telemetry. They must be able to keep training that brain in their own game, and they own the game plugin. A
  model-export path does not exist yet and is the main gap for this user.
- **The novice author,** someone with a mechanic idea and no RL engineering background. They are
  the standard Hamlet is judged by rather than a current user. Every barrier that needs
  Python is a defect against them.
- **Students and instructors,** now as authors rather than players.
- **Later, three entry paths:** learner, gamer and researcher, each with its own authoring
  grammar and tooling over the same substrate and compiled artifact. None is designed yet.

It is **not** for teams that want a production RL training platform, an agent-serving runtime or
a Gym-compatible environment zoo.

**The long-term ambition** is for Hamlet to become an industry-standard compiler for declarative
machine learning experiments. Until 1.0, when that ambition and the language pull apart, Hamlet
favours expressiveness, authorability and provenance over API stability and wide adoption.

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
- **The judge of success.** The author declares what counts as doing well, through
  [measures](config-schemas/measures.md). Ending a world carries no verdict of its own. Survival
  is example content, not the engine's yardstick.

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
flat observation width ranges from 4 to 474. A shared schema is necessary for a transfer, not
sufficient. Both packs also need a token-set encoder, the same brain declaration, and actions and
rewards that mean the same. The embedding learned for `energy` then goes to the other pack's
`energy`, and traits carry by name. A transfer gives a new learner a starting point. It does not
show that the policy acts well in the new world.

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

- **Several agents in one world.** Each world holds one agent today. Two workers in one world is
  the [next milestone](roadmap.md#two-workers-in-one-world).
- **Brain as code** beyond network and training choices: declared action filters (ordered
  overrides and vetoes) and a decision trace.
- **Model export** for the prototyping modeller.
- **Depth in a second domain.** Worlds without a map or survival needs already run from config
  alone. Still missing is a longer task in another domain, trained over several seeds and judged
  on held-out worlds against baselines and a hand-written policy.
- **The curriculum's lesson, measured.** The [held-out study](experiments/learning-0.2.1.md)
  varied the reward settings in the same L0_0 world. No trained checkpoint in either arm
  encountered a choice below 0.2 energy. Testing the predicted Low Energy Delirium response still
  requires a setting in which the agents reach that state.
- **A measured authoring rate:** a fixed corpus of mechanic ideas, each attempted in config
  only, with `git diff --stat src/townlet/` checked afterwards.
