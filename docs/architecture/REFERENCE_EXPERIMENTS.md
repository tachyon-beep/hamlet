# Reference experiments

This page says which example experiments run today, what each one shows and
does not show, and what remains.

## What can I run?

q22 uses small experiments
to ask whether authors can build, run and compare worlds without code.
Start from the [reference packs](../../configs/reference/README.md) or
the drafts linked here.

| Experiment | Available now | What it establishes and what remains |
| --- | --- | --- |
| [Zyjkl](../../configs/reference/zyjkl/) | One meter and one legal action in a mapless world | Exercises reaching and measuring a target. With no alternative action, there is no evidence of learning a preference. |
| [Dispatch A and B](../config-schemas/comparison.md#try-the-dispatch-experiment) | Same world and measure, two reward designs | Supplies the paired experiment required by q22. Keep the declared measure fixed even if the learner’s return changes. |
| [Schoolyard](../../examples/schoolyard/README.md) | Editable one-worker draft | A wage changes world state. A reward teaches the brain. A measure counts success. The [next milestone](../roadmap.md#two-workers-in-one-world) adds a second worker in that same world by changing the active count. It is not yet a reference pack under `configs/`. |
| [Orbital Foundry](../../configs/reference/orbital_foundry/) | Solitaire economy | Running independent galaxies demonstrates isolation. The competing-empires reference needs rivals in the same world. |
| [Lunchbox](../../configs/reference/lunchbox/) and [Workshop](../../configs/reference/workshop/) | Collections, effects and other mechanics | Use these to examine both the desired behaviour and the conditions that block it. |
| [Transaction alerts](../../examples/transaction-alerts/README.md) | Mapless draft with a stream of synthetic amounts | The [paired variant](../config-schemas/comparison.md#compare-what-a-policy-sees) adds `fatigue_end` and a flag calculation to both copies. Vary which reading the policy sees. The draft alone supplies no comparison measure. |
| [Side view](../../examples/side_view/README.md) | Draft that falls and glides through move functions | Shows falling, drag and lift written in YAML. The numbers are not tuned and nothing has been trained on it. |
| [Collections](../../examples/collections/README.md) | Inventory, watchlist and ageing files to lay over a copy of Lunchbox | Shows three uses of a collection. These are examples of behaviour, not training results. |
| [Model pack](../../configs/reference/model_pack/README.md) | A complete pack that runs | Shows how the declaration files fit together. It asks no experimental question. |

[CI discovery](../../scripts/validate_compiler_cli.py) starts under
`configs/`. Drafts under `examples/` sit outside that
discovery. The [test suite in CI](../../.github/workflows/tests.yml) compiles
them instead. **q22 is partly delivered.** The two-worker and competing
examples remain open. The 20-minute authoring goal is a target. The
line counts and illustrative strategies in the [original audit](#original-audit)
provide no timing or learning evidence for the current examples.

For [an authoring trial](HLD.md#11-three-users), record the starting
materials and what the author can explain after the change. To assess
behaviour, give the policy a meaningful alternative and compare against
available constant, random and authored baselines on the same problem.
Compiling a reference in CI establishes a narrower result.

## What remains

- **Schoolyard** needs a [second worker in the same world](../roadmap.md#two-workers-in-one-world)
  before it becomes a reference pack.
- **Zyjkl** must still declare `active_vision` and `vision_range`, although a
  world without space shows every entity. The
  [level settings](../config-schemas/declarations.md#level-settings) require both.
- **Competing empires** needs several agents in one world, then
  [several brains](../roadmap.md#brains). The full rivalry stays in scope
  ([q22](DECISIONS.md#q22)). Orbital Foundry covers one empire alone.

### Competing empires

A small 4X-style economy. Four empires, each a group of resource variables, are run by
competing brains and judged by group measures. No pack exists yet.

- **Measure** each empire's minerals and alloys over time, the mean wealth of the empires each
  brain drives, and the average minerals of every empire still in the game. The author writes
  what "still in the game" means.
- **End** when an empire reaches a dominance threshold, which is success for that empire, or when
  the galaxy's total alloys reach zero, which is failure for everyone.

The [roadmap](../roadmap.md) also covers what an ally may read, relations
between instances and evolution. The competing-empires example needs these
capabilities too. None is built.

| The author wants | What is missing |
| --- | --- |
| One empire to raid or trade with another | An action or rule that writes to another agent's state |
| Empires and fleets in one world | More than one kind of agent, each with its own state and [action set](AGENTS.md#1-the-definition) |
| A crisis that touches every empire | An effect that reaches several agents. `for_each: all_agents` visits the world's [one agent](UAC.md#52-bindings-and-budgets) today. |
| The mean wealth of the empires each brain drives | A [measure over a chosen population](EXPERIMENTS.md#choosing-when-and-whom-to-measure-target), grouped by brain |
| Hawk against dove compared with dove against dove | A [comparison](EXPERIMENTS.md#8-reference-experiments-as-the-yardstick) that identifies each seat, its brain and its opponent |

<a id="original-audit"></a>

## The audit behind these examples

An [audit on 11 December 2026](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md) sketched
[Schoolyard](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md#1-schoolyard),
[Zyjkl](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md#2-zyjkl) and
[competing empires](https://github.com/tachyon-beep/hamlet/blob/8158d9ce3/docs/experiments/reference-experiments-audit-2026-12-11.md#3-stellaris-like)
against the code of that day. It is kept in the Git history. Its pack syntax no longer parses.
