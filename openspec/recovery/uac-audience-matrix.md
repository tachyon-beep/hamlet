# Who gains and who pays for each UAC decision?

**20 December 2026** · [Design walkthrough](uac-review.md) · [Implementation gaps](uac-gap-analysis.md)
· [Related BAC decisions](bac-audience-matrix.md)

**Gain** means the audience can run an experiment it would otherwise
lose. **Mixed** means the capability comes with a material cost for that
audience. The trade-offs below are design judgments. The examples have
yet to be tested with these audiences.

Compare [adding five burger stores with prototyping a bank widget](uac-examples.md).
The first user wants to understand an unexpected choice. The second
needs to compare alternative policies on the same inputs. Both should
be able to run without defining a winner.

## Decisions made in this review

| Choice | Enthusiasts and ML explorers | Game developers | Keep the research path open |
| --- | --- | --- | --- |
| [1. BAC defines each brain’s reward through VFS](uac-review.md#1-define-reward-in-bac-with-vfs), including the delivered total | **Mixed.** Change what the same worker values. A beginner now has to distinguish changing a wage, capping the reward and clipping a training target. Show all three amounts together. | **Gain.** Model a payoff cap after all bonuses and compare rivals who value one outcome differently. Keep the game rules fixed. | **Mixed.** Compare reward transformations directly. A nonlinear operation can change which policy is optimal. Preserve the terms, function, discount and warning so the experiment can be interpreted. |
| [2. UAC records what happened to whom](uac-review.md#2-name-the-ending-and-let-the-author-judge-it). Authors choose what to measure and how to judge it. | **Mixed.** A weak chess opponent can lose the match and meet its teaching goal. A single automatic win rate would be simpler. Let an editable example supply the relevant question. | **Gain.** Resolve a player’s elimination while hundreds keep playing. Attribute the result to the participant even after a controller swap. | **Gain.** Report a state without ranking it. Declare the population, denominator and time before comparing scores. This costs more specification than one success bit. |
| [3. The operator defines stopping through VFS](uac-review.md#3-define-stopping-conditions-through-vfs) | **Gain.** Watch the other worker carry on after the first saves 100. A simple turn count is enough for a first run. | **Gain.** Distinguish a character leaving, a round ending and a game closing. | **Mixed.** Specify an exact sampling rule. Record how it affects the final payment and whether learning continues from the successor. |

**Who loses most?** Someone expecting a ready-made scoreboard and a
single reward slider faces extra choices. In a first example, supply
one clear question and show the rule, payment and reading side by side.
The example remains editable. A library cannot silently choose a winner
for another experiment.

## Earlier decisions applied to the world

These consequences follow from [existing rulings](../../docs/architecture/OPEN_QUESTIONS.md)
and the [standing design guidance](design-review.md#standing-guidance-for-new-capabilities).

| Existing choice | Enthusiasts and ML explorers | Game developers | Keep the research path open |
| --- | --- | --- | --- |
| [Editable starters](uac-review.md#start-with-one-worker) from ordinary primitives | **Gain.** Change the bed or the wage before choosing an optimiser. | **Gain.** Replace any part of a supplied example. | **Gain.** Inspect the expanded program and its version. |
| [Declare attempts, commitments and interruption](uac-review.md#follow-one-action-through-the-world) | **Mixed.** Learn why the worker got a refund. Remembering earlier progress by hand is burdensome. | **Gain.** Distinguish a deposit from an ongoing cost and a payment on completion. | **Gain.** Keep elapsed effort independent of calendar time and policy decisions. |
| [Build inventories through VFS](uac-review.md#follow-an-object-past-its-owner) | **Mixed.** Invent carrying rules. An editable library matters when several rules must stay consistent. | **Gain.** Model shared access, attachment and ownership independently. | **Mixed.** Compare alternative rules on the same objects. Dense storage can limit the number of worlds. |
| [Second worker follows recovery](README.md#first-milestone-after-recovery) | **Mixed.** A first solo example arrives earlier. Competition waits. | **Mixed.** Isolation is protected. Shared-world validation waits. | **Mixed.** Independent replicas remain available. They cannot answer questions about interaction. |
