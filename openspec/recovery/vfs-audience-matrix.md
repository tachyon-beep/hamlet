# Who benefits from the VFS decisions?

**20 December 2026** · [Walkthrough](vfs-review.md) · [Implementation findings](vfs-gap-analysis.md)
· [Three audiences](README.md#who-hamlet-is-for)

**Gain** means the choice enables an experiment. **Mixed** records a real
cost alongside the benefit. **Loss** identifies an excluded use. These
judgements compare designs. They make no prediction about what a model
will learn. The 17 topics include existing decisions, interpretations
and historical proposals. Topic 16 separates a capacity decision from a
proposal for evaluating generalisation.

## Building one world

| Choice in the walkthrough | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [1 · Author state, costs and consequences separately](vfs-review.md#a-job-with-three-shifts) | **Mixed.** Invent a new need without code. A first experiment needs a starter to keep setup short. | **Gain.** Match the game’s units, thresholds and resets. | **Gain.** Change the reward while keeping physical state fixed. |
| [2 · Naming a pure formula preserves its timing](vfs-review.md#a-job-with-three-shifts) · [compound primitives](design-review.md#reuse-a-named-predicate-or-save-its-answer) | **Gain.** Factor out a stock check without changing play. | **Gain.** Inline and named versions agree with the game rule. | **Mixed.** Equivalent formulas stay comparable. An earlier measurement needs an explicit source. |
| [3 · Simultaneous phase reads](vfs-review.md#a-job-with-three-shifts) · working interpretation | **Mixed.** Reordering rules is safer. A dependent change needs a later phase. | **Mixed.** Simultaneous play is natural. A game with immediate consequences needs explicit sequencing. | **Gain.** Separate simultaneous causes from the order of execution. |
| [4 · Separate read access, publication and training privilege](vfs-review.md#what-the-worker-can-know) | **Mixed.** Play with hidden information. The viewer needs to show exactly what the worker saw. | **Gain.** Train with extra information and deploy with the game’s actual inputs. | **Mixed.** Compare privileged training with ordinary training. Check indirect clues through actions and rewards. |
| [5 · General conditional masking](vfs-review.md#what-the-worker-can-know) | **Gain.** Edit the same list to blur a signal or disguise a tool. | **Gain.** Model a sensor that sometimes loses detail. | **Gain.** Vary precision without changing the underlying state. |
| [6 · Reject invalid results and halt on a live mismatch](vfs-review.md#what-the-worker-can-know) | **Mixed.** The author can find the bad rule, but a long run may stop. | **Gain.** Catch an invalid command before trusting the exported model. | **Mixed.** Avoid silent substitutions. A defective trial must be corrected and rerun. |
| [7 · Distinguish cues, reports, beliefs and viewer information](vfs-review.md#what-the-worker-can-know) | **Gain.** Watch a bluff and the tell that gives it away. | **Mixed.** Reproduce passive evidence and deliberate signalling. The adapter must preserve both. | **Gain.** Isolate inference from receipt of a message. |

## Changing the cast and the cost

| Choice in the walkthrough | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [8 · Separate type, instance and collection slot](vfs-review.md#the-tool-changes-hands) | **Gain.** A worn tool stays worn when handed over. | **Mixed.** Keep object identity across transfers. Map each reference and its lifetime in the game. | **Mixed.** Study interchangeable items. Slot coordinates can also give an unintended clue. |
| [9 · Author collections and ownership rules](vfs-review.md#the-tool-changes-hands) | **Mixed.** Remix a bag into a shared depot. Starting from scratch involves more choices. | **Gain.** Match unusual stacking, lending and expiry rules. | **Gain.** Change the ownership rule alone. |
| [10 · Filter before reducing](vfs-review.md#the-tool-changes-hands) | **Mixed.** Ask for the lightest usable tool. Decide what happens when none qualifies. | **Gain.** Use current cargo mass when checking a move. | **Gain.** Specify the population, filter and empty case for each statistic. |
| [11 · Record one authored contention result](vfs-review.md#east-and-west) | **Gain.** See why only one worker got paid. | **Mixed.** Reproduce the game’s tie-break. Keep attempt and success events distinct. | **Gain.** Detect an accidental advantage for the first slot. |
| [12 · Bounded, sparse relationships](vfs-review.md#east-and-west) · proposal | **Mixed.** Invent debts or alliances. Choose room for growth in advance. | **Mixed.** Few links can stay cheap. Dense worlds need a different cost plan. | **Gain.** Separate an absent edge from an edge with value zero. |
| [13 · Separate world history, memory and replay](vfs-review.md#yesterday-and-the-next-draw) | **Mixed.** Reset the player’s memory without erasing yesterday’s price. More settings need explanation. | **Gain.** Reproduce delayed sensors independently of policy state. | **Gain.** Vary training context while preserving the evidence available during play. |
| [14 · Reproducible draws with explicit dependencies](vfs-review.md#yesterday-and-the-next-draw) | **Gain.** Replay a surprising turn after changing an unrelated rule. | **Mixed.** Isolate subsystems. An adapter must respect the game’s intended draw order. | **Gain.** Hold external events fixed while testing a treatment. |
| [15 · Plan once and warn before repeated work](vfs-review.md#yesterday-and-the-next-draw) | **Mixed.** Wait longer for compilation but avoid discovering a costly expansion halfway through training. | **Gain.** Keep a faithful miniature when running many worlds. | **Mixed.** Retain large experiments and inspect resource estimates. Actual limits still depend on hardware. |

## One result with several readers

The [bank agent](uac-examples.md#one-bank-agent-without-a-map) can
train without a verdict. An enthusiast can reuse a condition for a
bonus or a stop. A developer can sample it at exactly the right turn.
A researcher can vary the reward independently of the stopping rule.

A result can belong to a participant who has left play. For an enthusiast
this makes it possible to inspect a loss without ending the match. A studio
needs the participant and controller history to reconstruct who contributed.
A researcher can ask about the original cohort without filtering away
everyone who left. The [UAC matrix](uac-audience-matrix.md) covers the
trade-offs for named results, neutral reporting and per-brain rewards.

## Comparing experiments

| Choice in the walkthrough | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [16 · Q6 fixes capacity before play](vfs-review.md#what-did-the-worker-learn) | **Mixed.** New needs can appear in a known pool. Authors must plan how many. | **Mixed.** A stable interface helps transfer. Worlds that outgrow it need a new declaration. | **Loss for open-ended schema growth.** A trial that invents arbitrary new fields during execution is excluded. Bounded activation remains viable. |
| [16 · Reserve labels and causal combinations separately](vfs-review.md#what-did-the-worker-learn) · historical proposal | **Gain.** Test whether the worker recognises a familiar problem in a new disguise. | **Gain.** Check unfamiliar combinations before trying the real game. | **Mixed.** Distinguish two generalisation claims. Establish what the learner could see in each split. |
| [17 · Label a pair differing only in publication](vfs-review.md#what-did-the-worker-learn) · John’s decision | **Gain.** Compare precise and vague reports on the same challenges. | **Mixed.** Isolate sensor fidelity. Both checkpoints and matching external conditions need verification. | **Mixed.** Obtain a controlled information comparison. Unmatched draws or altered physics exclude the paired claim. |

**Who pays most?** The beginner faces the most extra decisions at setup.
Editable examples and an explanation of one turn have the most value there.
The studio carries the cost of reproducing the interface for continued
training. The clearest research exclusion is an experiment that changes
its own schema without a declared bound. Preserving the two generalisation
tests keeps the longer-term compiler ambition visible.
