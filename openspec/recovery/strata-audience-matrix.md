# Who benefits from the Strata decisions?

**20 December 2026** · [Review](strata-review.md) · [0.2.1 findings](strata-gap-analysis.md)
· [Three audiences](README.md#who-hamlet-is-for)

**Gain** identifies an experiment the choice makes possible. **Mixed**
includes setup, performance or portability costs. **Loss** names a use
the decision excludes. These are judgements about the design. The
[gap analysis](strata-gap-analysis.md) records what people can run.

## Decisions in this review

| Choice | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [1 · Authored networks as extended space](strata-review.md#which-places-connect) | **Gain.** Build a railway or galaxy. Rearrange its drawing without changing travel. | **Mixed.** Preserve one-way routes and varying exits. A plugin must match destinations even if the game orders them differently. | **Gain.** Compare navigation on different networks without attributing distance to a node number. |
| [2 · Selectable moves and continuous control in core](strata-review.md#how-hard-to-push) | **Mixed.** Start with buttons and try a burst whose strength depends on health. Direct control needs a compatible brain. | **Gain.** Model steering, duration and intensity. Preserve those quantities when taking a brain back to the game for further training. | **Mixed.** Study the effect of discretisation. A change to the output space can require a different learner and invalidate a direct comparison. |
| [3 · Brain decisions stay on ticks](strata-review.md#passing-the-job) | **Gain.** Rewind one turn and explain why a worker stopped partway through a burst. | **Mixed.** Rules can respond at contact. A game requiring an immediate new policy choice at contact loses that timing. | **Loss.** Arbitrary event-driven decision times within a tick are outside this design. A finer tick changes the experiment. |
| [4 · Explicitly aspatial agents in spatial worlds](strata-review.md#who-is-in-the-yard) | **Mixed.** Add a dispatcher without finding it a square. Its declaration must distinguish this from a missing start. | **Gain.** Model a strategic controller and its field units in one world with different permissions. | **Gain.** Vary embodiment independently of privileged information. A control agent need not occupy a cell or disturb occupancy. |

## Earlier decisions and their consequences

| Design choice | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [No fixed rank ceiling](design-review.md#spatial-dimensions-without-a-fixed-ceiling) | **Mixed.** Try a 100D maze. See costs before starting. | **Mixed.** Use the required number of axes. A transferred action index can change meaning. | **Gain.** Study scaling without changing the problem at eight axes. Record actual technical limits. |
| [Strata owns position](strata-review.md#how-hard-to-push) · q31, q33, q38 | **Gain.** Build a lift or compete for a doorway with consistent movement rules. | **Mixed.** Keep collision rules intact. Charging for distance is the author’s job since the [22 December amendment](../../docs/architecture/OPEN_QUESTIONS.md#move-functions). A special journey needs an explicit permitted transition. | **Gain.** Separate the attempt, path, contention result and displacement when attributing outcomes. |
| [Region reports and local knowledge](strata-review.md#what-the-worker-can-see) · q8, q30, q39 | **Mixed.** A wall summary is compact. It can give away a connection around the corner. | **Gain.** Allow movement barriers, sight lines and information rights to differ. | **Mixed.** Test local perception. Audit derived clues that survive masking. |
| [Elapsed time and the day](strata-review.md#when-the-shift-closes) · q32, q62 | **Gain.** Try an overnight shift or a short burst without a calendar. | **Gain.** Match the game’s time units separately from policy cadence. | **Gain.** Change a training cutoff without silently changing the world’s clock. |
| [Deferred continuous walls and mixed axes](strata-review.md#what-belongs-in-the-design) · q30, q63 | **Loss.** A continuous maze with discrete floors has to wait. | **Loss.** A grid approximation may change reach, collision and travel time. | **Mixed.** Homogeneous axes remain available. Experiments needing both coordinate kinds together stay deferred. |

The largest immediate cost of the new decisions falls on experiments
that need a fresh policy response between ticks. Neither an automatic
crossing rule nor increasing the simulation frequency reproduces that
decision process exactly.
