# Who benefits from the visualisation decisions?

**20 December 2026** · [Design walkthrough](visualisation-review.md)
· [Release findings](visualisation-gap-analysis.md) · [Three audiences](README.md#who-hamlet-is-for)

**Gain** marks a new ability. **Mixed** identifies a benefit with a
significant cost or remaining exclusion. **Loss** marks a use ruled
out for now. These are judgements about the design. A single person
can use several of these perspectives.

## Decisions in this review

| Choice | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [1 · Follow real training](visualisation-review.md#follow-a-world-while-it-trains) | **Gain.** See the moment a student starts exploring a new store. Pause the display without stopping the lesson. | **Mixed.** Follow one running match. Capturing live inputs can compete with training for bandwidth. | **Gain.** Locate an actual decision and its update. Mark skipped ticks to avoid treating a sample as a census. |
| [2 · Separate human demonstration recorder](visualisation-review.md#show-a-student-how-to-do-a-shift) | **Mixed.** Teach by example. Playing a match against your creation stays out of scope for now. | **Gain.** Demonstrate a manoeuvre in the miniature and compare learning from the choice with learning from its consequences. | **Mixed.** Preserve the demonstrator’s inputs and actions. A recording cannot answer how that person would respond if an opponent changed course. |
| [3 · Share a selected perspective](visualisation-review.md#share-the-view-you-intended) | **Gain.** Send a friend a missed shift to investigate without spoiling it with a view of hidden stock. | **Mixed.** Hand over a replay without the model. Check labels, images and summaries for unintended disclosures. | **Mixed.** Inspect the same evidence independently. A restricted clip may omit facts needed to test another explanation. |
| [4 · Camera and slices](visualisation-review.md#find-the-worker-in-space) | **Gain.** Rotate around a chase or inspect just one floor. | **Gain.** Check 3D paths, reach and crossing rules against the intended game. | **Mixed.** Select axes in high dimensions. Apparent overlaps require checking omitted coordinates. |
| [5 · Isolated model tests](visualisation-review.md#ask-a-frozen-brain-a-question) | **Gain.** Change fatigue and ask the same model again without retraining it. | **Gain.** Probe the control response at the limits of the intended game inputs. | **Mixed.** Hold model and context fixed. Some valid input combinations may never occur in a run. |
| [6 · Structured and image observations](visualisation-review.md#give-an-agent-eyes) | **Gain.** Give two workers the same eyes and let only one receive object labels. | **Mixed.** Reproduce a mounted viewpoint. The plugin must match camera timing, image processing and input meanings. | **Mixed.** Compare learned vision with explicit features. Rendering, retention and repeated sampling can dominate cost. |

**Who loses a use today?** Someone hoping to play against their own
trained model cannot do that through the demonstration recorder.
A studio wanting a live human adversary faces the same limit. The
owner left open a future interface for inference and play. Recording
a human choice separately remains in scope.

## Earlier decisions applied to visualisation

| Choice | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [Inspect a decision](visualisation-review.md#follow-one-choice) | **Gain.** See whether the worker missed the shop, was barred or preferred to wait. | **Gain.** Compare the inputs actually delivered with those supplied by a game integration. | **Mixed.** Trace a lesson into an update. Rich traces need storage and deliberate sampling. |
| [Inspect causes of a state change](visualisation-review.md#what-changed-this-value) | **Gain.** Learn which rule made the worker tired. | **Gain.** Locate an omitted or double-applied effect in the miniature. | **Gain.** Separate possible dependencies, observed writes and explanations that still need a controlled comparison. |
| [Edit and present the experiment](visualisation-review.md#make-an-edit-and-check-it) | **Gain.** Remix a starter, find an error and watch the result without programming. | **Gain.** Use the same declarations in a studio workflow and an interactive preview. | **Gain.** Reproduce the experiment independently of a particular browser or presentation. |
| [Explain a heat map](visualisation-review.md#what-does-a-heat-map-count) | **Gain.** Distinguish a long stay at a store from repeat visits. | **Gain.** Compare actual routes with locations a frozen model finds unfamiliar. | **Gain.** Keep occupancy, novelty, paid curiosity and synthetic responses individually attributable. |

Keep [the cost warning](design-review.md#when-a-valid-experiment-is-expensive)
near the choices that multiply work. One person following one worker
should not have to record every image of every world.
