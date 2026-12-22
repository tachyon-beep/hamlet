# Who benefits from the execution and training decisions?

**20 December 2026** · [Design walkthrough](execution-review.md) · [Release findings](execution-gap-analysis.md)
· [Three audiences](README.md#who-hamlet-is-for)

**Gain** identifies a direct benefit. **Mixed** means the capability
carries a material cost for this audience. **Loss** names a use a
choice would exclude. These are judgements about the intended experience.

## Decisions in this review

| Choice | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [1 · Saves after a tick or an episode](execution-review.md#save-the-turn-you-just-finished) | **Gain.** Pause mid-shift and come back to the next decision. | **Mixed.** Save an expensive match. Capturing live state, even for inactive participants, can be costly. | **Gain.** Preserve the same unfinished trajectory, pending updates and draw positions across a restart. |
| [2 · Declared sets of trials](execution-review.md#run-a-set-of-trials) | **Mixed.** Repeat a surprising result with other seeds. A small edit can multiply the runtime, so show the total before launch. | **Gain.** Compare incentives or brain variants across training starts without a custom orchestration script. | **Gain.** Keep every attempt and distinguish repeat evaluation from independent training. |
| [3 · Continuing worlds](execution-review.md#learn-without-resetting-the-world) | **Gain.** Watch stores, jobs and friendships evolve without forcing a new game to get a report. | **Gain.** Rehearse a persistent game loop and update a recurrent brain while events keep arriving. | **Mixed.** Study long-lived behaviour. Overlapping histories and successive windows share evidence, which limits conclusions about variability. |
| [4 · Recorded external events](execution-review.md#give-the-world-a-recording) | **Gain.** Challenge two workers with exactly the same rush of customers. | **Mixed.** Bring arrival records from a real match. The studio owns the mapping and must distinguish independent events from results of past decisions. | **Mixed.** Repeat a fixed stream with new policies. Preserve timing, access and data lineage to avoid giving the model future information. |
| [5 · Separate validation trials](execution-review.md#choose-which-save-to-test) | **Gain.** Choose a fun opponent using an authored measure and still keep a safe save. | **Mixed.** Select a model against the studio’s criteria. Practice matches require additional compute and test scenarios. | **Gain.** Preserve the final comparison by recording which cases shaped the selection. |
| [6 · Count events defined through VFS](execution-review.md#a-reward-change-without-an-episode-ending) | **Gain.** Increase the reward for work as a worker finishes shifts, even if the yard never resets. | **Gain.** Change incentives as a brain gains experience of the encounters the studio cares about. | **Mixed.** Align a schedule with exposure. When choices affect the count, equal time can mean different incentives. Compare the realised counts and weights. |

John identified audiences 2 and 3 as the main users of trial plans.
A first-time player can start with a single run. The costs of running
and storing a larger comparison belong where the author chooses it.

## Earlier decisions applied to execution

| Choice | 1 · Gaming enthusiasts and ML fans | 2 · Game developers | 3 · ML researchers |
| --- | --- | --- | --- |
| [Isolated worlds, declared learning connections](execution-review.md#who-learns-on-this-tick) | **Gain.** A worker in another copy cannot take this worker’s job. | **Gain.** Reproduce a match with private decision state while sharing a model intentionally. | **Mixed.** World draws remain independent. Shared updates can still connect later decisions. |
| [Separate clocks](execution-review.md#count-the-right-work) | **Gain.** See why a training run finished with no learning. | **Mixed.** Compare actual work across different batch sizes. The studio must choose which budget matters. | **Gain.** Report transitions, examples and updates independently. |
| [Declared progression and selection](execution-review.md#change-the-lesson-or-the-population) | **Gain.** Move a struggling student back to an easier lesson. | **Mixed.** Select by a studio measure while keeping world rules fixed. A physics change needs another experiment. | **Gain.** Trace the parent, mutation, training examples and selection evidence independently. |
| [Reuse and handoff](execution-review.md#hand-the-model-to-a-developer) | **Gain.** Compare two descendants while preserving the original. | **Mixed.** Keep training after transfer. The studio supplies the game plugin and reconciles any input or action changes. | **Gain.** Separate changed feature meanings, changed training assumptions and continued learning from exact resume. |

The largest cost falls on whoever runs long comparisons. A trial plan
can multiply training, checkpoint storage and validation work together.
The release trials [counted repeated work](execution-gap-analysis.md#work-without-a-live-decision)
without establishing a throughput limit.
