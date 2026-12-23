# Proposal

## Why

Resume, the viewer, evaluation and comparison open a save in the mode that can run code hidden in the file. Transfer already opens the same files safely. The one replay type that the safe path cannot read also makes a run useless as a donor ([G5](../../gap-analysis-0.3.0.md#defects), [G23](../../gap-analysis-0.3.0.md#not-documented) and [K3](../../gap-analysis-0.3.0.md#choices)). While these paths are open, make every failure name the last safe save (G13, G25).

## What Changes

- Read every save through the restricted decoder. Remove the unrestricted mode.
- Store flat prioritised replay in a form that the decoder admits, so that all four replay types can donate.
- Name the run, batch and last safe save in every training failure, including a failed recording.
- Say on each page that loads a save what the decoder protects against and what a digest does not prove.
- **BREAKING** The checkpoint format moves. Saves from 0.3.0 are refused.

## Capabilities

### New Capabilities

- `checkpoint-loading`: How Hamlet opens a save, and what a hostile file can do.

### Modified Capabilities

- `policy-transfer`: Adds that any supported replay type can donate.
- `run-failures`: Adds that every failure names its recovery point, and that a recording failure is identified.

## Impact

Checkpoint reading and writing, flat prioritised replay, transfer, the runner's error path, the recorder, SECURITY.md and five reference pages.

**Order.** Third. Do it before anyone is encouraged to share runs. Change 4 follows, so that the save format moves once if both land together.
