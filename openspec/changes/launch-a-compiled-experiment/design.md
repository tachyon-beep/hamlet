# Design

## Context

[`resolve_launch`](../../../src/townlet/config/resolved_launch.py) refuses anything that is not a folder. The [artifact](../../../src/townlet/universe/compiled.py) loads detached, is plain data and is rechecked on load. It stores `experiment_dir` as an absolute path and loads only under the exact format version.

## Goals / Non-Goals

**Goals:** The sharing promise, for experiments.

**Non-Goals:** Editable forks, export of a trained brain, and running files from other format versions.

## Decisions

### Make source locations relative

Diagnostics keep the pack's relative file and line. The folder is known at launch when there is one.

### Keep the exact version rule

A converter for compiled files would promise more than the format can keep. The pack is the portable form.

### Trust

A compiled file is data and runs no code, and a hostile one can still ask for a great deal of memory. The launch estimate applies before anything is allocated.

## Risks / Trade-offs

- [Something still reads the source folder during a run] → Run the whole launch suite with the source folder deleted.
