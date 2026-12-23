# Design

## Context

[One function](../../../src/townlet/exploration/curiosity_checkpoint.py) compares strings such as `cpu` or `cuda:0`. The compiled artifact already records its PyTorch version, and only the compile cache compares it. The save records neither. Training imports `fcntl` at module level, so Windows stops at import. On macOS the [second save](../../../src/townlet/training/checkpoint_utils.py) calls `os.listxattr`, which only Linux has. Python's own `shutil` guards the same call.

More than one import depends on Linux. Run folders, saves, transfer and the training feed use `fcntl` locks, and saves and run records also open folders with `O_DIRECTORY`. Removing one import would move the failure further into a run, so a port has to replace all of them.

## Goals / Non-Goals

**Goals:** A defined phrase, a record of it and an honest message.

**Non-Goals:** Making different profiles agree, a Windows port, which is later work, and supporting macOS.

## Decisions

### Warn on a difference, do not refuse

The device check stays a refusal because curiosity state is bound to it. Other differences change low digits, and an operator may accept that to finish a run.

### Check the system first

Test the platform at the top of each entry point, before the imports that fail.

## Decided

These were decided on 24 December 2026.

| Question | Decision | What follows |
| --- | --- | --- |
| Is Windows supported? | Not now. Refuse clearly at the start | A Windows port is later work, outside this change |
| Is macOS supported? | No. Refuse at the start, with a plain message | The second save is not fixed for macOS |

## Risks / Trade-offs

- [The list misses something that matters] → Name the profile's version in the record, so that a later addition is visible.
- [Warnings become noise on a cluster] → Print one line for each difference, once per launch.
