# Hamlet gap analysis

**Recovery ended on 23 December 2026.** The [full gap analysis](openspec/recovery/GAP_ANALYSIS.md)
compares the [intended capabilities](openspec/recovery/capability-map.md) with
0.2.1 as merged into `main` at `9febd1e72c8`. It records what worked, what
was lost and what had only been proposed.

The [recovery plan](openspec/recovery/recovery-exit.md#repair-order) sets out
eight repairs. The [first three](openspec/recovery/first-three-repairs.md)
cover the declarations that run, the state a rule reads and the independence
of random choices across worlds. They have been tested together locally.

The [next three repairs](openspec/recovery/repairs-4-to-6.md) follow the
action a worker actually takes, what its brain receives and what training
retains. The report covers a Schoolyard shift and a stream of transactions.
It also lists the [pack and save formats](openspec/recovery/repairs-4-to-6.md#format-changes)
that changed after 0.2.1.

Repairs 7 and 8 restored [lessons and a kept model](openspec/recovery/recovery-exit.md#7-restore-lost-training-controls)
and [watching real training](openspec/recovery/recovery-exit.md#8-let-a-spectator-see-what-happened).
Packs also declare their [execution limits](docs/config-schemas/effects.md#execution-limits)
and [movement functions](docs/config-schemas/movement.md).

**Exit check · 23 December 2026.** The check found further defects,
which are corrected. The CPU, CUDA and GitHub checks passed and the work is on `main`. See
[what it found](openspec/recovery/recovery-exit.md#what-the-exit-check-found) and
[the exit decision](openspec/recovery/recovery-exit.md#the-exit-decision).
[Two workers in one world](openspec/recovery/README.md#first-milestone-after-recovery)
is the next milestone.
