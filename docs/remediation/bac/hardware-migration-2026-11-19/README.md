# Resume on new hardware

**The project remains paused. This migration is durability work, not permission to resume implementation, qualification or agent activity. Wait for John's explicit instruction.**

The source checkpoint is `fedeb54ffe17a6addec232b3ebfebcfbfa82c315` on `project-recovery-bac-2026-11-01`. This later migration commit adds recovery material only. The complete source, existing authoritative evidence and checkpoint history are already in Git. Do not clone or import the old machine's credentials, virtual environment or Git configuration.

## Read these first

1. [Paused handoff](../PAUSED-HANDOFF-2026-11-14.md): delivered behavior, exact results, unresolved gates and resume sequence.
2. [Evidence index](../EVIDENCE-INDEX.md) and [WIP28 record](../evidence/wave35-wip-28.json): authoritative recorded qualification, including failures.
3. [Oracle approval after the pause](ORACLE-APPROVAL.md): this supersedes the handoff's *pending decision* status, but does not lift the pause.
4. After restoring notes, `.superpowers/sdd/2026-11-01-bac-remediation-upgrades/tasks.json`, `tasks/`, `pw04-closure-progress.md`, and the reviewed oracle design provide the active work context. Earlier `CURRENT-*` or planning records describe their own historical snapshots; this handoff and the published checkpoint take precedence for current status.

Original accounting remains **28 qualified / 38 remaining / 66 packages**. PW04 is open. All four genuine runner checkpoint/restore/continued-learning profiles pass. R174 passed 540 owner tests plus a separate poison check; R175 passed 19 affected cases. These overlap and have different source identities. Defaults remain **601 against 600**, and six oracle type errors remain. The earlier attribution of the extra default to `.get()` was wrong; diagnose the actual violation before repairing it. Full repository/coverage/slow/hardware/final independent review gates remain outstanding. CUDA was not qualified, and CI lookup returned Forbidden.

## What is retained

- Current task specifications, design decisions, cross-subsystem interfaces, bounded reviews and resume notes.
- Original review/design baseline and the reusable tools needed to capture and verify the next candidate.
- Exact working-path mappings for WIP28's already-published evidence and helper versions. Most bytes are reused from their existing Git paths; `recovery-data/` holds only otherwise-unpublished selected content.
- Git tree/blob objects for R169–R175 so the recent repairs can be compared with their exact tested candidates. This pack contains no author-history backup and creates no branch or worktree.
- Installed package versions as diagnostic context in [environment-packages.json](environment-packages.json). They are not a portable environment or evidence of new hardware qualification.

Bulk scratch outputs, generated test databases/checkpoints, duplicate preparation drafts, temporary logs, caches, the virtual environment and the private-email pre-rewrite backup are deliberately not copied. Existing published authoritative evidence is retained unchanged; local originals have not been deleted. This is a curated recovery set, not a whole-machine backup or a new acceptance checkpoint.

## Recover the working context

On the new hardware, make a full clone of the existing GitHub branch into `/workspace/hamlet`. Do not use a shallow clone: the small candidate pack reuses objects in published Git history. Using that path preserves the absolute paths in historical tools and records. Do not create extra review branches or worktrees automatically.

```sh
git clone --branch project-recovery-bac-2026-11-01 https://github.com/foundryside-dev/hamlet.git /workspace/hamlet
cd /workspace/hamlet
python3 docs/remediation/bac/hardware-migration-2026-11-19/restore.py
python3 docs/remediation/bac/hardware-migration-2026-11-19/restore.py --restore --workspace /workspace --import-candidate-trees
```

Python 3.11 or later is sufficient for this recovery utility. The first command verifies every selected byte without restoring anything. Restoration refuses to overwrite different local files and never executes recovered helpers, tests or agents. It copies notes rather than hard-linking mutable working files to immutable evidence. Importing candidate objects changes only Git's object database; the branch stays unchanged. The tracked pack can be imported again if Git later garbage-collects unreachable candidate objects.

After John authorizes resumption, read `AGENTS.md`, recreate dependencies from `pyproject.toml` and `uv.lock`, compare them with the recorded environment, and explicitly qualify the new CPU/CUDA profile. Do not claim that the former machine's test results qualify new hardware. Historical worktree registrations refer to unavailable paths; do not recreate them automatically. Restored live-agent state is unnecessary: start from the saved specifications and reports, with bounded review ownership and one integration owner.

The existing hardware capture/identity/verifier tools and their tests are retained under the recovered qualification directory. The ordinary cold-check launcher explicitly masks CUDA; use the hardware-specific procedure when qualifying a GPU. Existing candidate-capture helpers also assert the old machine's worktree inventory. After resumption, establish a reviewed new-machine baseline instead of fabricating the old registrations or silently weakening those checks. Never edit historical sealed manifests to claim new-machine execution.

This package does not resolve the existing CI access limitation. Preserve normal branch protections and merge permissions.
