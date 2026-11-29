# Resume BAC on Nyx

## Paused 30 November 2026 (Sydney)

**Resume at PW08 / WIP43.** PW04 qualified at WIP34. T20 qualified at WIP42, bringing the committed ledger to **37 of 66 packages**. The release-readiness decision remains open. The Nyx suites, queue workers and audit waiters were stopped at the owner's request. The GitHub Tests run for WIP34 was cancelled using `tachyon-beep`, and the default `gh` account was verified as `johnm-dta`. [PW04 decision](evidence/wave35-wip-34.json) · [WIP42 decision](evidence/wave35-wip-42.json) · [Acceptance ledger](acceptance-ledger.json) · [Cancelled GitHub run](https://github.com/tachyon-beep/hamlet/actions/runs/46284070083)

On Nyx, start in `/home/john/hamlet`, branch `project-recovery-bac-2026-11-01`. Local HEAD at pause was `93cc5b27cbd073bed47b38c8ba659488dd2c949b`, 16 commits ahead of the published WIP34 tip `8734fd0e20065af5f8a4073a2ebf595ed51f6d32`. The WIP42 manifest SHA-256 is `69ad5609a540e477041f6d819028e241f1b89b8ca346cd798e6f0ee87e4295a7`. Candidate checkouts and unpublished receipts live under `runs/` and `/mnt/recovery/hamlet-bac-nyx-20261128/`. A fresh remote clone alone cannot recover the work described below.

## First rerun after the owner resumes BAC

1. Verify the local branch, ledger tip, R192 candidate commit `e280da82324b2c0c2d68a9cd3704f22bccad25ad`, tree `e65777faa997e056c663cc21e4afad7b6c92dfe9`, source manifest and checkout-local interpreter. The interrupted PW08 attempt is `pw08-coherent-XSRJo4Ii/default-01/` on the recovery mount. It contains a pytest log and partial worker receipts, with no terminal reconciliation. The standing selection had not started. [R192 admission](../../../runs/pw08-wip43-6VqSQ5B7/r192-admission.json)
2. Start a **fresh PW08 default coverage attempt**, followed by the **standing CPU selection** on the same candidate. Use the recorded four-worker settings, thread limits, CPU affinity, source probe and separate JUnit outputs. The old queue opens its admission file exclusively, expects unused attempt directories, and its consumers pin literal paths. Create a new queue admission and new attempt paths, then bind the audit and WIP43 freeze inputs to the actual new receipts. Preserve the interrupted directory and old queue scripts. [Queue and commands](../../../runs/bac-cpu-queue-vOdosbdf/run.py) · [PW08 gate runner](../../../runs/pw08-coherent-XSRJo4Ii/gates.py) · [Freeze inputs](../../../runs/pw08-wip43-6VqSQ5B7/PREPARATION.md)
3. Reconcile each suite against its terminal JUnit, failures, imported source and worker receipts. Require the default coverage gate (at least 70%). The suites overlap, so report each count separately. Freeze WIP43 against the committed WIP42 manifest and both new reconciliation hashes, obtain independent terminal review and seal comparison, then publish the decision and update the ledger. [Evidence process](EVIDENCE-PROCESS.md) · [Evidence index](EVIDENCE-INDEX.md)

## Stopped queue, in publication order

The following candidates had preparatory evidence at pause. For each, verify its admission and use fresh dispatch and audit records for outstanding default and standing selections. Advance the ledger only on an independently reviewed terminal package decision.

| Checkpoint | Candidate commit | Work to pick up |
| --- | --- | --- |
| WIP44 · T21 · R193 | `8ce4db98de5b` | Run both selections and freeze against committed WIP43. [T21 handoff](../../../runs/t21-wip44-wyDXxazI/HANDOFF.md) |
| WIP45 · T18f · R194 | `82ad3dd8943e` | Run both selections and verify predecessor receipts. [T18f handoff](../../../runs/t18f-wip45-2W0mHPbK/HANDOFF.md) |
| WIP46 · T22 · R195 | `2e2e5809acc4` | Run both selections on the admitted dynamics candidate. [T22 preparation](../../../runs/t22-wip46-lTj4xejm/) |
| WIP47 · T23 · R197 | `5e134a3b812d` | Run both selections on the repair. R196 remains held. Adopt the independent R197 decision before binding PW12. [T23 preparation](../../../runs/t23-wip47-LAz5DdKm/) |
| WIP48 · PW12 · R198 | `2b21686a84e0` | Use the replacement queue design and its v2 binding to accepted T23. Seven named cases passed on the verified checkout-local interpreter. The original waiter was retired. [Replacement receipt](../../../runs/pw12-r198-queue02-FNro7ZzZ/replacement-intake.json) |
| WIP49 · PW13 · R199 | `b21aadcfbebe` | Bind verified PW12 completion and acceptance before the full suites. Fourteen brief cases and two active-effects cases already passed. [R199 intake](../../../runs/pw13-r199-bV576otd/r199-intake.json) |
| WIP50 · T24 · R203 | `b33ec73c9448` | Use tree `5074a05ee9d9163ed5df16db73feeeb2b51c3f0c`. Six static checks, two named cases and the 193-case caller selection passed. Collection found 11,799 cases. Full suites and independent package adjudication remain open after the predecessor. R200–R202 retain their separate outcomes. [R203 handoff](../../../runs/t24-r203-8nchlp4e/stage-handoff.json) · [WIP50 intake](../../../runs/t24-r203-8nchlp4e/wip50-intake-r203.json) |

The stopped T24 caller diagnostic under `runs/t24-callers-ae0f8e0_/` ran on an earlier checkout. If its two modules still need joint verification, select `test_checkpoint_run_callers.py` and `test_checkpoint_contract.py` under `tests/test_townlet/regressions/bac/` on the resumed candidate in a fresh attempt. For remote CI on WIP34, use a fresh GitHub run attempt if that result is needed. It covers only the published WIP34 commit.

## PW09 worktree and first integration check

Preserve `runs/pw09-runner-8NOs9fBW/source` before changing checkouts. Its HEAD is `68dadd1cf4ed288b5308e21e836ce1cbb74c24e7`, which includes population repair `a6b4f30015ed`. Two tracked files have uncommitted edits (`src/townlet/demo/runner.py` and `src/townlet/demo/run_identity.py`). The five-case `tests/test_townlet/regressions/bac/test_pw_scope_runner.py` is untracked. All three are needed to reproduce the pending integration.

Both explicit shared-to-private policies reached destination capture. Ordinary reopen then failed when the population validator compared the archived shared BANK history supplied by the child with the saved private BANK. The population repair compares the archived history and checks its service count. Three additional controls passed separately with two cases deselected. The complete five-case module still needs a source-bound result after the repair. [Reopen failure](../../../runs/pw09-runner-8NOs9fBW/with-pop-02/log) · [Three-control result](../../../runs/pw09-runner-8NOs9fBW/new-controls-01/results.xml)

On resumption, preserve and freeze the runner edits, then run the entire `test_pw_scope_runner.py` module on that source with `runs/pw09-runner-8NOs9fBW/run-final.py` and a fresh attempt name. Check the receipt's return code and all five JUnit outcomes. Verify both policies through destination reopen and subsequent learning, source immutability, initial-boundary continuation and refusal of the wrong source or unrelated config changes. Rerun the affected native population, restore and runner checks on the integrated candidate. The separate upper-dispatch subject on `860f846dc79d` still needs a fresh independent decision. Continue to T25 and later packages after the documented dependencies qualify. [Upper-dispatch review subject](../../../runs/pw09-scope-yDKIYN1X/review-subject.json)

---

## Historical handover from 27 November

The following records the earlier PW04 investigation. Its open items describe the November 27 candidate. WIP34 above records the subsequent PW04 qualification.

Work paused on 27 November 2026. Start in `john@nyx:~/hamlet`. The sibling `~/bac-review-2026-11-01` holds the recovered qualification tools and receipts. Use `git rev-parse HEAD` to identify the migration checkpoint. The PW04 candidate used for qualification has a separate identity.

### Recover the tested source

Candidate 04 has Git tree `dc133ece51f5fa1fae05c046a2c0932b1190e080` against base commit `e9ac0ddee6e3364480ff89ab397dd9e6f577ed9d`. The [November 27 preflight](../../../runs/pw04-step1/resume-20261127/source.json) matched 1,032 source and lock paths, 573 configs and 13 protected artifacts. To recreate the tested source in a fresh directory on Nyx:

```bash
set -eu
cd ~/hamlet
candidate_dir=$(mktemp -d "$HOME/hamlet-pw04-XXXXXXXX")
git worktree add --detach "$candidate_dir" e9ac0ddee6e3364480ff89ab397dd9e6f577ed9d
git -C "$candidate_dir" apply --index "$PWD/runs/pw04-step1/PW04-candidate-04.patch"
test "$(git -C "$candidate_dir" write-tree)" = dc133ece51f5fa1fae05c046a2c0932b1190e080
```

Run `uv sync --frozen` in that checkout. Use `npm ci` in its frontend directory for the observer UI. Allocate a new evidence directory per attempt and regenerate paths, manifests and host receipts. Old launch scripts refer to temporary WSL directories and historical process IDs.

### Qualification at the pause

- The WSL CPU receipt covers one golden curriculum compile. Its independent receipt is under `~/bac-review-2026-11-01/qualification/local-p1-20261122/cpu-compile-04-independent-receipt.json`.
- The [independent candidate review](../../../runs/pw04-step1/astra-candidate-04/REVIEW.md) records the named component checks. The [earlier pause record](../../../runs/pw04-step1/PAUSED.md) links the 264 current oracle tests, six standalone recipes and static results. The defaults ratchet passed 600/600. Whole-workspace Ruff still reported 479 diagnostics.
- The November 27 [broad attempt](../../../runs/pw04-step1/resume-20261127/broad-04-status.json) ended on interruption. The [cold attempt](../../../runs/pw04-step1/resume-20261127/cold-interrupted.json) produced one private-bank result and zero custody receipts. Final coverage, cold qualification, PW04 package acceptance and BAC release remain open.

### Resume order

1. Confirm the candidate identity and qualify Nyx itself. Record host topology, GPU UUIDs and allocation evidence under the [hardware procedure](hardware-migration-2026-11-19/README.md) and [hardware tooling](../../../tools/bac_hardware/README.md). Nyx exposes two RTX 4060 Ti GPUs. Both reported default compute mode at migration. Formal CUDA exclusivity still requires evidence for the run interval. Five duties require one GPU and two require distinct physical GPUs.
2. Rerun the [cold selection](../../../runs/pw04-step1/candidate-04/spec.json) in a clean checkout with fresh output paths and an independent verifier. Rerun the [broad selection](../../../runs/pw04-step1/resume-20261127/broad-04-start.json) on CPU with four workers and the recorded thread limits, writing new JUnit, log and coverage files. Run the six CPU Adam cases in separate serial processes. Keep failed or interrupted attempts intact.
3. Group failures by first exception and reconcile node IDs with the terminal JUnit. Known open cases include completed-checkpoint viewer restoration, RNG isolation, and same-BANK novelty reset during two cross-universe transfers. Historical comparison still needs the approved historical driver.
4. Follow the [evidence process](EVIDENCE-PROCESS.md) and [index](EVIDENCE-INDEX.md) for any future checkpoint. Bind results to the exact tested source and host, preserving the distinction between individual checks and the PW04 release gate.
