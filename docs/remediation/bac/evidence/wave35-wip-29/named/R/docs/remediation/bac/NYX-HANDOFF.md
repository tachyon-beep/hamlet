# Resume BAC on Nyx

Work paused on 27 November 2026. Start in `john@nyx:~/hamlet`. The sibling `~/bac-review-2026-11-01` holds the recovered qualification tools and receipts. Use `git rev-parse HEAD` to identify the migration checkpoint. The PW04 candidate used for qualification has a separate identity.

## Recover the tested source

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

## Qualification at the pause

- The WSL CPU receipt covers one golden curriculum compile. Its independent receipt is under `~/bac-review-2026-11-01/qualification/local-p1-20261122/cpu-compile-04-independent-receipt.json`.
- The [independent candidate review](../../../runs/pw04-step1/astra-candidate-04/REVIEW.md) records the named component checks. The [earlier pause record](../../../runs/pw04-step1/PAUSED.md) links the 264 current oracle tests, six standalone recipes and static results. The defaults ratchet passed 600/600. Whole-workspace Ruff still reported 479 diagnostics.
- The November 27 [broad attempt](../../../runs/pw04-step1/resume-20261127/broad-04-status.json) ended on interruption. The [cold attempt](../../../runs/pw04-step1/resume-20261127/cold-interrupted.json) produced one private-bank result and zero custody receipts. Final coverage, cold qualification, PW04 package acceptance and BAC release remain open.

## Resume order

1. Confirm the candidate identity and qualify Nyx itself. Record host topology, GPU UUIDs and allocation evidence under the [hardware procedure](hardware-migration-2026-11-19/README.md) and [hardware tooling](../../../tools/bac_hardware/README.md). Nyx exposes two RTX 4060 Ti GPUs. Both reported default compute mode at migration. Formal CUDA exclusivity still requires evidence for the run interval. Five duties require one GPU and two require distinct physical GPUs.
2. Rerun the [cold selection](../../../runs/pw04-step1/candidate-04/spec.json) in a clean checkout with fresh output paths and an independent verifier. Rerun the [broad selection](../../../runs/pw04-step1/resume-20261127/broad-04-start.json) on CPU with four workers and the recorded thread limits, writing new JUnit, log and coverage files. Run the six CPU Adam cases in separate serial processes. Keep failed or interrupted attempts intact.
3. Group failures by first exception and reconcile node IDs with the terminal JUnit. Known open cases include completed-checkpoint viewer restoration, RNG isolation, and same-BANK novelty reset during two cross-universe transfers. Historical comparison still needs the approved historical driver.
4. Follow the [evidence process](EVIDENCE-PROCESS.md) and [index](EVIDENCE-INDEX.md) for any future checkpoint. Bind results to the exact tested source and host, preserving the distinction between individual checks and the PW04 release gate.
