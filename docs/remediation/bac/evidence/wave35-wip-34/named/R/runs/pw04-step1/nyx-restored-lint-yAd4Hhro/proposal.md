# Seven restored Python files and primary-repository Ruff

**Use a separate recovery checkout for the seven original working paths, and put the maintained checkpoint selector in the primary checkout's tools directory.** This is a proposed repository layout. The primary checkout and frozen candidates were left untouched.

The current primary layout gives the same selector pathname two obligations. The published recovery manifest pins every byte. The current publication procedure loads that pathname as executable code, and CI runs Ruff on the whole repository. The original selector has 47 Ruff diagnostics. Formatting it changes its required hash. Restoring its exact bytes reintroduces the diagnostics. All seven tracked working files matched their Git HEAD blobs, index blobs, manifest hashes and source files byte for byte. [Manifest mappings and counts](sources.json) · [Recovery preflight](/home/john/hamlet/docs/remediation/bac/hardware-migration-2026-11-19/restore.py:43) · [Publication procedure](/home/john/hamlet/docs/remediation/bac/EVIDENCE-PROCESS.md:23) · [WIP33 selector loading](/home/john/hamlet/runs/pw04-step1/wip33-r180-sd3yse26/packet.py:8) · [CI gate](/home/john/hamlet/.github/workflows/lint.yml:32)

| Restored file | Ruff diagnostics |
| --- | ---: |
| build_acceptance.py | 5 |
| bac_checkpoint_contract.py | 47 |
| run-observed-spec-v1.py | 2 |
| inventory_closed_rounds_v1.py | 7 |
| prepare_draft_v1.py | 22 |
| prepare_preseal_v1.py | 66 |
| prepare_support_closure_v1.py | 23 |
| **Total** | **172** |

The repository already retains six of the source files under immutable `.py.txt` names. The seventh, `recovery-data/build_acceptance.py`, already has a single-path E501 exception for the pinned recovery copy. Two named historical review directories also have frozen-script exclusions. Extending those exceptions to the active selector would suppress checks on code used to publish future evidence. [Current Ruff configuration](/home/john/hamlet/pyproject.toml:101)

## Change to make if the coordinator selects this layout

1. Preserve all manifest sources and destination names, the historical pack, the old selectors, past launcher bytes and published receipts. Materialize the historical aliases in a dedicated full checkout at `RECOVERY_WORKSPACE/hamlet` with the existing restore command. Remove only the seven duplicate materialized paths from the maintained checkout's tracked layout once their originals are securely present in recovery. A snapshot, backup or separate checkout of current work can retain the working paths; an index-only change that leaves those seven files discoverable by the primary Ruff invocation does not solve the conflict. All other working context can stay in place.
2. Adopt the isolated prospective `tools/bac_evidence/bac_checkpoint_contract.py` and its original synthetic suite as maintained code. Update the **current** publication procedure and future callers to load that file, and bind a new selector hash to new contracts. Keep the historical hash and absolute paths with their original records. The selector's `W`, `Q` and `R` data inputs remain explicit. A caller intentionally replaying a historical checkpoint can still load its original bytes from the recovery checkout. [Proposed selector](layout/tools/bac_evidence/bac_checkpoint_contract.py) · [Synthetic suite](layout/tools/bac_evidence/test_checkpoint_contract.py)
3. Keep the primary command `ruff check .` and current rules. The separate recovery workspace can itself be verified with the unchanged recovery utility. Running `--restore` directly in the maintained checkout recreates the conflict by design. This choice therefore belongs with the repository layout and recovery instructions.

## Isolated verification

The real restore utility verified all 464 mappings and the candidate pack, restored all 464 files, and restored zero on a second run. Corrupting each of the seven destinations separately caused seven preflight refusals. The maintained selector and its suite have identical parsed Python syntax trees to their pinned source versions. All 30 synthetic tests passed. Whole-directory Ruff explicitly enumerated both maintained files and passed. An inserted unused import failed with F401. Restoring the seven aliases in that same lint fixture reproduced exactly 172 findings with no new configuration. These checks covered the proposed layout and affected files. The hardware tools were outside the fixture. [Test results](test-results.json) · [Synthetic suite output](maintained-tests.log) · [Restore output](restore-fresh.log) · [Lint negative control](maintained-mutant.log)

If the primary checkout must retain all seven original pathnames and exact bytes while applying the existing Ruff rules to every one of them, those requirements conflict on the 172 reproduced diagnostics. Treating the selector as wholly historical, editing the snapshots, or weakening restore verification would lose a stated requirement.
