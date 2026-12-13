# Decisions for 0.2.1 (13 Dec 2026)

Where every decision that bears on this release is written down, so the integration agent starts from one place.

## Where the register lives

| What | Where | State |
| --- | --- | --- |
| The 66 architecture rulings (q1-q66) and the 13 Dec rulings after the reconcile | `docs/architecture/OPEN_QUESTIONS.md` and `CHANGES.md` | Landed: PR #185 on `main`, PR #187 on `release-0.2.1` (13 Dec). Once landed, this is the decisions log: a ruling changes only by a new entry there, never by a merged PR. |
| Rulings made later on 13 Dec | This file, below | Fold into OPEN_QUESTIONS.md's 13 Dec section as part of A01, then cut this section to a pointer, so each ruling is written once. |
| Issue triage decisions: 64 open items, 53 issues filed (#126-#178), 4 updated, 18 dropped with reasons | `issue-triage/` in this folder | Record. Two drops are reopened by this plan (see below). |
| Rulings checked against the code | `RECONCILE.md` | Evidence, snapshot at `00f971ec`. |
| Order of work | `NEXT-STEPS.md` | Supersedes the phase order in `ACTIVITIES.md`. |

## Rulings made later on 13 Dec (not in PR #185; still to fold into OPEN_QUESTIONS.md)

1. **Everything lands on `release-0.2.1`.** Nothing merges straight to `main`, including small fixes and the open PRs #179-#184, which are retargeted. (#185 merged into `main` before this was applied; #187 put the same commit on `release-0.2.1`, and the owner ruled on 13 Dec to leave `main` as it is.) `release-0.2.1` merges to `main` at the release.
2. **CI config is not this release's to change.** Separate work is upgrading the integration pipelines. Report a CI block rather than editing `.github/workflows/`.
3. **One migration.** Every pack-breaking change (A05, A07, A08, A10-A16, A18, A19) lands as one migration with one schema version bump, applying the 13 Dec ruling that schema changes fold into one move so packs and checkpoints break once.
4. **Branch content comes back whole.** Work done on a branch or in a separate repo must make it back to the release in full; keeping its git history is optional. A branch is deleted only after its content is in. This is why `issue-triage/` is here and why A03 deletes `plan/issue-triage-2026-12-13` only after this folder lands.
5. **Who does what.** Implementation goes to Codex on the sol model; the integration agent orchestrates and reviews (see `INTEGRATION-PROMPT.md`).

Standing rulings restated in PR #185 and still in force: no backward compatibility; no hidden defaults; one spelling per thing; no tech debt; schema changes pre-approved for sound technical reasons; keep live mid-episode RNG custody (q34 revised); the README states intent with gap markers; undo the q27, q30, q32, q58 landings; the item token gets its own slot field.

## Still open with the owner

See `NEXT-STEPS.md` §F. In short:
1. Does the learning check gate step B? Asked after the learning check (L).
2. [OBVIOUS] Accept the one-tick float32 drift at terminals? **Blocks the migration's schema freeze.**
3. [OBVIOUS] Park #135 under the v3 item ruling?
4. [OBVIOUS] File public issues for work that has none?

## Triage drops this plan reopens

- **One-tick float32 drift at terminals** (`issue-triage/open-items.md`, OI-60): dropped as documented behaviour. Reopened as question 2 above, because it decides what "done" means.
- **`clamp` and `last_write_wins` compositions** (OI-34): dropped as implemented and documented; the reconcile found they take the same storing path as `overwrite`. A14 verifies before cutting either.
