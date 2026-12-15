# Decisions for 0.2.1 (13 Dec 2026)

Where every decision that bears on this release is written down, so the integration agent starts from one place.

## Where the register lives

| What | Where | State |
| --- | --- | --- |
| The 66 architecture rulings (q1-q66) and the 13 Dec rulings after the reconcile | `docs/architecture/OPEN_QUESTIONS.md` and `CHANGES.md` | Landed: PR #185 on `main`, PR #187 on `release-0.2.1` (13 Dec). Once landed, this is the decisions log: a ruling changes only by a new entry there, never by a merged PR. |
| Rulings made later on 13 Dec | [13 Dec release decisions](../../docs/architecture/OPEN_QUESTIONS.md#release-021-decisions) | Folded into the architecture register. |
| Issue triage decisions: 64 open items, 53 issues filed (#126-#178), 4 updated, 18 dropped with reasons | `issue-triage/` in this folder | Record. Two drops are reopened by this plan (see below). |
| Rulings checked against the code | `RECONCILE.md` | Evidence, snapshot at `00f971ec`. |
| Order of work | `NEXT-STEPS.md` | Supersedes the phase order in `ACTIVITIES.md`. |

## Later rulings on 13 Dec

See [the 13 Dec release decisions](../../docs/architecture/OPEN_QUESTIONS.md#release-021-decisions).

## Release questions

See `NEXT-STEPS.md` §F. In short:
1. Does the learning check gate step B? Asked after the learning check (L).
2. [Decided 15 Dec](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026). Keep float32 terminal comparisons and warn in `check`.
3. [OBVIOUS] Park #135 under the v3 item ruling?
4. [OBVIOUS] File public issues for work that has none?

## Triage drops this plan reopens

- **One-tick float32 drift at terminals** (`issue-triage/open-items.md`, OI-60) was reopened and resolved in Q2.
- **`clamp` and `last_write_wins` compositions** (OI-34): dropped as implemented and documented; the reconcile found they take the same storing path as `overwrite`. A14 verified that both stored the same result as `overwrite` and removed both spellings. The independent `clamp` bounds remain.
