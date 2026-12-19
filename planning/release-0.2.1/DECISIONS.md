# Decisions for 0.2.1

Release decisions through 16 December 2026 and links to the architecture register.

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

See [the release plan](NEXT-STEPS.md#f-questions-only-the-owner-can-answer) for the context.

1. **Q1.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Step B may start. Track [teaching-level quality](https://github.com/tachyon-beep/hamlet/issues/213) separately.
2. [Decided 15 Dec](../../docs/architecture/OPEN_QUESTIONS.md#15-dec-2026). Keep float32 terminal comparisons and warn in `check`.
3. **Q3.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Review [item identity](https://github.com/tachyon-beep/hamlet/issues/135) now. The v3 observation rule still applies.
4. **Q4.** [Decided 16 Dec](../../docs/architecture/OPEN_QUESTIONS.md#16-dec-2026). Open only the [teaching-quality issue](https://github.com/tachyon-beep/hamlet/issues/213). Other unfiled activities stay in this plan.

## Triage drops this plan reopens

- **One-tick float32 drift at terminals** (`issue-triage/open-items.md`, OI-60) was reopened and resolved in Q2.
- **`clamp` and `last_write_wins` compositions** (OI-34): dropped as implemented and documented; the reconcile found they take the same storing path as `overwrite`. A14 verified that both stored the same result as `overwrite` and removed both spellings. The independent `clamp` bounds remain.
