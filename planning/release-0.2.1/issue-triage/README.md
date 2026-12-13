# Issue triage, 2026-12-13

The 64 open defects left from the remediation fold, re-verified against `main` at
`00f971ec92f` and turned into GitHub issues. Kept here as the record of the triage's decisions
(it was first published on a review-only branch, now folded in so nothing is left behind there).

| File | What it is |
| --- | --- |
| `open-items.md` | The source list: 64 rows (`OI-01`…`OI-64`), verified at `061b4f474a0` |
| `plan.json` | The triage plan: one action per item or split part (create, update, drop), with labels, issue bodies and `file:line` reasons |
| `plan-summary.md` | The same plan as one table |
| `filed.json` | What was filed: plan entry → issue number |

Outcome: 53 issues created (#126–#178), 4 existing issues updated with comments (#95, #102,
#108, #110), 18 items dropped (7 fixed by #125, 11 not defects on current `main`).

Things worth a reviewer's attention:

- **Drops.** Each drop cites `file:line`. OI-60 (one-tick float32 drift at terminals) was
  dropped as documented behaviour; that is a judgement call.
- **Merges and splits.** OI-01+13 → #126; OI-13+64 → #134; OI-13 → #126, #131–#134;
  OI-23 → #144, #145; OI-38 → #156–#158; OI-59 → #175, #176.
- **Coverage.** Every `OI-nn` appears in `plan.json` at least once.
