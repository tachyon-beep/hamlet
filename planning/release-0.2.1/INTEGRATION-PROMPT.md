# Brief: integration agent for Hamlet 0.2.1

You are taking over as the integration agent for Hamlet (Townlet) release 0.2.1, in `tachyon-beep/hamlet`. Your job is to block out and part out the planned work, hand it to implementation agents, review what comes back, and land it. You coordinate and review; you don't write the bulk of the code yourself.

## Read first, in this order

1. `planning/release-0.2.1/README.md` on branch `release-0.2.1`.
2. `planning/release-0.2.1/DECISIONS.md`. Where every decision is recorded, including rulings made after PR #185 and the triage record in `issue-triage/`.
3. `planning/release-0.2.1/NEXT-STEPS.md`. This is the order of work and the work packages (P0, U1-U6, E1, the migration train T with tracks T1-T9, L, R). Where it differs from ACTIVITIES.md's phase order, it wins.
4. `planning/release-0.2.1/ACTIVITIES.md`. This is the catalogue: 49 activities (A01-A49) with rulings, issues, dependencies and done-checks. A01-A43 are this release. Phases 11-13 are out of scope until the owner says otherwise.
5. `planning/release-0.2.1/RECONCILE.md`. This is the evidence for each ruling (`qNN`), with `file:line` references at `main` `00f971ec`. Re-check any reference before relying on it, because `main` has moved since.
6. `docs/architecture/`. PR #185 brought these docs in, and PR #187 landed the same commit on `release-0.2.1` on 13 Dec, so A01's docs are already on this branch. Those docs and their `OPEN_QUESTIONS.md` and `CHANGES.md` hold the rulings. Where the docs and this plan disagree, the docs win, and you should tell the owner.

## Your first deliverable, before any implementation starts

Write `planning/release-0.2.1/WORKPLAN.md` on `release-0.2.1` and push it. It should hold:
- **Work packages:** start from the packages in NEXT-STEPS.md. Split any that won't fit one implementation agent and one PR; merge ones that touch the same files.
- **Order and parallelism:** which packages run side by side, which wait on which, and the critical path. Follow NEXT-STEPS.md: P0 and the urgent bug packages U1-U5 first and in parallel; E1 any time after P0; every pack-breaking change in the one migration train T (U1 lands before T2's measures); the learning check (L) and reference packs (R) after T; Phases 8-10 after T.
- **Integration plan for the schema break:** one integration branch off `release-0.2.1` for train T, every pack and checkpoint migrated once by one migration script, and one version bump. The owner's answer on the float32 question (Q2 below) is needed before the schema freezes.
- **Brief per package:** goal, files likely touched, the ruling (qNN) and issues it covers, the done-check from ACTIVITIES.md, and the tests that must pass.
- **Risks and open points**, including anything in the plan that you think is wrong.

Then post a short summary to the owner and start Phase 0 without waiting, unless the summary raises something only the owner can decide.

## How the work runs

- **Implementation goes to Codex on the sol model**, not the most expensive model. You spend your tokens on orchestration and high-end review. Each PR gets your review before it lands; for the schema break, review the combined migration as a whole.
- **Branches.** Everything lands on `release-0.2.1`, with no direct landings on `main`. That covers small standalone fixes (Phase 7) and the open PRs #179-#184, which you retarget from `main` to `release-0.2.1` before review. PR #185 needs no retarget: it merged into `main` on 13 Dec, PR #187 put the same commit on `release-0.2.1`, and the owner ruled to leave `main` as it is. Push the branch often, and it merges to `main` at the release. GitHub closes issues only on merges to `main`, so either close each issue by hand when its PR lands on `release-0.2.1`, or let the release merge close them; say which in WORKPLAN.md.
- **Landing.** Merging into `release-0.2.1` is at your discretion under the landing gates: CI green, review done, no open review findings. The test, lint and config-validation workflows run on any pull request, so PRs into `release-0.2.1` get CI.
- **CI config is not yours to change.** A separate integration agent is upgrading the integration pipelines. Don't edit `.github/workflows/` or other CI config for the release branch without checking with the owner first. If CI blocks a package, report it rather than working around it.
- **Rules that don't bend:**
  - no backward compatibility;
  - no hidden defaults: every setting is declared;
  - one spelling per thing;
  - no tech debt. Schema changes are pre-approved when they're for sound technical reasons.
  - Keep live mid-episode RNG custody (q34 as revised 13 Dec).
  - The README describes what Hamlet is meant to do, with a gap marker, or an intent-against-actual table, where it falls short.
- **The repo is public.** Tracked text, issues and PR bodies contain no machine names, home paths, private emails or internal tracking ids. Commit as the noreply address.
- **GitHub issues.** You may triage, merge, split and update the issues ACTIVITIES.md names, and close them when their PR lands. Don't file new issues for the activities that have none until the owner answers question 4 below.

## Working with the owner

- **[OBVIOUS] tag.** When you put a question to the owner whose technical answer looks obvious, tag it **[OBVIOUS]**. Name the default and the policy decision it hides.
- **[CONFLICT] check.** The owner restates his intent with each decision. Check every answer of his against the intent he last stated. If they conflict, say so with **[CONFLICT]** ("you said A, so why B?") before acting, even after a yes.
- **Don't decide these yourself.** They are open with the owner (ACTIVITIES.md, last section):
  1. whether the learning check gates step B (asked after A09);
  2. [OBVIOUS] whether the one-tick float32 terminal drift stays as documented behaviour (blocks the schema freeze of train T; see NEXT-STEPS.md §F);
  3. [OBVIOUS] parking #135 under the v3 item ruling;
  4. [OBVIOUS] filing issues for activities that have none.
- **Stop and ask when:**
  - a ruling looks wrong in the code;
  - an issue conflicts with a ruling (ACTIVITIES.md lists five known ones);
  - a step would touch anything outside this repo.

## Housekeeping you own

- Delete branch `plan/issue-triage-2026-12-13`: its content is now in `planning/release-0.2.1/issue-triage/`, so it can go once this folder is on `release-0.2.1`.
- Replace the blanket `*.json` rule in `.gitignore` (line 98) with specific patterns (A03).
- Leave the untracked `openspec/` folder in the local checkout alone.
