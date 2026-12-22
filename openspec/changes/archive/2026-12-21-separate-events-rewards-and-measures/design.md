# Design

## Context

See [why the last payment matters](proposal.md#why) and the
[owner’s decisions](../../../../docs/design/worlds.md#decisions-from-the-walkthrough).
On `39d876df33f`, [resolution](../../../../src/townlet/universe/compilers/terminals.py)
already keeps a match matrix and an ordered winner. [Completion](../../../../src/townlet/training/episode.py)
requires a binary verdict. [Measures](../../../../src/townlet/measures.py)
use that verdict to infer eligibility. [RewardStep](../../../../src/townlet/universe/compilers/rewards.py)
already contains contributions that replay loses.

## Goals / Non-Goals

**Goals.** Let the same transition answer four independent questions.
What happened, what stopped, what was paid and who counted? Keep the
answer reproducible from one accepted decision.

**Non-goals.** Support the current one-actor boundary. Leave per-participant
departure, new credit assignment, scheduled weight changes and the general
training viewer to their respective changes. Keep the evidence those
capabilities will need.

## Decisions

### Resolve facts once on the successor

Use checked VFS predicates and explicit bindings for named facts and
episode stops. Lower them to one ordered evaluation at the existing
terminal phase. Keep world, participant, episode, decision tick, all
matches and the selected stop. Report-only matches cannot take precedence
over a stop. An empty set of stops remains valid. A named fact can use a
saved Boolean, a live formula or a sampled value under the existing
snapshot rules. No second draw for a reward or a report.

Separate eligibility from judgement at the [episode boundary](../../../../src/townlet/training/episode.py).
Use the actual reason throughout replay, training, recording and evaluation.

| Reason | Outcome sample | Successor for learning |
| --- | --- | --- |
| First matching authored stop, even on the cap tick | Eligible | Terminal. No bootstrap. |
| Time cap alone | Eligible, no named ending | Preserve the observed successor and legal mask. |
| Budget or shutdown cut | No sample for that unfinished world | Preserve existing commit or rollback rules in 6. |
| Fault | No valid result for the failed work | Never train on the failed transition. |

A third global verdict called neutral would still conflate the event
and its interpretation. A recorded chess loss can count as good teaching.

### Bind the payment to the selected brain

Compile one reward program for the effective brain of each level. Keep
the term list and delivery rule identifiable separately from the weight
tensors, world physics and learner settings. A physical move of YAML files
would leave ownership unchanged. Keep the learner’s novelty provider and
discount. Verify the resolved binding and program on load.

Make ordinary eligibility explicit. An author can pay for every live
transition, restrict payment to continuing play or name a selected ending.
Use VFS for conditions and values. Specify the final tick’s treatment of
novelty explicitly. Preserve existing experiments by spelling out their
current choices, including any deliberate zero. Never require a fabricated
payment to declare a stop. Potential shaping retains γΦ(next) − Φ(entry),
with zero successor potential only for a true terminal. A cap can bootstrap.

Bind the combined value and its components as typed inputs to a final
VFS expression. Include the identity calculation explicitly. Run it once
per eligible transition using the original term order and the captured
novelty. Inactive lanes pay zero even for a constant expression. Warn at
compile and trainer pre-run when a potential is present and delivery could
invalidate the shaping guarantee. Preserve deliberate experiments. A cap
in the learner acts too late to change what the brain received.

### Preserve the arithmetic in storage

Keep the rounded subtotal, each original component, authored adjustment
and delivered total distinguishable. The ledger’s `composition` residual
continues to explain floating rounding. For a subtotal of 3 capped at 2,
record an adjustment of −1. Validate active contributions and intermediate
sums even if the final expression could hide an invalid input. Forward
the original failing site and operands to [6](../2026-12-21-explain-training-and-comparisons/design.md).

Bind immutable term IDs and ordering to the replay schema once. For a
reweightable term keep its eligible value before applying the declared VFS
weight, the realised weight and the contribution. A constant is a valid
weight expression. Keep ineligible terms distinguishable from eligible
ones worth zero. Trying to infer the base by dividing the contribution
by the weight fails at zero. Preserve realised novelty and any other
delivery inputs needed to recalculate a result under revised weights.
Leave the amount paid immutable. Two terms
with the same sum can yield different [later scores](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/GAP_ANALYSIS.md#when-the-reward-changes-during-a-run).
Store batched columns with the corresponding transition through eviction,
sampling, sequence masks and checkpoint restoration. Avoid rerunning the
world, updating novelty twice or copying a declaration per row.

### Sample each perspective explicitly

Sample from each world’s last committed reading before reset. Apply the
author’s VFS selection to eligible outcomes and preserve the declared
value, population, perspective, aggregation, count and empty result.
Support neutral descriptions. Require a direction when a consumer ranks
or drives progress. Keep the existing explicit progress selection. An
empty selection supplies no synthetic progress. Remove automatic survival
rankings from existing outputs and give comparisons the same samples.

## Risks / Trade-offs

- Additional replay storage → estimate bytes before launch, then measure
  per retained transition, sample and save for flat and recurrent learners.
- Independent reports drift → propagate one accepted result and ledger into
  existing consumers. Preserve authorised perspectives and learner privacy.
- Changed termination silently changes training → compare matched decisions
  with the stop moved, including a last-tick terminal and a cap-only control.

## Migration Plan

Own event and reward declarations, sample semantics, replay payloads and
their consumer fields. Read [4’s resolved facts](../2026-12-21-preserve-world-interactions/design.md)
and expose eligible samples and errors to 6. Exercise the existing step
interface first. Update all affected examples, schemas and report readers
together. Translate former binary judgements into authored measures, keeping
the intended population and payment. Version changed compiled, reward,
measure, replay, checkpoint, database, recording and report contracts.
Refuse stale input before installing it. For rollback use the prior
runtime with its own unmodified packs and saves. Repeat the
[combined run](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/openspec/recovery/recovery-exit.md#working-on-repairs-4-to-6-in-parallel).
