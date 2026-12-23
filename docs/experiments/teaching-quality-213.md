# Teaching-level check for L0_5 and L1

This is the first investigation step of [issue #213](https://github.com/tachyon-beep/hamlet/issues/213).
It asks whether a purposeful legal strategy can beat always waiting on the two levels
where the [0.2.1 study](learning-0.2.1.md) found that trained policies usually wait.

A hand-written policy that reads only the agent's observation reached the 1,000-step cap
in all 20 held-out world episodes on both levels. WAIT lasted 99 steps in every one.
WAIT is therefore far from the best legal strategy on either level. The study's trained
policies can be reproduced without their checkpoints: on L1 all three behave exactly like
WAIT with the declared 1% exploration, and on L0_5 seed 42 behaves exactly like "sleep
when standing on the bed, otherwise WAIT". None of them walks to the bed. Every single
step towards the bed costs two steps of life until a well-timed SLEEP pays it back many
times over.

Nothing was trained and no checkpoint was used. All runs are CPU-only.

## How to read this

Each claim is marked **measured** (a number from these runs), **read** (taken from a
declaration, the code or the study's files) or **inferred** (an interpretation).
The scripts, exact commands and runtimes are in
[`scripts/teaching_quality_213`](../../scripts/teaching_quality_213/README.md).
Every table here comes from the files in
[`results`](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results). The per-episode records for every
policy are in the `__episodes.csv` files among the [raw tables](https://github.com/tachyon-beep/hamlet/tree/23f0de1a4b6/scripts/teaching_quality_213/results).

## What was run

The harness builds the same world the stock evaluator builds for its held-out runs: the
compiled `configs/default_curriculum` pack, worlds `eval0` and `eval1`, evaluation seed
1042, ten episodes per world from episode sequence 1, and the level's 1,000-step cap.
Every policy starts from a fresh world, and the run fails unless all policies met the
same spawn cells and affordance layouts. No curiosity is bound, so the intrinsic reward
is zero. The study's return is the extrinsic reward, which this does not affect (read).

A scripted policy receives one world's observation row and its legal-action mask. It
reads nothing else. The harness reads simulator state for the record only.

| Check | Result |
| --- | --- |
| Held-out world identity hash against the study's JSON, both levels | equal (measured) |
| WAIT: length, return, WAIT share, low-energy steps, both levels | equal to the study to the last digit (measured) |
| Uniform baseline: the same four values, both levels | equal to the study to the last digit (measured) |
| Values a policy decodes from the observation against simulator state | largest gap 1.8e-6, in money; about 1e-7 for policies that never hold money (measured) |
| First held-out run against the rerun after the harness gained features | equal for every policy both ran, on steps, returns, action, legality and interaction counts and terminals (measured) |
| Illegal actions chosen by any policy | none; the harness rejects them (measured) |

For example, WAIT on L0_5 gave 99.0 steps and a return of 64.98926708102226, and the
uniform baseline gave 39.9 steps and 27.960415659844877. Both equal the study's values.
The full comparison is in
[`harness_check.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/harness_check.txt).

The primary policy and its variants were declared, and committed, before any scripted
policy ran on the held-out cohort. They were written and tried only on the training
roster (`w0` to `w7`, seed 42, two episodes each). They ran as first written. No
threshold was tuned. The stand-ins for the trained policies and the exploration table
were added after the held-out results were seen. They are marked below.

## What each level is meant to teach

### L0_5_dual_resource

The level's own comment names the behaviour (read,
[`levels/L0_5_dual_resource/level.yaml`](../../configs/default_curriculum/levels/L0_5_dual_resource/level.yaml)):

```yaml
  # L0_5: the fix side of "Low Energy Delirium", on L1's meters.
  # Energy and health are the two lethal resources. The four deployed
  # affordances restore every lethal chain under L1's rules: SLEEP (energy),
  # EAT (satiation, which cascades into both), DOCTOR (health) and WORK (the
  # money EAT and DOCTOR cost). EAT is not strictly required: SLEEP, WORK and
  # DOCTOR alone can outpace starvation's downstream damage.

  progress_measure: episode_length
  active_vision: global
  vision_range: null
  active_temporal: false
  day_length: null
  episode:
    time_limit: 1000
  enabled_affordances:
    - EAT
    - SLEEP
    - WORK
    - DOCTOR
  enabled_actions:
    custom:
      - WAIT
```

So the intended behaviour is: sleep before energy runs out, earn money by working, and
spend it on the doctor and on food before health runs out (inferred from the comment).

**World (read).** A 7×7 grid with clamped edges. The four affordances and the spawn cell
are placed at random every episode, and the agent never spawns on an affordance
([`levels/L0_5_dual_resource/arena.yaml`](../../configs/default_curriculum/levels/L0_5_dual_resource/arena.yaml)):

```yaml
  axes: [{size: 7, boundary: clamp}, {size: 7, boundary: clamp}]
  placement:
    resample: every_episode
    affordances:
      EAT: {type: random, zone: null}
      SLEEP: {type: random, zone: null}
      WORK: {type: random, zone: null}
      DOCTOR: {type: random, zone: null}
  spawn: {type: random, zone: null, avoid_affordances: true}
```

**Meters and their dynamics (read,
[`variables.yaml`](../../configs/default_curriculum/variables.yaml) and
[`rules.yaml`](../../configs/default_curriculum/rules.yaml)).** Eight meters. All start at
1.0 except money (0.0) and fitness (0.5). All are bounded to 0–1 except money.

| Rule | Effect per step |
| --- | --- |
| `energy_drain` | energy −0.01 |
| `health_drain`, `health_recovery` | health −0.005 and +0.001 |
| `satiation_drain` | satiation −0.008 |
| `hygiene_drain`, `fitness_drain`, `mood_drain`, `social_drain` | −0.003, −0.002, −0.004, −0.006 |
| `move_cost`, on any movement action | energy −0.02, satiation −0.01 |
| `interact_cost`, on INTERACT | energy −0.05, charged before the affordance's `requires` is checked |
| `hunger_hurts_health`, when satiation < 0.3 | health down by up to 0.004 more |
| `hunger_tires`, when satiation < 0.3 | energy down by up to 0.006 more |
| `low_mood_tires`, when mood < 0.2 | energy down by up to 0.001 more |
| `dirt_lowers_mood`, when hygiene < 0.4 | mood down by up to 0.003 more |

**Affordances (read, [`affordances.yaml`](../../configs/default_curriculum/affordances.yaml)).**
All four are instant and always open. Where `requires` fails, the INTERACT cost is still
paid and nothing else happens.

```yaml
  - name: SLEEP
    requires: "true"
    interactions:
      on_start:
      - modify: energy
        value: energy + 0.8
      - modify: mood
        value: mood + 0.1
  - name: EAT
    requires: "energy >= 0.05 and money >= 5.0"
    interactions:
      on_start:
      - modify: energy
        value: energy - 0.05
      - modify: money
        value: money - 5.0
      - modify: satiation
        value: satiation + 0.4
      - modify: mood
        value: mood + 0.05
  - name: WORK
    requires: "energy >= 0.3 and mood >= 0.1"
    interactions:
      on_start:
      - let: eff
        value: where(energy < 0.3, 0.5 + 0.5 * (energy / 0.3), 1.0) * mood_factor
      - modify: energy
        value: energy - 0.3
      - modify: mood
        value: mood - 0.1
      - modify: money
        value: money + 22.5 * eff
  - name: DOCTOR
    requires: "energy >= 0.1 and money >= 20.0"
    interactions:
      on_start:
      - modify: energy
        value: energy - 0.1
      - modify: money
        value: money - 20.0
      - modify: health
        value: health + 0.4
```

The excerpt leaves out each affordance's `interaction_type`, `available_when`, empty
`per_tick` and `on_completion` lists and comments. `mood_factor` is 1.0 at mood 0.4 and
above and falls to 0.7 at mood 0. The energy factor in `eff` is always 1.0 under WORK's
requirement.

**Reward (read,
[`levels/L0_5_dual_resource/drive.yaml`](../../configs/default_curriculum/levels/L0_5_dual_resource/drive.yaml)).**
One step term with weight 1, two terminal terms that pay nothing, and no shaping:

```yaml
  extrinsic:
  - id: alive
    kind: step
    when: 'true'
    value: '0.01 + 0.5 * energy + 0.5 * health'
  - id: energy_lethal_min_pay
    kind: terminal
    terminal: energy_lethal_min
    when: "true"
    value: "0.0"
  - id: health_lethal_min_pay
    kind: terminal
    terminal: health_lethal_min
    when: "true"
    value: "0.0"
  shaping: []
```

The step that ends an episode pays 0.0 (measured).

**Terminals and cap (read, [`terminals.yaml`](../../configs/default_curriculum/terminals.yaml)).**

```yaml
  - {id: energy_lethal_min, when: energy <= 0.0, outcome: failure}
  - {id: health_lethal_min, when: health <= 0.0, outcome: failure}
```

Both declared outcomes are failures. No terminal declares success, so the success rate
is 0 for every policy, including one that reaches the cap. The cap is 1,000 steps. It is
a truncation, not a terminal.

**Observation (read from the compiled level,
[`declarations__L0_5_dual_resource.txt`](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/teaching_quality_213/results/declarations__L0_5_dual_resource.txt)).**
Vision is global with no range limit. The observation has 102 values:

- the agent's own position and velocity;
- for each of the pack's 14 affordances: presence, position and offset from the agent.
  The ten affordances L0_5 does not deploy are shown with presence 0;
- for each of the eight meters and `day_phase`: presence and value.

Money is shown divided by its declared maximum of 999,999. One WORK moves that value by
about 0.00002.

**Actions and legality (read from the compiled level and
[`action_mask_builder.py`](../../src/townlet/environment/action_mask_builder.py)).**
Ten actions: eight moves (four straight, four diagonal), INTERACT and WAIT.

- WAIT is always legal.
- A move is legal unless it would leave the grid.
- INTERACT is legal only while standing on an affordance. It was legal at the first
  decision in 0 of the 20 held-out starts on each level (measured).

**Measure (read,
[`levels/L0_5_dual_resource/measures.yaml`](../../configs/default_curriculum/levels/L0_5_dual_resource/measures.yaml)).**
`episode_length`: final live transitions, averaged over the worlds of an episode, higher
is better. The study's rule compares it, and extrinsic return, with the stronger
baseline.

**Learner (read, [`learner.yaml`](../../configs/default_curriculum/learner.yaml)).** DQN
with `gamma: 0.99`. Epsilon starts at 1.0, is multiplied by 0.995 after every batch
episode and stops at 0.01. Replay holds 100,000 transitions. The intrinsic reward has
`base_weight: 0.1` and is switched off below 0.2 energy.

### L1_full_observability

L1's level file has no comment that names a lesson (read,
[`levels/L1_full_observability/level.yaml`](../../configs/default_curriculum/levels/L1_full_observability/level.yaml)).
It enables all 14 affordances with the same vision, cap and actions as L0_5. From its
name and declarations, it asks for the same survival behaviour with every meter visible
and more affordances to choose from (inferred).

L1 differs from L0_5 in three declared ways (read):

- **Grid.** 8×8, from the pack's [`arena.yaml`](../../configs/default_curriculum/arena.yaml),
  with all 14 affordances placed at random every episode.
- **Affordances.** Ten more. Six cost money (EAT, SHOWER, LAUNDRY, COOK, ENTERTAINMENT,
  DOCTOR). Every affordance except SLEEP lowers energy.
- **Reward.** L1 has no drive file of its own, so it uses the pack's
  [`drive.yaml`](../../configs/default_curriculum/drive.yaml). The extrinsic terms are the
  same as L0_5's. Two shaping terms are added:

```yaml
  shaping:
  - id: approach_eat
    kind: step
    when: 'true'
    value: 'clamp(0.01 * (1.0 - distance_to_affordance("EAT") / 5.0), 0.0, 0.01)'
  - id: completed_sleep
    kind: step
    when: 'completed("SLEEP")'
    value: '0.1'
```

The meters, rules, terminals, cap, measure, learner and evaluation are the same as
L0_5's. `completed_sleep` pays 0.1 for every SLEEP at any energy. The evaluation's
return counts only the extrinsic terms, so shaping does not enter the study's return.

## The scripted policies

All of them are in [`policies.py`](../../scripts/teaching_quality_213/policies.py). They
use only the observation and the legal-action mask. They also use facts a hand author
reads from the declarations: the grid size, what each action does and what each
affordance requires and costs. None uses privileged simulator state, so no separate
observation-only version was needed.

**`priority` is the primary policy, on both levels.** It uses only SLEEP, EAT, WORK and
DOCTOR:

1. Energy first. Head for the bed when one more step of waiting would leave less than
   0.10 energy on arrival. Sleep on arrival.
2. Otherwise serve the first low meter in this order: health below 0.5 (DOCTOR),
   satiation below 0.4 (EAT), mood below 0.3 (SLEEP). If the money is missing, WORK.
3. Start an errand only if the walk there, the interaction and the walk back to the bed
   leave 0.10 energy. Otherwise sleep first.
4. With no low meter, WAIT in place.

| Variant | Difference from `priority` |
| --- | --- |
| `priority_home` | With no low meter, walk to the bed and wait there |
| `nearest` | Serve the nearest errand, not the first in priority order |
| `priority_low` | Thresholds 0.3, 0.2 and 0.15 for health, satiation and mood |
| `priority_high` | Thresholds 0.7, 0.6 and 0.5 |
| `sleep_only` | Only rule 1 |
| `bed_camper` | Walk to the bed and INTERACT on every step |
| `priority_extended`, L1 only | Also uses L1's free affordances and COOK, SHOWER and LAUNDRY, and serves hygiene |

Four probes depart from WAIT once. They place where a useful choice has to happen. They
are not candidates for "the scripted policy".

| Probe | Behaviour |
| --- | --- |
| `probe_one_move` | One step towards the bed at the start, then WAIT |
| `probe_walk_to_bed` | Walk to the bed at the start, then WAIT. Never interact |
| `probe_sleep_on_arrival` | Walk to the bed at the start, INTERACT once on arrival, then WAIT |
| `probe_one_timed_sleep` | Walk to the bed at the start, WAIT there, INTERACT once when energy first reaches 0.13 or less, then WAIT |

## Results on the study's held-out cohort

All values are measured. Each row covers 20 world episodes. W/T/L counts wins, ties and
losses against WAIT on the same start. "Ended by" counts the terminal cause: `energy`
and `health` are the two declared failures.

### L0_5_dual_resource

| Policy | Mean steps | Ended by | Extrinsic return | WAIT share | Steps vs WAIT, W/T/L | Mean | Median | Return vs WAIT, W/T/L | Mean | Median |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `wait` | 99.00 | energy 20 | 64.99 | 1.000 | 0/20/0 | +0.00 | +0.0 | 0/20/0 | +0.00 | +0.00 |
| `random` | 39.90 | energy 20 | 27.96 | 0.119 | 0/0/20 | -59.10 | -62.0 | 0/0/20 | -37.03 | -39.21 |
| `priority` | 1000.00 | cap 20 | 700.01 | 0.633 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +635.02 | +637.42 |
| `priority_home` | 1000.00 | cap 20 | 701.83 | 0.632 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +636.84 | +637.40 |
| `nearest` | 1000.00 | cap 20 | 694.60 | 0.646 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +629.61 | +633.03 |
| `priority_low` | 1000.00 | cap 20 | 590.94 | 0.615 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +525.95 | +525.45 |
| `priority_high` | 1000.00 | cap 20 | 785.61 | 0.613 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +720.62 | +723.82 |
| `sleep_only` | 176.85 | health 20 | 101.97 | 0.975 | 20/0/0 | +77.85 | +78.0 | 20/0/0 | +36.98 | +36.91 |
| `bed_camper` | 176.85 | health 20 | 139.81 | 0.000 | 20/0/0 | +77.85 | +78.0 | 20/0/0 | +74.82 | +75.00 |

| Policy | eval0 steps | eval0 return | eval1 steps | eval1 return |
| --- | ---: | ---: | ---: | ---: |
| `wait` | 99.00 | 64.99 | 99.00 | 64.99 |
| `random` | 36.60 | 25.58 | 43.20 | 30.34 |
| `priority` | 1000.00 | 700.96 | 1000.00 | 699.05 |
| `priority_home` | 1000.00 | 703.32 | 1000.00 | 700.34 |
| `nearest` | 1000.00 | 696.48 | 1000.00 | 692.73 |
| `priority_low` | 1000.00 | 593.66 | 1000.00 | 588.21 |
| `priority_high` | 1000.00 | 785.54 | 1000.00 | 785.68 |
| `sleep_only` | 176.90 | 101.99 | 176.80 | 101.96 |
| `bed_camper` | 176.90 | 139.89 | 176.80 | 139.73 |

Steps per world and episode. The letter gives the ending: `e` energy terminal, `h` health
terminal, `c` cap. "Cells to SLEEP" is the distance from the spawn cell to the bed,
counting a diagonal move as one. The last two columns are the stand-ins described below.

| Episode | World | Cells to SLEEP | `wait` | `random` | `priority` | `sleep_only` | `bed_camper` | `probe_one_timed_sleep` | `eps:wait:0.01` | `eps:sleep_on_bed:0.01` | `priority` return |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | eval0 | 3 | 99e | 35e | 1000c | 176h | 176h | 144e | 97e | 97e | 729.8 |
| 1 | eval1 | 3 | 99e | 36e | 1000c | 176h | 176h | 144e | 97e | 97e | 722.1 |
| 2 | eval0 | 2 | 99e | 37e | 1000c | 177h | 177h | 146e | 99e | 99e | 685.1 |
| 2 | eval1 | 1 | 99e | 60e | 1000c | 178h | 178h | 148e | 99e | 99e | 671.5 |
| 3 | eval0 | 3 | 99e | 38e | 1000c | 176h | 176h | 144e | 96e | 96e | 693.7 |
| 3 | eval1 | 3 | 99e | 38e | 1000c | 176h | 176h | 144e | 99e | 99e | 718.6 |
| 4 | eval0 | 1 | 99e | 35e | 1000c | 178h | 178h | 148e | 99e | 99e | 716.1 |
| 4 | eval1 | 1 | 99e | 48e | 1000c | 178h | 178h | 148e | 96e | 165e | 696.3 |
| 5 | eval0 | 4 | 99e | 36e | 1000c | 176h | 176h | 143e | 97e | 97e | 675.4 |
| 5 | eval1 | 6 | 99e | 37e | 1000c | 175h | 175h | 139e | 99e | 99e | 683.7 |
| 6 | eval0 | 1 | 99e | 39e | 1000c | 178h | 178h | 148e | 94e | 94e | 717.6 |
| 6 | eval1 | 4 | 99e | 61e | 1000c | 176h | 176h | 143e | 96e | 96e | 716.6 |
| 7 | eval0 | 2 | 99e | 36e | 1000c | 177h | 177h | 146e | 94e | 94e | 678.6 |
| 7 | eval1 | 2 | 99e | 45e | 1000c | 177h | 177h | 146e | 97e | 97e | 668.8 |
| 8 | eval0 | 1 | 99e | 37e | 1000c | 178h | 178h | 148e | 96e | 96e | 699.5 |
| 8 | eval1 | 1 | 99e | 37e | 1000c | 178h | 178h | 148e | 97e | 97e | 714.5 |
| 9 | eval0 | 3 | 99e | 36e | 1000c | 176h | 176h | 144e | 99e | 99e | 708.4 |
| 9 | eval1 | 1 | 99e | 35e | 1000c | 178h | 178h | 148e | 92e | 92e | 719.4 |
| 10 | eval0 | 2 | 99e | 37e | 1000c | 177h | 177h | 146e | 97e | 97e | 705.3 |
| 10 | eval1 | 4 | 99e | 35e | 1000c | 176h | 176h | 143e | 97e | 97e | 678.9 |

The four other capped variants are 1000c in every row.

### L1_full_observability

| Policy | Mean steps | Ended by | Extrinsic return | WAIT share | Steps vs WAIT, W/T/L | Mean | Median | Return vs WAIT, W/T/L | Mean | Median |
| --- | ---: | --- | ---: | ---: | --- | ---: | ---: | --- | ---: | ---: |
| `wait` | 99.00 | energy 20 | 64.99 | 1.000 | 0/20/0 | +0.00 | +0.0 | 0/20/0 | +0.00 | +0.00 |
| `random` | 36.00 | energy 20 | 25.15 | 0.113 | 0/0/20 | -63.00 | -63.0 | 0/0/20 | -39.84 | -39.69 |
| `priority` | 1000.00 | cap 20 | 688.61 | 0.594 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +623.62 | +619.18 |
| `priority_home` | 1000.00 | cap 20 | 691.46 | 0.583 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +626.47 | +619.51 |
| `nearest` | 1000.00 | cap 20 | 679.22 | 0.604 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +614.23 | +606.19 |
| `priority_low` | 1000.00 | cap 20 | 580.01 | 0.573 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +515.03 | +507.04 |
| `priority_high` | 1000.00 | cap 20 | 777.60 | 0.569 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +712.61 | +712.47 |
| `priority_extended` | 1000.00 | cap 20 | 600.57 | 0.371 | 20/0/0 | +901.00 | +901.0 | 20/0/0 | +535.58 | +531.05 |
| `sleep_only` | 176.50 | health 20 | 101.88 | 0.973 | 20/0/0 | +77.50 | +77.5 | 20/0/0 | +36.89 | +36.86 |
| `bed_camper` | 176.50 | health 20 | 139.53 | 0.000 | 20/0/0 | +77.50 | +77.5 | 20/0/0 | +74.54 | +74.64 |

| Policy | eval0 steps | eval0 return | eval1 steps | eval1 return |
| --- | ---: | ---: | ---: | ---: |
| `wait` | 99.00 | 64.99 | 99.00 | 64.99 |
| `random` | 35.60 | 24.91 | 36.40 | 25.39 |
| `priority` | 1000.00 | 681.41 | 1000.00 | 695.81 |
| `priority_home` | 1000.00 | 685.52 | 1000.00 | 697.40 |
| `nearest` | 1000.00 | 669.57 | 1000.00 | 688.87 |
| `priority_low` | 1000.00 | 570.53 | 1000.00 | 589.49 |
| `priority_high` | 1000.00 | 770.37 | 1000.00 | 784.83 |
| `priority_extended` | 1000.00 | 599.12 | 1000.00 | 602.02 |
| `sleep_only` | 176.50 | 101.85 | 176.50 | 101.90 |
| `bed_camper` | 176.50 | 139.54 | 176.50 | 139.52 |

| Episode | World | Cells to SLEEP | `wait` | `random` | `priority` | `sleep_only` | `bed_camper` | `probe_one_timed_sleep` | `eps:wait:0.01` | `eps:sleep_on_bed:0.01` | `priority` return |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | eval0 | 2 | 99e | 34e | 1000c | 177h | 177h | 146e | 97e | 97e | 724.1 |
| 1 | eval1 | 2 | 99e | 36e | 1000c | 177h | 177h | 146e | 97e | 97e | 677.9 |
| 2 | eval0 | 2 | 99e | 37e | 1000c | 177h | 177h | 146e | 99e | 99e | 649.3 |
| 2 | eval1 | 4 | 99e | 36e | 1000c | 176h | 176h | 143e | 99e | 99e | 714.3 |
| 3 | eval0 | 1 | 99e | 37e | 1000c | 178h | 178h | 148e | 96e | 96e | 714.1 |
| 3 | eval1 | 1 | 99e | 38e | 1000c | 178h | 178h | 148e | 99e | 99e | 713.8 |
| 4 | eval0 | 3 | 99e | 34e | 1000c | 176h | 176h | 144e | 99e | 99e | 704.1 |
| 4 | eval1 | 2 | 99e | 37e | 1000c | 177h | 177h | 146e | 96e | 96e | 688.2 |
| 5 | eval0 | 3 | 99e | 37e | 1000c | 176h | 176h | 144e | 97e | 97e | 645.8 |
| 5 | eval1 | 2 | 99e | 38e | 1000c | 177h | 177h | 146e | 99e | 99e | 636.1 |
| 6 | eval0 | 1 | 99e | 34e | 1000c | 178h | 178h | 148e | 94e | 144e | 655.3 |
| 6 | eval1 | 4 | 99e | 36e | 1000c | 176h | 176h | 143e | 96e | 96e | 727.7 |
| 7 | eval0 | 3 | 99e | 36e | 1000c | 176h | 176h | 144e | 94e | 94e | 667.5 |
| 7 | eval1 | 3 | 99e | 36e | 1000c | 176h | 176h | 144e | 97e | 97e | 729.6 |
| 8 | eval0 | 5 | 99e | 37e | 1000c | 175h | 175h | 141e | 96e | 96e | 674.6 |
| 8 | eval1 | 5 | 99e | 37e | 1000c | 175h | 175h | 141e | 97e | 97e | 721.8 |
| 9 | eval0 | 2 | 99e | 36e | 1000c | 177h | 177h | 146e | 99e | 99e | 677.6 |
| 9 | eval1 | 5 | 99e | 35e | 1000c | 175h | 175h | 141e | 92e | 92e | 668.6 |
| 10 | eval0 | 6 | 99e | 34e | 1000c | 175h | 175h | 139e | 97e | 97e | 701.8 |
| 10 | eval1 | 1 | 99e | 35e | 1000c | 178h | 178h | 148e | 97e | 97e | 680.1 |

The five other capped variants are 1000c in every row.

On L1 the shaping terms paid `priority` 10.43 per episode on average, `bed_camper`
17.72 and WAIT 0.11 (measured). None of that is in the returns above.

### On the study's decision rule

The rule needs every trained seed to exceed the whole baseline range, and the mean paired
margin to exceed twice the sample SD across training seeds. A scripted policy has no
training seeds, so the second half does not apply. On the rule's measure, `priority`
scored 1000.00 against WAIT's 99.00 in each of the ten episodes on both levels, a margin
of +901.00 steps. On return the margin was +635.02 on L0_5 and +623.62 on L1.

### Actions taken, legality and what changed state

Counts over all 20 held-out world episodes (measured). A legality share is the fraction
of live decisions at which the action was legal. "A move" is the mean over the eight
moves.

| Level | Policy | Decisions | WAIT | Moves | INTERACT | Interactions that succeeded | INTERACT with no effect | WAIT legal | A move legal | INTERACT legal |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| L0_5 | `wait` | 1980 | 1980 | 0 | 0 | none | 0 | 1.000 | 0.912 | 0.000 |
| L0_5 | `random` | 798 | 95 | 692 | 11 | SLEEP 5 | 6 | 1.000 | 0.864 | 0.107 |
| L0_5 | `priority` | 20000 | 12653 | 5207 | 2140 | SLEEP 1150, EAT 502, WORK 301, DOCTOR 187 | 0 | 1.000 | 0.889 | 0.755 |
| L0_5 | `sleep_only` | 3537 | 3449 | 48 | 40 | SLEEP 40 | 0 | 1.000 | 0.901 | 0.530 |
| L0_5 | `bed_camper` | 3537 | 0 | 48 | 3489 | SLEEP 3489 | 0 | 1.000 | 0.889 | 0.987 |
| L1 | `wait` | 1980 | 1980 | 0 | 0 | none | 0 | 1.000 | 0.850 | 0.000 |
| L1 | `random` | 720 | 81 | 628 | 11 | SOCIALIZE 1 | 10 | 1.000 | 0.875 | 0.164 |
| L1 | `priority` | 20000 | 11880 | 5959 | 2161 | SLEEP 1154, EAT 510, WORK 307, DOCTOR 190 | 0 | 1.000 | 0.828 | 0.747 |
| L1 | `priority_extended` | 20000 | 7426 | 9170 | 3404 | DRINK_WATER 1768, SLEEP 904, WORK 205, DOCTOR 202, COOK 104, BRUSH_TEETH 102, CLEAN_HOUSE 40, SHOWER 36, LAUNDRY 32, EAT 10, MEDITATE 1 | 0 | 1.000 | 0.860 | 0.654 |
| L1 | `sleep_only` | 3530 | 3433 | 57 | 40 | SLEEP 40 | 0 | 1.000 | 0.809 | 0.536 |
| L1 | `bed_camper` | 3530 | 0 | 57 | 3473 | SLEEP 3473 | 0 | 1.000 | 0.772 | 0.986 |

Every move changed the agent's position, because blocked moves are masked. The scripted
policies never took an INTERACT that had no effect. The uniform baseline did: 6 of 11 on
L0_5 and 10 of 11 on L1 changed nothing except the 0.05 energy they cost.

Mean change per step under `priority` on L0_5, drains included (measured). The L1 values
differ from these by at most 0.02 energy.

| Action | Count | Energy | Health | Satiation | Money | Mood |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| WAIT | 12653 | -0.0100 | -0.0040 | -0.0080 | 0.00 | -0.0061 |
| Move | 5207 | -0.0305 | -0.0043 | -0.0179 | 0.00 | -0.0064 |
| INTERACT on SLEEP | 1150 | +0.4138 | -0.0041 | -0.0080 | 0.00 | +0.0934 |
| INTERACT on EAT | 502 | -0.1100 | -0.0040 | +0.3920 | -5.00 | +0.0436 |
| INTERACT on WORK | 301 | -0.3604 | -0.0042 | -0.0079 | +21.58 | -0.1063 |
| INTERACT on DOCTOR | 187 | -0.1607 | +0.3956 | -0.0080 | -20.00 | -0.0064 |

Under WAIT alone, a step changes energy by −0.0101 and health by −0.0041 on average.
Energy reaches zero at step 99 with health at 0.60 and satiation at 0.21.

## Where the useful choices occur

### The probes

Measured on the held-out cohort, against WAIT on the same starts. The discounted column
uses the learner's `gamma` of 0.99 from the first step of the episode. WAIT's discounted
return from the start is 45.03.

| Policy | L0_5 mean steps | L0_5 steps vs WAIT | L0_5 return vs WAIT | L0_5 discounted vs WAIT | L1 mean steps | L1 steps vs WAIT | L1 return vs WAIT | L1 discounted vs WAIT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `probe_one_move` | 97.00 | -2.00 | -1.61 | -0.87 | 97.00 | -2.00 | -1.61 | -0.87 |
| `probe_walk_to_bed` | 94.85 | -4.15 | -3.60 | -1.97 | 94.10 | -4.90 | -4.25 | -2.33 |
| `probe_sleep_on_arrival` | 100.85 | +1.85 | +1.62 | +0.86 | 101.10 | +2.10 | +1.88 | +1.00 |
| `probe_one_timed_sleep` | 145.40 | +46.40 | +22.16 | +6.73 | 144.60 | +45.60 | +21.63 | +6.49 |
| `sleep_only` | 176.85 | +77.85 | +36.98 | +10.83 | 176.50 | +77.50 | +36.89 | +10.85 |
| `bed_camper` | 176.85 | +77.85 | +74.82 | +26.36 | 176.50 | +77.50 | +74.54 | +26.29 |
| `priority` | 1000.00 | +901.00 | +635.02 | +24.57 | 1000.00 | +901.00 | +623.62 | +24.33 |
| `priority_high` | 1000.00 | +901.00 | +720.62 | +29.98 | 1000.00 | +901.00 | +712.61 | +30.01 |

Each probe lost or won on all 20 starts of each level. What the table shows (measured):

- **One move costs two steps of life.** It lost in 20 of 20 starts on both levels. That
  matches the median difference of −2 steps the study reported for its trained L0_5
  policies.
- **Walking to the bed without sleeping only costs.** About two steps of life per cell.
- **A SLEEP at full energy barely pays.** It returns the cost of the walk and little
  more, because energy is capped at 1.0.
- **One SLEEP at low energy is worth about 46 steps.** That is the first useful choice:
  be on the bed and INTERACT when energy is low.
- **Sleeping alone ends at about 177 steps.** Every `sleep_only` and `bed_camper`
  episode ended on the health terminal between steps 175 and 178. Going further needs
  WORK, then DOCTOR and EAT. That is the second useful choice.
- **The full strategy reaches the cap.**

### Timing and the size of the reward signal

Measured on the held-out cohort. `priority` waits in place until a rule fires, so up to
that step its state is the same as WAIT's. The table compares the discounted extrinsic
return-to-go from that shared state.

| Level | Policy | First step that is not WAIT | Energy then | Return-to-go, policy | Return-to-go, WAIT | Gap |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| L0_5 | `priority` | 70 to 75 | 0.25 | 60.49 | 8.41 | +52.07 |
| L0_5 | `priority_low` | 70 to 85 | 0.19 | 53.54 | 6.07 | +47.48 |
| L0_5 | `priority_high` | 50 | 0.50 | 68.74 | 19.19 | +49.56 |
| L0_5 | `sleep_only` | 70 to 85 | 0.19 | 30.47 | 6.07 | +24.40 |
| L1 | `priority` | 70 to 75 | 0.26 | 59.95 | 8.54 | +51.42 |
| L1 | `priority_low` | 70 to 85 | 0.21 | 53.40 | 6.59 | +46.81 |
| L1 | `priority_high` | 50 | 0.50 | 68.79 | 19.19 | +49.60 |
| L1 | `sleep_only` | 70 to 85 | 0.21 | 30.71 | 6.59 | +24.12 |

- The extrinsic reward is a fixed function of energy and health. Given the state it has
  no noise (read). Under WAIT it averages 0.656 per step and falls from 1.00 to 0.32
  before the terminal step (measured).
- From the first step of an episode, `priority` is worth 69.59 discounted against
  WAIT's 45.03 on L0_5, and 69.36 on L1. The gap is about 55% of WAIT's value
  (measured).
- At the step where `priority` first leaves WAIT, the gap is about 52 against a WAIT
  value of about 8.5 (measured).
- A single move away from WAIT, followed by WAIT, lowers the discounted return from the
  start by 0.87, about 2% of its value (measured).
- The discount does not hide the benefit. It does change the ranking. From the start,
  `bed_camper` is worth 71.39 on L0_5, more than `priority`'s 69.59, although
  `bed_camper` dies at step 177 and `priority` reaches the cap. `priority_high` is worth
  75.01 (measured). The reward pays for holding energy high on every step, and at
  `gamma` 0.99 a death 177 steps away weighs little (inferred).

### Layout, visibility and time to reach the bed

All measured on the 20 held-out starts of each level, unless marked.

| Level | Affordance | Cells from spawn: min | Median | Max |
| --- | --- | ---: | ---: | ---: |
| L0_5 | SLEEP | 1 | 2 | 6 |
| L0_5 | EAT | 1 | 2.5 | 6 |
| L0_5 | WORK | 1 | 3 | 5 |
| L0_5 | DOCTOR | 1 | 3 | 6 |
| L1 | SLEEP | 1 | 2.5 | 6 |
| L1 | EAT | 1 | 3.5 | 7 |
| L1 | WORK | 1 | 3 | 6 |
| L1 | DOCTOR | 1 | 3 | 5 |

- **Layout.** All 20 starts on each level are distinct. `priority` reached the cap from
  every one. No start made the strategy infeasible.
- **Time.** The bed is at most six cells away. Six moves cost 0.18 energy (read), and a
  waiting agent has 99 steps before energy runs out.
- **Visibility.** Every quantity the policies use is in the observation. The policies
  decoded meters, money and affordance offsets with a largest error of 1.8e-6.
- **Legality.** INTERACT is illegal everywhere except on an affordance. An agent that
  only waits never has INTERACT among its legal actions (0.000 of decisions).
- **On the training roster.** `priority` also reached the cap in all 16 world episodes
  on each level. `priority_low` lost one of 16 on L1: world `w4`, episode 2, bed six
  cells from spawn, health terminal at step 559. The lower thresholds leave less slack
  on the 8×8 grid.

### The trained policies, reproduced without checkpoints

This check was added after the held-out results were seen. The evaluator draws its
exploration noise from the evaluation seed, the world ID, the episode sequence and the
decision index (read,
[`action_selection.py`](../../src/townlet/exploration/action_selection.py)). The network
only supplies the greedy action. So a fixed greedy rule can stand in for a network. Two
stand-ins ran on the held-out cohort at the declared exploration of 0.01:

- `eps:wait:0.01`: the greedy action is always WAIT.
- `eps:sleep_on_bed:0.01`: INTERACT when standing on the bed, otherwise WAIT.

| Level | Stand-in | Mean steps | Extrinsic return | WAIT share | Low-energy steps | SLEEP per decision | Study's trained policies |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| L1 | `eps:wait:0.01` | 96.85 | 63.6968392893672 | 0.9865771812080537 | 357 | 0.0 | Equal on all five values for seeds 42, 43 and 44 |
| L0_5 | `eps:sleep_on_bed:0.01` | 100.3 | 66.34049347732216 | 0.9521435692921236 | 351 | 0.034396809571286144 | Equal on all five values for seed 42. Equal length for seed 43 and equal low-energy steps for seed 44 |
| L0_5 | `eps:wait:0.01` | 96.85 | 63.70 | 0.987 | 357 | 0.0 | Equal for no seed |
| L1 | `eps:sleep_on_bed:0.01` | 99.35 | 65.56 | 0.974 | 351 | 0.013 | Equal for no seed |

All measured. What follows:

- **L1.** The three trained policies behaved exactly like WAIT plus the 1% noise on this
  cohort. The study's shortfall of 2.15 steps is the cost of that noise: 14 losses and 6
  ties against WAIT, with a median of −2 (measured). The three seeds gave identical
  results because the noise does not depend on the checkpoint (inferred).
- **L0_5, seed 42.** The trained policy behaved exactly like "sleep when on the bed,
  otherwise WAIT". The stand-in shows the study's one win, six ties and 13 losses and its
  165-step case with 69 SLEEPs (measured). That case is `eval1` episode 4, where the bed
  is one cell from the spawn. A random move put the agent on the bed and it stayed
  (measured for the stand-in, inferred for the checkpoint).
- **L0_5, seeds 43 and 44.** They differ from the stand-in in detail: 10 SLEEPs in place
  of 69, and 158 steps in place of 165 (read from the study).
- **Neither stand-in ever walks to the bed on its own.** Matching the trained results
  needs no navigation at all (measured).

### What exploration meets around WAIT

This table was also added after the held-out results. It uses the training roster (`w0`
to `w7`, seed 42), 25 episodes per world, 200 world episodes per row. The evaluator's
sampler picks a uniformly random legal action with the given probability and otherwise
follows the fixed greedy rule. All values are measured.

| Level | Greedy rule | Epsilon | Mean steps | Longest | Episodes longer than 99 | Episodes with a SLEEP | Episodes with a SLEEP below 0.3 energy | INTERACT taken | With no effect | On another affordance |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| L0_5 | none | 1.0 | 39.20 | 86 | 0 | 23 | 12 | 89 | 41 | 13 |
| L0_5 | WAIT | 0.5 | 54.47 | 96 | 0 | 12 | 4 | 59 | 32 | 12 |
| L0_5 | WAIT | 0.2 | 74.29 | 116 | 3 | 3 | 1 | 26 | 21 | 1 |
| L0_5 | WAIT | 0.05 | 92.17 | 149 | 3 | 3 | 0 | 11 | 7 | 0 |
| L0_5 | WAIT | 0.01 | 97.61 | 99 | 0 | 0 | 0 | 0 | 0 | 0 |
| L0_5 | sleep on bed | 0.5 | 58.78 | 125 | 2 | 40 | 14 | 183 | 37 | 13 |
| L0_5 | sleep on bed | 0.2 | 79.89 | 168 | 21 | 25 | 14 | 316 | 21 | 1 |
| L0_5 | sleep on bed | 0.05 | 95.28 | 176 | 13 | 13 | 3 | 365 | 7 | 0 |
| L0_5 | sleep on bed | 0.01 | 98.42 | 178 | 2 | 2 | 1 | 211 | 0 | 0 |
| L1 | none | 1.0 | 35.43 | 61 | 0 | 9 | 2 | 192 | 98 | 82 |
| L1 | WAIT | 0.5 | 51.98 | 117 | 1 | 4 | 1 | 148 | 81 | 59 |
| L1 | WAIT | 0.2 | 74.05 | 138 | 6 | 7 | 3 | 72 | 32 | 28 |
| L1 | WAIT | 0.05 | 91.64 | 135 | 1 | 1 | 0 | 19 | 9 | 8 |
| L1 | WAIT | 0.01 | 97.61 | 99 | 0 | 0 | 0 | 0 | 0 | 0 |
| L1 | sleep on bed | 0.5 | 54.73 | 138 | 5 | 17 | 8 | 220 | 83 | 61 |
| L1 | sleep on bed | 0.2 | 77.56 | 171 | 16 | 26 | 7 | 296 | 34 | 30 |
| L1 | sleep on bed | 0.05 | 92.89 | 174 | 6 | 6 | 0 | 253 | 9 | 8 |
| L1 | sleep on bed | 0.01 | 99.13 | 178 | 4 | 4 | 3 | 279 | 0 | 0 |

- **Exploring around WAIT shortens life at every rate.** The mean is below WAIT's 99 in
  17 of the 18 rows. The one exception is 99.13.
- **A SLEEP at low energy is rare.** Under uniform random actions it occurred in 12 of
  200 world episodes on L0_5 and 2 of 200 on L1. Around WAIT at 0.01 it did not occur.
- **On L1 a random INTERACT is usually bad.** Of 192, 98 did nothing but cost energy, 82
  used an affordance that lowers energy and 12 were SLEEPs.
- **Knowing to sleep on the bed is not enough.** With that rule, episodes longer than 99
  steps appear, up to 21 of 200. The mean still stays near or below 99, because the rule
  does not take the agent to the bed.

## Answers

**Can a purposeful legal strategy beat WAIT on these levels, and by how much?** Yes, on
both (measured). `priority` beat WAIT on 20 of 20 matched starts on each level, by 901
steps on the study's measure and by 635.02 (L0_5) and 623.62 (L1) on extrinsic return.
Every pre-declared variant that serves health also reached the cap on all 20. Sleeping
alone beat WAIT by about 78 steps on all 20.

**Is WAIT near-optimal by construction?** No (measured). Each construction the question
names can be ruled out:

- The cap does not arrive first. Energy kills a waiting agent at step 99 of 1,000.
- Interaction costs do not outweigh the benefits. One SLEEP at low energy adds about 46
  steps.
- The reward does distinguish. Return follows survival: 64.99 for WAIT, about 102 to
  140 for sleeping alone and about 580 to 786 for the full strategy.
- The bed is reachable in time and it is visible.

**Do layout, visibility or timing make the strategy infeasible in some worlds?** Not in
any of the 20 held-out or 16 training-roster starts per level for `priority` (measured).
One `priority_low` episode failed on L1's training roster, so low thresholds are not
safe everywhere on the larger grid.

**Is there a learnable signal?** The return difference is large and noise-free: +24.6
discounted from the start against a WAIT value of 45.0, and about +52 against 8.5 at the
step where the strategy first departs (measured). The difference is not visible one step
at a time. From WAIT, each single move is a loss of 0.87 discounted, and the gain
appears only after one to six moves in the right direction and an INTERACT on the bed at
low energy (measured). Whether the declared learner can find that sequence was not
tested here.

**Does the evidence favour "the levels do not reward the strategy" or "the learner does
not discover it"?** The first is ruled out for the declared measure and the extrinsic
return (measured). The second is consistent with everything here, and was not tested
directly (inferred).

## Candidate causes, ranked by the evidence

No change to a level or a reward is proposed. These are the candidates the evidence
supports, strongest first.

1. **The trained policies never learned to go to the bed.** Stand-ins with no
   navigation reproduce the L1 results exactly for all three seeds and the L0_5 result
   exactly for seed 42 (measured). This describes what is missing. It does not say why.
2. **The first payoff needs a sequence, and every prefix of it is a loss.** One move
   costs two steps of life, a walk to the bed costs more, and only a SLEEP at low energy
   pays (measured). INTERACT is never legal for an agent that waits where it spawned
   (measured). Around a WAIT-greedy policy, exploration shortened life at every rate
   tried, and a low-energy SLEEP occurred in 6% of uniformly random L0_5 episodes and 1%
   on L1 (measured).
3. **Epsilon decays per episode, and short episodes spend it fast.** With the same
   500,000 transitions, the L0_5 and L1 runs ended near epsilon 0.015 after about 830 to
   850 batch episodes, while the L0_0 runs ended near 0.51 after about 135 (read from the
   study). The levels where the agent dies early get the least exploration per transition
   (inferred). Not tested here.
4. **L1 adds affordances that make a random INTERACT look bad.** SLEEP is the only one
   of 14 that raises energy. Half of the random INTERACTs did nothing (measured). This
   fits L1 learning less than L0_5, where seed 42 at least sleeps on the bed (inferred).
5. **The discounted reward favours holding energy high over surviving long.** From the
   start, `bed_camper` is worth more than `priority` at `gamma` 0.99 (measured). This
   would matter only after a policy has found the bed. It cannot explain policies that
   never sleep (inferred).
6. **Money is nearly invisible in scale.** It enters the observation divided by 999,999,
   so earning a wage moves the input by about 0.00002 (read and measured). The scripted
   policy decodes it exactly. Whether a network can use it is untested. It matters only
   for the WORK, DOCTOR and EAT part of the strategy, beyond step 177 (inferred).
7. **Training budget.** Untested here.

Ruled out as causes by measurement: unreachable or invisible affordances, layouts that
make the strategy infeasible, a cap that arrives before a waiting agent dies, and a
reward that does not separate the strategy from WAIT.

## Other things worth knowing

- **Nothing here suggests the study's evaluation is wrong.** The harness reproduces its
  baselines to the last digit and its trained results through the stand-ins (measured).
- **The L0_5 pass on episode length rests on one start where the bed is next to the
  spawn.** Seven of the 20 L0_5 starts have the bed one cell away. The stand-in reached
  it in one of them (measured). This agrees with the study's own follow-up.
- **L1 is trained on a different reward from L0_5.** L1 inherits the pack's two shaping
  terms. L0_5 declares `shaping: []` (read). `completed_sleep` pays for sleeping at any
  energy, which rewards `bed_camper` most (measured: 17.72 per episode).
- **The success rate cannot rise on these levels.** No terminal declares a success
  outcome, and reaching the cap is not a terminal (read).
- **The L0_5 observation carries ten empty affordance slots** for affordances the level
  does not deploy, and `day_phase` although `active_temporal` is false (read).
- **`priority_extended` scored lower on return than `priority`** (600.57 against 688.61
  on L1) while also reaching the cap. It made 1,193 decisions below 0.2 energy against
  514 for `priority`, and used DRINK_WATER 1,768 times (measured).

## Limits

- **No learner was run.** Whether DQN with this budget, exploration and replay can find
  the strategy is the open question. The candidate causes about discovery are inferred.
- **The intrinsic reward was not measured.** Training adds a curiosity term. Its size
  and noise relative to the extrinsic reward are unknown here.
- **The scripted policy shows the strategy exists, not that it is optimal.** Returns
  ranged from 580 to 786 across the variants that reached the cap. No variant was tuned.
- **A hand author knows things a learner must find.** The policies use declared costs,
  requirements and the grid size. They read the same observation as the agent, but they
  did not have to learn what it means.
- **Whether the network can represent the policy was not tested**, including whether it
  can read money at its declared scale.
- **Small cohorts.** Twenty held-out world episodes per level and 16 on the training
  roster, from two seeds. The margins are large and the same in every episode, but
  untested layouts could still fail.
- **The stand-ins match on this cohort only.** They equal the recorded aggregates and
  the study's per-case description. They are not the checkpoints.
- **The comment that EAT is not strictly required was not tested.**
- **CPU only.** Nothing was run on CUDA.

## Next investigation step

The levels can stay as they are for the next step. The question that remains is on the
learner's side. Three checks would separate the candidates above, each with the original
levels and learner as the control:

1. **Can the declared network represent the strategy?** Fit the declared brain to
   `priority`'s actions on training-roster worlds, with no reinforcement learning, and
   evaluate it on a fresh held-out cohort. Success rules out the observation and the
   network, including money's scale. Failure isolates them.
2. **Does the learner meet the useful sequence in training?** From the study's training
   databases, which were not available here, count SLEEPs by energy and by training
   episode, and the epsilon at each. This tests candidates 2 and 3 without new training.
3. **Does exploration alone change the outcome?** Train with one change to the
   exploration schedule and nothing else. Declare the cohorts, measures and rule first,
   as the issue's third item asks.

For any of these, the scripted results give three reference marks to declare in advance:
99 steps for WAIT, about 177 for a policy that has solved energy but not health, and
1,000 for one that has solved both. Report the greedy and the declared exploration
settings side by side, as the issue's fourth item asks, and report results per seed,
world and episode.

**Check 1 has been run (17 December 2026).** It is written up in
[teaching-quality-213-representation.md](teaching-quality-213-representation.md). No run
passed its declared rule (measured). Fitted on 1,280 training-roster world episodes with
money as declared, the network went to the bed, slept and reached the cap in 11 to 14 of
40 held-out world episodes per seed, and its choices did not depend on the money input.
With the money input rescaled inside the script it reached the cap in 27 to 36 of 40.
The check ran no reinforcement learning and says nothing about what the learner would
find.

**Checks 2 and 3 are complete (19 December 2026 UTC).** The
[read-only check](teaching-quality-213-training.md#the-original-study-records)
found successful SLEEPs in both levels' training histories. The earlier
records cannot establish how often energy was low at the time. The
[six-run experiment](teaching-quality-213-training.md#results) recorded one
training world directly. Slower decay increased episodes with a SLEEP below
0.3 energy in all three seeds. The treatment counts were 28, 32 and 16,
so seed 44 fell below the threshold of 20. Every final greedy policy waited
throughout the fresh evaluation, giving the declared result C.
