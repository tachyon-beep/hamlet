# Lean learning check: protocol (fixed before the real run)

**Questions.**
- **Q1:** does a trained agent beat a constant policy and a uniform-random legal policy by more than seed-to-seed noise?
- **Q2:** does L0_0's world with its own drive behave measurably differently from the same world with L0_5's `drive.yaml`? An absent contrast is a finding.

**System under test.**
- The tree at `--repo` with the shipped `configs/default_curriculum`; its HEAD is stamped into `results.json`.
- Each arm runs on a copy at `<out>/<arm>/seed<N>/pack`. The only edit is `run.identity.seed`.
- The A/B treatment copy also has L0_5's `drive.yaml` copied over L0_0's.
- Training uses `DemoRunner`, the object `run_demo.py` builds.
- Evaluation uses `evaluate_policy`, the core of `scripts/evaluate_policy.py`. The harness wrappers reproduce its summary bitwise: this was checked against the stock script.

**Arms.**
- Q1 arms: `L0_0_minimal`, `L0_5_dual_resource`, `L1_full_observability`.
- A/B: the control is the `L0_0_minimal` arm itself; the treatment is `L0_0_drive_L0_5`.
- **Seeds** 42, 43, 44 (42 is shipped), so 12 training runs. The evaluation seed is the declared 1042.

**Training budget per run.**
- A run stops at whichever comes first: **1000 batch episodes** (the shipped ε reaches 0.01 at about 920) or **500,000 world steps** (`max_environment_steps`).
- Either cap may bind. Once agents survive, an episode costs up to 8,000 world steps. The step cap then binds after about 60–100 episodes, with training ε still high (L0_0 reached greedy survival of about 880 after 14 episodes at ε 0.93).
- The step cap therefore equalises *experience*, not episodes or ε, across arms. `results.md` prints episodes done and final ε for every run.

**Evaluation.**
- Each final checkpoint gets 10 episodes × 8 worlds, capped at `time_limit` (1000).
- *trained*: the declared view (greedy_eval, ε 0.01, extrinsic metric).
- *random*: the evaluator's `epsilon` override at 1.0, which is uniform over the legality mask.
- *wait*: ε 0, with every selected action replaced by WAIT.
- Baselines use each seed's own pack and checkpoint. The illegal-action count must be 0.

**Metrics** (one value per world-episode, averaged to one number per seed):
- *Return*: the declared extrinsic metric.
- *Survival*: steps.
- *Terminal outcomes*. In `learning-check-v2`, success and failure rates each
  use all world episodes as the denominator. Caps contribute to neither
  numerator. The original check counted every terminal as a death. The
  original survival levels declared only failure terminals.
- *A/B primary*: **low-energy exposure**, the fraction of live steps with pre-action energy below 0.2, the treatment drive's own crisis threshold.
  - Delirium predicts that the control explores instead of sleeping as energy falls, so it spends more time below 0.2.
  - Exposure is defined for every policy.
  - Secondary metrics include SLEEP rate when low (undefined if never low), energy at SLEEP, survival and the two outcome rates.
  - Training-time world survival, from `metrics.db` (first vs last 10% of episodes), is printed beside them, because the drive acts through training while evaluation is greedy.

**Noise and pass conditions** (computed by `run.py`). The unit is the training seed, n = 3; world-episodes within one checkpoint are not independent.
- **Q1, per level, on return** (survival reported under the same rule):
  - Take the best baseline: whichever of random and wait has the higher seed-mean.
  - Compute d_s = trained_s − best_s.
  - **PASS** when every seed's trained mean exceeds the best baseline's per-seed maximum and mean(d) > 2·SD(d). This is stricter than a one-sided paired t-test at 5%, which needs 1.69·SD.
  - Each level gets its own verdict.
- **Q2, per metric:** Δ = mean(control) − mean(treatment).
  - A contrast is **present** when the per-seed ranges do not overlap and |Δ| > 2 × pooled seed SD.
  - Direction and size are reported either way.

**Run.**
```sh
OMP_NUM_THREADS=1 python scripts/learning_check/run.py --repo . --out path/to/results --gpus "" --jobs 12
```
- Run from the repository root with a Python environment that can import Townlet and its dependencies. The orchestrator uses the standard library. Workers use the orchestrator's interpreter by default, or the interpreter given to `--python`.
- The measurement defaults follow this protocol. Each job trains one arm and seed before evaluating its three policies. `--jobs` defaults to one. The 2026-12-13 results were produced on CPU with 12 concurrent jobs.
- Each output directory is bound to one experiment, and a re-run with different settings is refused.
- Re-running with the same `--out` resumes. A run without a `train_summary.json` is restarted from scratch, never trusted. That includes runs killed by the 8 h per-run timeout.
- Outputs: `results.json` (all values, per seed, timings) and `results.md`.
