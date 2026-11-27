# BaC execution preflight — routine EF400 propagation

Current66 tasks/55 interfaces are unchanged. Root-authorized EF400 raises known actual324 floor without compression. Parent metadata `475c387e99bcc30b5a2c99fd7d9a570df16e0f6b37a4a0bb3797c6433840cc10` and66 original own briefs archived at `/workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/archives/pre-EF400-475c387e99bc`. No new task, source path, interface, dependency, test assertion or approved artifact changed.

Wave02 source `ac8f0f9c3c38cd77f533accc5c9259fe4abfc252`, tested/final tree `3d1d21cff5abdf60b630f97da0cdb09bf8ccd036` is released after5848 full passes plus required review/owner/static evidence. Eight packages are fully released; intermediate prefix commits were not independently full-qualified. T03 is active after metadata HEAD049e305df42392373a52c9eb76552abbd74a5b2b, current actual5/3845, with guard/final owner pending. Whole-BaC acceptance remains owed.

## All66 current worker/reviewer inventory checks

| Task | Files/lines | Context and status | Dependencies |
|---|---:|---|---|
| T01 | 3/1750 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed |  |
| T02 | 4/2250 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed | T01 |
| T18a | 5/3500 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed | T02 |
| T03 | 5/4600 | PASS matching worker/reviewer core; ACTIVE_IMPLEMENTATION; one ternary guard fix pending; final owner168 running; NOT_COMPLETE | T02,T18a |
| T08 | 3/780 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed | T02 |
| T03a | 5/2800 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T03,T08 |
| T04 | 3/2200 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T03 |
| T05 | 4/3450 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T04 |
| T06 | 4/2400 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T05 |
| T07 | 4/760 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T05 |
| T08a | 4/900 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed | T08 |
| T09 | 4/2354 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed | T08 |
| T10 | 4/1900 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T03a,T08 |
| T11 | 4/2050 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T10 |
| T18 | 4/3180 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed | T02 |
| PW01 | 5/2700 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T03,T18a,T08,T18 |
| T12 | 5/2750 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T11,PW01 |
| T13 | 4/2250 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T12,PW01 |
| T14 | 5/2600 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T13,PW01 |
| T09a | 4/3000 | PASS matching worker/reviewer core; FULLY_RELEASED_package_at_qualified_wave_or_prior_release; whole_BaC_final_acceptance_owed | T09 |
| T15 | 5/4880 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T08a,T09,T10,T11,T12,T13,T14,T09a |
| T16 | 3/4850 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T06,T15 |
| T17 | 5/2700 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T02,T16,PW01 |
| T18b | 5/2400 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T18a,PW01 |
| T18c | 5/2600 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T18a,PW01 |
| T19 | 5/3980 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T17,T18 |
| PW02 | 5/2300 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW01,T18,T18b,T18c |
| PW04 | 5/4950 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW02,T18,T18c,T19 |
| PW03 | 5/1850 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW04,T18b,T18c |
| PW05 | 5/2650 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW02,PW03,PW04 |
| PW06 | 5/2300 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW05,T03a |
| PW07 | 5/2300 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW06 |
| T18d | 5/2600 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T18,T18b,T18c,T19,PW05,PW06,PW07 |
| T18e | 5/4700 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T09,T18d,PW05,PW07,T09a |
| PW08a | 4/4850 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T18e,T19,PW07 |
| PW08 | 4/4850 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T18e,T19,PW07,PW08a |
| T18f | 3/4850 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T16,T18e,T19,PW08 |
| T20 | 5/1720 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T19 |
| T21 | 5/1900 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T20,PW01 |
| T22 | 3/2700 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T09,T18e,T21 |
| T23 | 3/4850 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T16,T18f,T19,T20,T21,T22 |
| T24 | 4/1970 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T03,T23,PW08 |
| PW09 | 5/2420 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T24,PW07 |
| T25 | 5/4580 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T18,T19,T23,T24,PW09 |
| T26 | 5/3270 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T24,T25 |
| T27 | 5/3420 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T17,T26 |
| T28 | 3/2100 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T17,T27 |
| T29 | 4/3250 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T03,T28 |
| T30 | 4/4750 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T25,T28,T29 |
| PW10 | 5/3100 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T27,T30,PW09 |
| T31 | 5/3200 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T27,T30,PW10 |
| T32 | 4/1320 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T07,T31 |
| T33 | 4/1900 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T04 |
| T34 | 5/3400 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T26,T33 |
| PW12 | 5/3350 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW01,T22 |
| T35 | 5/2330 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T19,T34,PW12 |
| T36 | 4/2430 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T26,T35 |
| PW13 | 5/2750 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T18f,T23,PW12 |
| PW14 | 5/2850 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T26,PW10,PW12 |
| PW11 | 5/3150 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T35,T36,PW10,PW13,PW14 |
| PW15 | 5/4950 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T30,T23,PW12 |
| T37 | 4/3900 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T15,T16,T17,T18,T18a,T18b,T18c,T18d,T18e,T18f,T25,T30,T36,PW11,PW13,PW14,PW15 |
| T38 | 4/3750 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T26,T27,T28,T29,T30,T31,T32,T36,PW11,PW13,PW14,PW15 |
| T39 | 4/2450 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T34,T35,T36,PW11,PW13,PW14,PW15 |
| PW16 | 5/2700 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | PW11,PW13,PW14,PW15,T37,T38,T39 |
| T40 | 2/700 | PASS matching worker/reviewer core; waiting_on_reviewed_dependencies | T37,T38,T39,PW16 |

## Recomputed dependency/shared-source/semantic checks

66-node acyclic DAG,300 ordered mutation-sharing pairs,590 union pairs,55 unchanged producer/consumer contracts; no conflict.

| Pair | Shared file/access | Producer → consumer | Order |
|---|---|---|---|
| T01/T02 | src/townlet/config/brain_config.py modify/modify; src/townlet/config/training_v2_config.py modify/modify |  | PASS T01 -> T02 |
| T01/T18a | src/townlet/config/training_v2_config.py modify/read_only |  | PASS T01 -> T18a |
| T01/T03a | src/townlet/config/brain_config.py modify/read_only |  | PASS T01 -> T03a |
| T01/T17 | src/townlet/config/brain_config.py modify/read_only |  | PASS T01 -> T17 |
| T01/T21 | src/townlet/config/training_v2_config.py modify/read_only |  | PASS T01 -> T21 |
| T01/T29 | src/townlet/config/brain_config.py modify/read_only |  | PASS T01 -> T29 |
| T02/T18a | src/townlet/config/bac_options.py create/read_only; src/townlet/config/training_v2_config.py modify/read_only | options:T02→T18a | PASS T02 -> T18a |
| T02/T08 |  | options:T02→T08 | PASS T02 -> T08 |
| T02/T03a | src/townlet/config/brain_config.py modify/read_only |  | PASS T02 -> T03a |
| T02/T18 | src/townlet/config/bac_options.py create/read_only | options:T02→T18 | PASS T02 -> T18 |
| T02/PW01 | src/townlet/config/bac_options.py create/modify |  | PASS T02 -> PW01 |
| T02/T12 | src/townlet/config/bac_options.py create/read_only | options:T02→T12 | PASS T02 -> T12 |
| T02/T13 | src/townlet/config/bac_options.py create/read_only | options:T02→T13 | PASS T02 -> T13 |
| T02/T14 | src/townlet/config/bac_options.py create/read_only | options:T02→T14 | PASS T02 -> T14 |
| T02/T17 | src/townlet/config/bac_options.py create/read_only; src/townlet/config/brain_config.py modify/read_only | options:T02→T17 | PASS T02 -> T17 |
| T02/T18b | src/townlet/config/bac_options.py create/read_only |  | PASS T02 -> T18b |
| T02/T18c | src/townlet/config/bac_options.py create/read_only |  | PASS T02 -> T18c |
| T02/T21 | src/townlet/config/bac_options.py create/read_only; src/townlet/config/training_v2_config.py modify/read_only | options:T02→T21 | PASS T02 -> T21 |
| T02/T29 | src/townlet/config/brain_config.py modify/read_only |  | PASS T02 -> T29 |
| T18a/T03 | src/townlet/config/exploration_policy.py create/read_only | exploration_policy:T18a→T03 | PASS T18a -> T03 |
| T18a/T18 | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T18a/PW01 | src/townlet/config/bac_options.py read_only/modify; src/townlet/config/exploration_policy.py create/modify | exploration_policy:T18a→PW01 | PASS T18a -> PW01 |
| T18a/T12 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18a -> T12 |
| T18a/T13 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18a -> T13 |
| T18a/T14 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18a -> T14 |
| T18a/T17 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18a -> T17 |
| T18a/T18b | src/townlet/config/bac_options.py read_only/read_only; src/townlet/config/exploration_policy.py create/read_only | exploration_policy:T18a→T18b | PASS T18a -> T18b |
| T18a/T18c | src/townlet/config/bac_options.py read_only/read_only; src/townlet/config/exploration_policy.py create/read_only | exploration_policy:T18a→T18c | PASS T18a -> T18c |
| T18a/PW05 | src/townlet/config/exploration_policy.py create/read_only | exploration_policy:T18a→PW05 | PASS T18a -> PW05 |
| T18a/T18d | src/townlet/config/exploration_policy.py create/modify | exploration_policy:T18a→T18d | PASS T18a -> T18d |
| T18a/T18e | src/townlet/config/exploration_policy.py create/read_only | exploration_policy:T18a→T18e | PASS T18a -> T18e |
| T18a/PW08 | src/townlet/config/exploration_policy.py create/read_only |  | PASS T18a -> PW08 |
| T18a/T18f |  | exploration_policy:T18a→T18f | PASS T18a -> T18f |
| T18a/T21 | src/townlet/config/bac_options.py read_only/read_only; src/townlet/config/training_v2_config.py read_only/read_only |  | PASS T18a -> T21 |
| T18a/PW13 | src/townlet/config/exploration_policy.py create/read_only |  | PASS T18a -> PW13 |
| T18a/PW14 | src/townlet/config/exploration_policy.py create/read_only |  | PASS T18a -> PW14 |
| T18a/PW11 | src/townlet/config/exploration_policy.py create/modify |  | PASS T18a -> PW11 |
| T18a/PW16 | src/townlet/config/exploration_policy.py create/read_only |  | PASS T18a -> PW16 |
| T03/T03a |  | effective_run:T03→T03a | PASS T03 -> T03a |
| T03/T04 | src/townlet/universe/compiler.py modify/read_only |  | PASS T03 -> T04 |
| T03/T05 | src/townlet/universe/compiled.py modify/read_only; src/townlet/universe/compiler.py modify/read_only | effective_run:T03→T05 | PASS T03 -> T05 |
| T03/T06 |  | effective_run:T03→T06 | PASS T03 -> T06 |
| T03/PW01 | src/townlet/config/effective_run.py create/modify; src/townlet/config/exploration_policy.py read_only/modify |  | PASS T03 -> PW01 |
| T03/T16 |  | effective_run:T03→T16 | PASS T03 -> T16 |
| T03/T18b | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> T18b |
| T03/T18c | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> T18c |
| T03/PW05 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> PW05 |
| T03/T18d | src/townlet/config/exploration_policy.py read_only/modify |  | PASS T03 -> T18d |
| T03/T18e | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> T18e |
| T03/PW08 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> PW08 |
| T03/T18f |  | effective_run:T03→T18f | PASS T03 -> T18f |
| T03/T24 | src/townlet/config/effective_run.py create/read_only | effective_run:T03→T24 | PASS T03 -> T24 |
| T03/T26 |  | effective_run:T03→T26 | PASS T03 -> T26 |
| T03/T27 |  | effective_run:T03→T27 | PASS T03 -> T27 |
| T03/T29 | src/townlet/config/effective_run.py create/read_only; src/townlet/universe/compiled.py modify/modify | effective_run:T03→T29 | PASS T03 -> T29 |
| T03/T32 |  | effective_run:T03→T32 | PASS T03 -> T32 |
| T03/T36 | src/townlet/config/effective_run.py create/read_only | effective_run:T03→T36 | PASS T03 -> T36 |
| T03/PW13 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> PW13 |
| T03/PW14 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> PW14 |
| T03/PW11 | src/townlet/config/exploration_policy.py read_only/modify |  | PASS T03 -> PW11 |
| T03/T38 |  | effective_run:T03→T38 | PASS T03 -> T38 |
| T03/PW16 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T03 -> PW16 |
| T08/T03a | src/townlet/training/replay_contract.py create/read_only |  | PASS T08 -> T03a |
| T08/T08a | src/townlet/training/q_targets.py create/read_only |  | PASS T08 -> T08a |
| T08/T09 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T09 | PASS T08 -> T09 |
| T08/T10 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T10 | PASS T08 -> T10 |
| T08/T11 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T11 | PASS T08 -> T11 |
| T08/T12 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T12 | PASS T08 -> T12 |
| T08/T13 |  | replay_schema:T08→T13 | PASS T08 -> T13 |
| T08/T14 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T14 | PASS T08 -> T14 |
| T08/T15 | src/townlet/training/q_targets.py create/read_only; src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T15 | PASS T08 -> T15 |
| T08/T16 |  | replay_schema:T08→T16 | PASS T08 -> T16 |
| T08/T19 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T19 | PASS T08 -> T19 |
| T08/T25 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T25 | PASS T08 -> T25 |
| T08/T37 | src/townlet/training/replay_contract.py create/read_only | replay_schema:T08→T37 | PASS T08 -> T37 |
| T03a/T09 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS read_only_context |
| T03a/T10 | src/townlet/training/historical_checkpoint.py create/read_only; src/townlet/training/replay_contract.py read_only/read_only | approved_archive:T03a→T10 | PASS T03a -> T10 |
| T03a/T11 | src/townlet/training/historical_checkpoint.py create/read_only; src/townlet/training/replay_contract.py read_only/read_only | approved_archive:T03a→T11 | PASS T03a -> T11 |
| T03a/T12 | src/townlet/training/historical_checkpoint.py create/read_only; src/townlet/training/replay_contract.py read_only/read_only | approved_archive:T03a→T12 | PASS T03a -> T12 |
| T03a/T14 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T03a -> T14 |
| T03a/T15 | src/townlet/training/replay_contract.py read_only/read_only | approved_archive:T03a→T15 | PASS T03a -> T15 |
| T03a/T17 | src/townlet/config/brain_config.py read_only/read_only |  | PASS T03a -> T17 |
| T03a/T19 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T03a -> T19 |
| T03a/PW06 | src/townlet/training/historical_checkpoint.py create/read_only |  | PASS T03a -> PW06 |
| T03a/PW07 | src/townlet/training/historical_checkpoint.py create/read_only |  | PASS T03a -> PW07 |
| T03a/PW08a | src/townlet/training/checkpoint_utils.py read_only/modify |  | PASS T03a -> PW08a |
| T03a/T24 | src/townlet/training/checkpoint_utils.py read_only/modify | approved_archive:T03a→T24 | PASS T03a -> T24 |
| T03a/PW09 | src/townlet/training/checkpoint_utils.py read_only/modify |  | PASS T03a -> PW09 |
| T03a/T25 | src/townlet/training/replay_contract.py read_only/read_only | approved_archive:T03a→T25 | PASS T03a -> T25 |
| T03a/T26 | src/townlet/training/checkpoint_utils.py read_only/read_only | approved_archive:T03a→T26 | PASS T03a -> T26 |
| T03a/T27 | src/townlet/training/checkpoint_utils.py read_only/read_only | approved_archive:T03a→T27 | PASS T03a -> T27 |
| T03a/T28 | src/townlet/training/checkpoint_utils.py read_only/modify |  | PASS T03a -> T28 |
| T03a/T29 | src/townlet/config/brain_config.py read_only/read_only |  | PASS T03a -> T29 |
| T03a/T30 | src/townlet/training/checkpoint_utils.py read_only/read_only |  | PASS T03a -> T30 |
| T03a/T37 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T03a -> T37 |
| T03a/T38 |  | approved_archive:T03a→T38 | PASS T03a -> T38 |
| T04/T05 | src/townlet/universe/compiler.py read_only/read_only |  | PASS T04 -> T05 |
| T05/T06 | src/townlet/config/resolved_launch.py create/read_only | resolved_launch:T05→T06 | PASS T05 -> T06 |
| T05/T07 | src/townlet/config/resolved_launch.py create/read_only | resolved_launch:T05→T07 | PASS T05 -> T07 |
| T05/T29 | src/townlet/universe/compiled.py read_only/modify |  | PASS T05 -> T29 |
| T05/T32 |  | resolved_launch:T05→T32 | PASS T05 -> T32 |
| T05/T38 |  | resolved_launch:T05→T38 | PASS T05 -> T38 |
| T06/T07 | src/townlet/config/resolved_launch.py read_only/read_only |  | PASS read_only_context |
| T06/T16 | src/townlet/demo/runner.py modify/modify |  | PASS T06 -> T16 |
| T06/T18f | src/townlet/demo/runner.py modify/modify |  | PASS T06 -> T18f |
| T06/T23 | src/townlet/demo/runner.py modify/modify |  | PASS T06 -> T23 |
| T06/T26 | src/townlet/demo/runner.py modify/modify |  | PASS T06 -> T26 |
| T06/T34 | src/townlet/demo/runner.py modify/modify |  | PASS T06 -> T34 |
| T06/T36 | src/townlet/demo/runner.py modify/modify |  | PASS T06 -> T36 |
| T06/T38 | src/townlet/demo/runner.py modify/read_only |  | PASS T06 -> T38 |
| T08a/T15 | src/townlet/training/q_targets.py read_only/read_only | active_selection:T08a→T15 | PASS T08a -> T15 |
| T08a/T18f |  | active_selection:T08a→T18f | PASS T08a -> T18f |
| T08a/T27 |  | active_selection:T08a→T27 | PASS T08a -> T27 |
| T08a/T37 |  | active_selection:T08a→T37 | PASS T08a -> T37 |
| T09/T10 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS read_only_context |
| T09/T11 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS read_only_context |
| T09/T12 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS read_only_context |
| T09/T14 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS read_only_context |
| T09/T09a | src/townlet/environment/vectorized_env.py modify/read_only; tests/test_townlet/regressions/bac/test_successor_producer.py create_test/read_only |  | PASS T09 -> T09a |
| T09/T15 | src/townlet/training/replay_contract.py read_only/read_only | successor_mask:T09→T15 | PASS T09 -> T15 |
| T09/T19 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T09 -> T19 |
| T09/T18e | src/townlet/environment/vectorized_env.py modify/modify |  | PASS T09 -> T18e |
| T09/T22 | src/townlet/environment/vectorized_env.py modify/modify |  | PASS T09 -> T22 |
| T09/T25 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T09 -> T25 |
| T09/PW12 | src/townlet/environment/vectorized_env.py modify/read_only |  | PASS T09 -> PW12 |
| T09/T37 | src/townlet/training/replay_contract.py read_only/read_only | successor_mask:T09→T37 | PASS T09 -> T37 |
| T09/T38 |  | successor_mask:T09→T38 | PASS T09 -> T38 |
| T10/T11 | src/townlet/training/historical_checkpoint.py read_only/read_only; src/townlet/training/replay_contract.py read_only/read_only |  | PASS T10 -> T11 |
| T10/T12 | src/townlet/training/historical_checkpoint.py read_only/read_only; src/townlet/training/replay_contract.py read_only/read_only |  | PASS T10 -> T12 |
| T10/T14 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T10 -> T14 |
| T10/T15 | src/townlet/training/replay_contract.py read_only/read_only | uniform_history:T10→T15 | PASS T10 -> T15 |
| T10/T19 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T10 -> T19 |
| T10/PW06 | src/townlet/training/historical_checkpoint.py read_only/read_only |  | PASS T10 -> PW06 |
| T10/PW07 | src/townlet/training/historical_checkpoint.py read_only/read_only |  | PASS T10 -> PW07 |
| T10/T25 | src/townlet/training/replay_contract.py read_only/read_only | uniform_history:T10→T25 | PASS T10 -> T25 |
| T10/T37 | src/townlet/training/replay_contract.py read_only/read_only | uniform_history:T10→T37 | PASS T10 -> T37 |
| T10/T38 |  | uniform_history:T10→T38 | PASS T10 -> T38 |
| T11/T12 | src/townlet/training/historical_checkpoint.py read_only/read_only; src/townlet/training/replay_contract.py read_only/read_only |  | PASS T11 -> T12 |
| T11/T13 | src/townlet/training/prioritized_replay_buffer.py modify/modify |  | PASS T11 -> T13 |
| T11/T14 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T11 -> T14 |
| T11/T15 | src/townlet/training/replay_contract.py read_only/read_only | per_history:T11→T15 | PASS T11 -> T15 |
| T11/T19 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T11 -> T19 |
| T11/PW06 | src/townlet/training/historical_checkpoint.py read_only/read_only |  | PASS T11 -> PW06 |
| T11/PW07 | src/townlet/training/historical_checkpoint.py read_only/read_only |  | PASS T11 -> PW07 |
| T11/T25 | src/townlet/training/replay_contract.py read_only/read_only | per_history:T11→T25 | PASS T11 -> T25 |
| T11/T37 | src/townlet/training/replay_contract.py read_only/read_only | per_history:T11→T37 | PASS T11 -> T37 |
| T11/T38 |  | per_history:T11→T38 | PASS T11 -> T38 |
| T18/PW01 | src/townlet/config/bac_options.py read_only/modify |  | PASS T18 -> PW01 |
| T18/T12 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18 -> T12 |
| T18/T13 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18 -> T13 |
| T18/T14 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18 -> T14 |
| T18/T15 | src/townlet/population/vectorized.py modify/modify |  | PASS T18 -> T15 |
| T18/T16 | src/townlet/population/vectorized.py modify/modify |  | PASS T18 -> T16 |
| T18/T17 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18 -> T17 |
| T18/T18b | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18 -> T18b |
| T18/T18c | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18 -> T18c |
| T18/T19 | src/townlet/population/vectorized.py modify/modify |  | PASS T18 -> T19 |
| T18/PW02 | src/townlet/exploration/rnd.py modify/read_only | rnd_service:T18→PW02 | PASS T18 -> PW02 |
| T18/PW04 | src/townlet/exploration/rnd.py modify/modify; src/townlet/population/vectorized.py modify/modify | rnd_service:T18→PW04 | PASS T18 -> PW04 |
| T18/PW03 | src/townlet/exploration/rnd.py modify/read_only |  | PASS T18 -> PW03 |
| T18/T18d |  | rnd_service:T18→T18d | PASS T18 -> T18d |
| T18/PW08a | src/townlet/population/vectorized.py modify/read_only |  | PASS T18 -> PW08a |
| T18/PW08 | src/townlet/population/vectorized.py modify/modify |  | PASS T18 -> PW08 |
| T18/T18f | src/townlet/population/vectorized.py modify/read_only |  | PASS T18 -> T18f |
| T18/T21 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T18 -> T21 |
| T18/T23 | src/townlet/population/vectorized.py modify/modify |  | PASS T18 -> T23 |
| T18/T25 | src/townlet/exploration/rnd.py modify/read_only; src/townlet/population/vectorized.py modify/modify | rnd_service:T18→T25 | PASS T18 -> T25 |
| T18/T30 | src/townlet/population/vectorized.py modify/modify |  | PASS T18 -> T30 |
| T18/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS T18 -> PW15 |
| T18/T37 | src/townlet/population/vectorized.py modify/read_only | rnd_service:T18→T37 | PASS T18 -> T37 |
| T18/T38 |  | rnd_service:T18→T38 | PASS T18 -> T38 |
| PW01/T12 | src/townlet/config/bac_options.py modify/read_only | scope_policy:PW01→T12 | PASS PW01 -> T12 |
| PW01/T13 | src/townlet/config/bac_options.py modify/read_only | scope_policy:PW01→T13 | PASS PW01 -> T13 |
| PW01/T14 | src/townlet/config/bac_options.py modify/read_only | scope_policy:PW01→T14 | PASS PW01 -> T14 |
| PW01/T17 | src/townlet/config/bac_options.py modify/read_only | scope_policy:PW01→T17 | PASS PW01 -> T17 |
| PW01/T18b | src/townlet/config/bac_options.py modify/read_only; src/townlet/config/exploration_policy.py modify/read_only | scope_policy:PW01→T18b | PASS PW01 -> T18b |
| PW01/T18c | src/townlet/config/bac_options.py modify/read_only; src/townlet/config/exploration_policy.py modify/read_only | scope_policy:PW01→T18c | PASS PW01 -> T18c |
| PW01/PW02 | src/townlet/exploration/world_curiosity_state.py create/modify | scope_policy:PW01→PW02 | PASS PW01 -> PW02 |
| PW01/PW05 | src/townlet/config/exploration_policy.py modify/read_only; src/townlet/exploration/world_curiosity_state.py create/read_only | scope_policy:PW01→PW05 | PASS PW01 -> PW05 |
| PW01/PW06 | src/townlet/exploration/world_curiosity_state.py create/read_only | scope_policy:PW01→PW06 | PASS PW01 -> PW06 |
| PW01/PW07 | src/townlet/exploration/world_curiosity_state.py create/read_only | scope_policy:PW01→PW07 | PASS PW01 -> PW07 |
| PW01/T18d | src/townlet/config/exploration_policy.py modify/modify; src/townlet/exploration/world_curiosity_state.py create/read_only |  | PASS PW01 -> T18d |
| PW01/T18e | src/townlet/config/exploration_policy.py modify/read_only |  | PASS PW01 -> T18e |
| PW01/PW08 | src/townlet/config/exploration_policy.py modify/read_only | scope_policy:PW01→PW08 | PASS PW01 -> PW08 |
| PW01/T21 | src/townlet/config/bac_options.py modify/read_only | scope_policy:PW01→T21 | PASS PW01 -> T21 |
| PW01/T24 | src/townlet/config/effective_run.py modify/read_only |  | PASS PW01 -> T24 |
| PW01/PW09 | src/townlet/exploration/world_curiosity_state.py create/read_only | scope_policy:PW01→PW09 | PASS PW01 -> PW09 |
| PW01/T29 | src/townlet/config/effective_run.py modify/read_only |  | PASS PW01 -> T29 |
| PW01/PW10 |  | scope_policy:PW01→PW10 | PASS PW01 -> PW10 |
| PW01/PW12 | src/townlet/exploration/world_curiosity_state.py create/read_only | scope_policy:PW01→PW12 | PASS PW01 -> PW12 |
| PW01/T36 | src/townlet/config/effective_run.py modify/read_only |  | PASS PW01 -> T36 |
| PW01/PW13 | src/townlet/config/exploration_policy.py modify/read_only; src/townlet/exploration/world_curiosity_state.py create/read_only | scope_policy:PW01→PW13 | PASS PW01 -> PW13 |
| PW01/PW14 | src/townlet/config/exploration_policy.py modify/read_only | scope_policy:PW01→PW14 | PASS PW01 -> PW14 |
| PW01/PW11 | src/townlet/config/exploration_policy.py modify/modify | scope_policy:PW01→PW11 | PASS PW01 -> PW11 |
| PW01/PW15 |  | scope_policy:PW01→PW15 | PASS PW01 -> PW15 |
| PW01/PW16 | src/townlet/config/exploration_policy.py modify/read_only; src/townlet/exploration/world_curiosity_state.py create/read_only | scope_policy:PW01→PW16 | PASS PW01 -> PW16 |
| T12/T13 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T12 -> T13 |
| T12/T14 | src/townlet/config/bac_options.py read_only/read_only; src/townlet/training/replay_contract.py read_only/read_only; src/townlet/training/sequential_replay_buffer.py modify/modify |  | PASS T12 -> T14 |
| T12/T15 | src/townlet/training/replay_contract.py read_only/read_only; src/townlet/training/sequential_replay_buffer.py modify/read_only | sequence_history:T12→T15 | PASS T12 -> T15 |
| T12/T17 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T12 -> T17 |
| T12/T18b | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T12/T18c | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T12/T19 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T12 -> T19 |
| T12/PW06 | src/townlet/training/historical_checkpoint.py read_only/read_only |  | PASS T12 -> PW06 |
| T12/PW07 | src/townlet/training/historical_checkpoint.py read_only/read_only |  | PASS T12 -> PW07 |
| T12/T21 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T12 -> T21 |
| T12/T25 | src/townlet/training/replay_contract.py read_only/read_only | sequence_history:T12→T25 | PASS T12 -> T25 |
| T12/T37 | src/townlet/training/replay_contract.py read_only/read_only | sequence_history:T12→T37 | PASS T12 -> T37 |
| T12/T38 |  | sequence_history:T12→T38 | PASS T12 -> T38 |
| T13/T14 | src/townlet/config/bac_options.py read_only/read_only; src/townlet/training/per_sampling.py create/read_only | per_estimator:T13→T14 | PASS T13 -> T14 |
| T13/T15 |  | per_history:T13→T15; per_estimator:T13→T15 | PASS T13 -> T15 |
| T13/T17 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T13 -> T17 |
| T13/T18b | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T13/T18c | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T13/T21 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T13 -> T21 |
| T13/T25 |  | per_history:T13→T25 | PASS T13 -> T25 |
| T13/T37 | src/townlet/training/per_sampling.py create/read_only | per_history:T13→T37; per_estimator:T13→T37 | PASS T13 -> T37 |
| T13/T38 |  | per_history:T13→T38 | PASS T13 -> T38 |
| T14/T15 | src/townlet/training/replay_contract.py read_only/read_only; src/townlet/training/sequential_replay_buffer.py modify/read_only | sequence_history:T14→T15 | PASS T14 -> T15 |
| T14/T17 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T14 -> T17 |
| T14/T18b | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T14/T18c | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T14/T19 | src/townlet/training/replay_contract.py read_only/read_only |  | PASS T14 -> T19 |
| T14/T21 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T14 -> T21 |
| T14/T25 | src/townlet/training/replay_contract.py read_only/read_only | sequence_history:T14→T25 | PASS T14 -> T25 |
| T14/T37 | src/townlet/training/per_sampling.py read_only/read_only; src/townlet/training/replay_contract.py read_only/read_only | sequence_history:T14→T37 | PASS T14 -> T37 |
| T14/T38 |  | sequence_history:T14→T38 | PASS T14 -> T38 |
| T09a/T15 |  | inactive_action_admission:T09a→T15 | PASS T09a -> T15 |
| T09a/T18e | src/townlet/environment/vectorized_env.py read_only/modify | inactive_action_admission:T09a→T18e | PASS T09a -> T18e |
| T09a/T22 | src/townlet/environment/vectorized_env.py read_only/modify |  | PASS T09a -> T22 |
| T09a/PW12 | src/townlet/environment/vectorized_env.py read_only/read_only | inactive_action_admission:T09a→PW12 | PASS T09a -> PW12 |
| T09a/PW13 |  | inactive_action_admission:T09a→PW13 | PASS T09a -> PW13 |
| T09a/PW14 |  | inactive_action_admission:T09a→PW14 | PASS T09a -> PW14 |
| T09a/PW15 |  | inactive_action_admission:T09a→PW15 | PASS T09a -> PW15 |
| T09a/T37 |  | inactive_action_admission:T09a→T37 | PASS T09a -> T37 |
| T09a/T38 |  | inactive_action_admission:T09a→T38 | PASS T09a -> T38 |
| T09a/T39 |  | inactive_action_admission:T09a→T39 | PASS T09a -> T39 |
| T15/T16 | src/townlet/population/vectorized.py modify/modify | learner:T15→T16 | PASS T15 -> T16 |
| T15/T19 | src/townlet/population/vectorized.py modify/modify; src/townlet/training/replay_contract.py read_only/read_only | learner:T15→T19 | PASS T15 -> T19 |
| T15/PW04 | src/townlet/population/vectorized.py modify/modify |  | PASS T15 -> PW04 |
| T15/PW08a | src/townlet/population/vectorized.py modify/read_only |  | PASS T15 -> PW08a |
| T15/PW08 | src/townlet/population/vectorized.py modify/modify |  | PASS T15 -> PW08 |
| T15/T18f | src/townlet/population/vectorized.py modify/read_only |  | PASS T15 -> T18f |
| T15/T23 | src/townlet/population/vectorized.py modify/modify |  | PASS T15 -> T23 |
| T15/T25 | src/townlet/population/vectorized.py modify/modify; src/townlet/training/replay_contract.py read_only/read_only | learner:T15→T25 | PASS T15 -> T25 |
| T15/T30 | src/townlet/population/vectorized.py modify/modify |  | PASS T15 -> T30 |
| T15/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS T15 -> PW15 |
| T15/T37 | src/townlet/population/vectorized.py modify/read_only; src/townlet/training/replay_contract.py read_only/read_only | learner:T15→T37 | PASS T15 -> T37 |
| T15/T38 |  | learner:T15→T38 | PASS T15 -> T38 |
| T16/T19 | src/townlet/population/vectorized.py modify/modify |  | PASS T16 -> T19 |
| T16/PW04 | src/townlet/population/vectorized.py modify/modify |  | PASS T16 -> PW04 |
| T16/PW08a | src/townlet/population/vectorized.py modify/read_only |  | PASS T16 -> PW08a |
| T16/PW08 | src/townlet/population/vectorized.py modify/modify |  | PASS T16 -> PW08 |
| T16/T18f | src/townlet/demo/runner.py modify/modify; src/townlet/population/vectorized.py modify/read_only |  | PASS T16 -> T18f |
| T16/T23 | src/townlet/demo/runner.py modify/modify; src/townlet/population/vectorized.py modify/modify |  | PASS T16 -> T23 |
| T16/T25 | src/townlet/population/vectorized.py modify/modify |  | PASS T16 -> T25 |
| T16/T26 | src/townlet/demo/runner.py modify/modify |  | PASS T16 -> T26 |
| T16/T30 | src/townlet/population/vectorized.py modify/modify |  | PASS T16 -> T30 |
| T16/T34 | src/townlet/demo/runner.py modify/modify |  | PASS T16 -> T34 |
| T16/T36 | src/townlet/demo/runner.py modify/modify |  | PASS T16 -> T36 |
| T16/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS T16 -> PW15 |
| T16/T37 | src/townlet/population/vectorized.py modify/read_only |  | PASS T16 -> T37 |
| T16/T38 | src/townlet/demo/runner.py modify/read_only |  | PASS T16 -> T38 |
| T17/T18b | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T17/T18c | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T17/T21 | src/townlet/config/bac_options.py read_only/read_only |  | PASS T17 -> T21 |
| T17/T28 | src/townlet/agent/networks.py modify/read_only | representation:T17→T28 | PASS T17 -> T28 |
| T17/T29 | src/townlet/config/brain_config.py read_only/read_only | representation:T17→T29 | PASS T17 -> T29 |
| T17/T30 |  | representation:T17→T30 | PASS T17 -> T30 |
| T17/T37 |  | representation:T17→T37 | PASS T17 -> T37 |
| T17/T38 |  | representation:T17→T38 | PASS T17 -> T38 |
| T17/T40 |  | representation:T17→T40 | PASS T17 -> T40 |
| T18b/T18c | src/townlet/config/bac_options.py read_only/read_only; src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/epsilon_greedy.py read_only/read_only |  | PASS read_only_context |
| T18b/PW02 |  | count_provider:T18b→PW02 | PASS T18b -> PW02 |
| T18b/PW04 |  | count_provider:T18b→PW04 | PASS T18b -> PW04 |
| T18b/PW03 | src/townlet/exploration/epsilon_greedy.py read_only/read_only | count_provider:T18b→PW03 | PASS T18b -> PW03 |
| T18b/PW05 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18b -> PW05 |
| T18b/T18d | src/townlet/config/exploration_policy.py read_only/modify | count_provider:T18b→T18d | PASS T18b -> T18d |
| T18b/T18e | src/townlet/config/exploration_policy.py read_only/read_only | count_provider:T18b→T18e | PASS T18b -> T18e |
| T18b/PW08 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18b -> PW08 |
| T18b/T18f |  | count_provider:T18b→T18f | PASS T18b -> T18f |
| T18b/T21 | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T18b/T25 |  | count_provider:T18b→T25 | PASS T18b -> T25 |
| T18b/PW13 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18b -> PW13 |
| T18b/PW14 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18b -> PW14 |
| T18b/PW11 | src/townlet/config/exploration_policy.py read_only/modify |  | PASS T18b -> PW11 |
| T18b/T37 |  | count_provider:T18b→T37 | PASS T18b -> T37 |
| T18b/T38 |  | count_provider:T18b→T38 | PASS T18b -> T38 |
| T18b/PW16 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18b -> PW16 |
| T18c/PW02 | src/townlet/exploration/icm.py create/read_only | icm_provider:T18c→PW02 | PASS T18c -> PW02 |
| T18c/PW04 | src/townlet/exploration/icm.py create/modify | icm_provider:T18c→PW04 | PASS T18c -> PW04 |
| T18c/PW03 | src/townlet/exploration/epsilon_greedy.py read_only/read_only | icm_provider:T18c→PW03 | PASS T18c -> PW03 |
| T18c/PW05 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18c -> PW05 |
| T18c/T18d | src/townlet/config/exploration_policy.py read_only/modify | icm_provider:T18c→T18d | PASS T18c -> T18d |
| T18c/T18e | src/townlet/config/exploration_policy.py read_only/read_only | icm_provider:T18c→T18e | PASS T18c -> T18e |
| T18c/PW08 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18c -> PW08 |
| T18c/T18f |  | icm_provider:T18c→T18f | PASS T18c -> T18f |
| T18c/T21 | src/townlet/config/bac_options.py read_only/read_only |  | PASS read_only_context |
| T18c/T25 |  | icm_provider:T18c→T25 | PASS T18c -> T25 |
| T18c/PW13 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18c -> PW13 |
| T18c/PW14 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18c -> PW14 |
| T18c/PW11 | src/townlet/config/exploration_policy.py read_only/modify |  | PASS T18c -> PW11 |
| T18c/T37 |  | icm_provider:T18c→T37 | PASS T18c -> T37 |
| T18c/T38 |  | icm_provider:T18c→T38 | PASS T18c -> T38 |
| T18c/PW16 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18c -> PW16 |
| T19/PW04 | src/townlet/population/vectorized.py modify/modify |  | PASS T19 -> PW04 |
| T19/T18d |  | owned_events:T19→T18d | PASS T19 -> T18d |
| T19/PW08a | src/townlet/population/vectorized.py modify/read_only |  | PASS T19 -> PW08a |
| T19/PW08 | src/townlet/population/vectorized.py modify/modify |  | PASS T19 -> PW08 |
| T19/T18f | src/townlet/population/vectorized.py modify/read_only | owned_events:T19→T18f | PASS T19 -> T18f |
| T19/T20 | src/townlet/training/episode.py modify/read_only | owned_events:T19→T20 | PASS T19 -> T20 |
| T19/T21 |  | owned_events:T19→T21 | PASS T19 -> T21 |
| T19/T23 | src/townlet/population/vectorized.py modify/modify | owned_events:T19→T23 | PASS T19 -> T23 |
| T19/T24 |  | owned_events:T19→T24 | PASS T19 -> T24 |
| T19/T25 | src/townlet/population/vectorized.py modify/modify; src/townlet/training/clock_ledger.py create/read_only; src/townlet/training/replay_contract.py read_only/read_only | owned_events:T19→T25 | PASS T19 -> T25 |
| T19/T26 | src/townlet/training/episode.py modify/read_only | owned_events:T19→T26 | PASS T19 -> T26 |
| T19/T30 | src/townlet/population/vectorized.py modify/modify |  | PASS T19 -> T30 |
| T19/T34 |  | owned_events:T19→T34 | PASS T19 -> T34 |
| T19/T35 | src/townlet/training/clock_ledger.py create/read_only | owned_events:T19→T35 | PASS T19 -> T35 |
| T19/T36 | src/townlet/training/clock_ledger.py create/read_only | owned_events:T19→T36 | PASS T19 -> T36 |
| T19/PW15 | src/townlet/population/vectorized.py modify/read_only; src/townlet/training/episode.py modify/read_only |  | PASS T19 -> PW15 |
| T19/T37 | src/townlet/population/vectorized.py modify/read_only; src/townlet/training/replay_contract.py read_only/read_only | owned_events:T19→T37 | PASS T19 -> T37 |
| T19/T38 |  | owned_events:T19→T38 | PASS T19 -> T38 |
| T19/T39 |  | owned_events:T19→T39 | PASS T19 -> T39 |
| PW02/PW04 | src/townlet/exploration/adaptive_intrinsic.py read_only/modify; src/townlet/exploration/icm.py read_only/modify; src/townlet/exploration/rnd.py read_only/modify | private_rng:PW02→PW04 | PASS PW02 -> PW04 |
| PW02/PW03 | src/townlet/exploration/adaptive_intrinsic.py read_only/read_only; src/townlet/exploration/rnd.py read_only/read_only | private_rng:PW02→PW03 | PASS PW02 -> PW03 |
| PW02/PW05 | src/townlet/exploration/world_curiosity_state.py modify/read_only | private_rng:PW02→PW05 | PASS PW02 -> PW05 |
| PW02/PW06 | src/townlet/exploration/world_curiosity_state.py modify/read_only | private_rng:PW02→PW06 | PASS PW02 -> PW06 |
| PW02/PW07 | src/townlet/exploration/world_curiosity_state.py modify/read_only | private_rng:PW02→PW07 | PASS PW02 -> PW07 |
| PW02/T18d | src/townlet/exploration/world_curiosity_state.py modify/read_only |  | PASS PW02 -> T18d |
| PW02/PW08 |  | private_rng:PW02→PW08 | PASS PW02 -> PW08 |
| PW02/PW09 | src/townlet/exploration/world_curiosity_state.py modify/read_only |  | PASS PW02 -> PW09 |
| PW02/T25 | src/townlet/exploration/rnd.py read_only/read_only |  | PASS PW02 -> T25 |
| PW02/PW12 | src/townlet/exploration/world_curiosity_state.py modify/read_only |  | PASS PW02 -> PW12 |
| PW02/PW13 | src/townlet/exploration/world_curiosity_state.py modify/read_only | private_rng:PW02→PW13 | PASS PW02 -> PW13 |
| PW02/PW14 |  | private_rng:PW02→PW14 | PASS PW02 -> PW14 |
| PW02/PW15 |  | private_rng:PW02→PW15 | PASS PW02 -> PW15 |
| PW02/PW16 | src/townlet/exploration/world_curiosity_state.py modify/read_only |  | PASS PW02 -> PW16 |
| PW04/PW03 | src/townlet/exploration/adaptive_intrinsic.py modify/read_only; src/townlet/exploration/rnd.py modify/read_only | local_service:PW04→PW03 | PASS PW04 -> PW03 |
| PW04/PW05 |  | local_service:PW04→PW05 | PASS PW04 -> PW05 |
| PW04/T18d |  | local_service:PW04→T18d | PASS PW04 -> T18d |
| PW04/PW08a | src/townlet/population/vectorized.py modify/read_only |  | PASS PW04 -> PW08a |
| PW04/PW08 | src/townlet/population/vectorized.py modify/modify |  | PASS PW04 -> PW08 |
| PW04/T18f | src/townlet/population/vectorized.py modify/read_only |  | PASS PW04 -> T18f |
| PW04/T23 | src/townlet/population/vectorized.py modify/modify |  | PASS PW04 -> T23 |
| PW04/T25 | src/townlet/exploration/rnd.py modify/read_only; src/townlet/population/vectorized.py modify/modify | local_service:PW04→T25 | PASS PW04 -> T25 |
| PW04/T30 | src/townlet/population/vectorized.py modify/modify |  | PASS PW04 -> T30 |
| PW04/PW13 |  | local_service:PW04→PW13 | PASS PW04 -> PW13 |
| PW04/PW14 |  | local_service:PW04→PW14 | PASS PW04 -> PW14 |
| PW04/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS PW04 -> PW15 |
| PW04/T37 | src/townlet/population/vectorized.py modify/read_only |  | PASS PW04 -> T37 |
| PW03/PW05 | src/townlet/exploration/provider_factory.py create/read_only | backend_factory:PW03→PW05 | PASS PW03 -> PW05 |
| PW03/T18d | src/townlet/exploration/provider_factory.py create/read_only | backend_factory:PW03→T18d | PASS PW03 -> T18d |
| PW03/T25 | src/townlet/exploration/rnd.py read_only/read_only |  | PASS PW03 -> T25 |
| PW05/PW06 | src/townlet/exploration/scoped_curiosity.py create/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | curiosity_bank:PW05→PW06 | PASS PW05 -> PW06 |
| PW05/PW07 | src/townlet/exploration/scoped_curiosity.py create/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | curiosity_bank:PW05→PW07 | PASS PW05 -> PW07 |
| PW05/T18d | src/townlet/config/exploration_policy.py read_only/modify; src/townlet/exploration/provider_factory.py read_only/read_only; src/townlet/exploration/scoped_curiosity.py create/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | curiosity_bank:PW05→T18d | PASS PW05 -> T18d |
| PW05/T18e | src/townlet/config/exploration_policy.py read_only/read_only | curiosity_bank:PW05→T18e | PASS PW05 -> T18e |
| PW05/PW08 | src/townlet/config/exploration_policy.py read_only/read_only | curiosity_bank:PW05→PW08 | PASS PW05 -> PW08 |
| PW05/PW09 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS PW05 -> PW09 |
| PW05/PW12 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS PW05 -> PW12 |
| PW05/PW13 | src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/scoped_curiosity.py create/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | curiosity_bank:PW05→PW13 | PASS PW05 -> PW13 |
| PW05/PW14 | src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/scoped_curiosity.py create/read_only | curiosity_bank:PW05→PW14 | PASS PW05 -> PW14 |
| PW05/PW11 | src/townlet/config/exploration_policy.py read_only/modify |  | PASS PW05 -> PW11 |
| PW05/PW15 | src/townlet/exploration/scoped_curiosity.py create/read_only | curiosity_bank:PW05→PW15 | PASS PW05 -> PW15 |
| PW05/PW16 | src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/scoped_curiosity.py create/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | curiosity_bank:PW05→PW16 | PASS PW05 -> PW16 |
| PW06/PW07 | src/townlet/exploration/curiosity_checkpoint.py create/modify; src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only; src/townlet/training/historical_checkpoint.py read_only/read_only |  | PASS PW06 -> PW07 |
| PW06/T18d | src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | scope_restore:PW06→T18d | PASS PW06 -> T18d |
| PW06/PW08a | src/townlet/exploration/curiosity_checkpoint.py create/read_only |  | PASS PW06 -> PW08a |
| PW06/PW08 | src/townlet/exploration/curiosity_checkpoint.py create/read_only | scope_restore:PW06→PW08 | PASS PW06 -> PW08 |
| PW06/PW09 | src/townlet/exploration/curiosity_checkpoint.py create/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | scope_restore:PW06→PW09 | PASS PW06 -> PW09 |
| PW06/PW10 | src/townlet/exploration/curiosity_checkpoint.py create/modify | scope_restore:PW06→PW10 | PASS PW06 -> PW10 |
| PW06/PW12 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS PW06 -> PW12 |
| PW06/PW13 | src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS PW06 -> PW13 |
| PW06/PW14 | src/townlet/exploration/curiosity_checkpoint.py create/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only | scope_restore:PW06→PW14 | PASS PW06 -> PW14 |
| PW06/PW15 | src/townlet/exploration/scoped_curiosity.py read_only/read_only |  | PASS PW06 -> PW15 |
| PW06/PW16 | src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | scope_restore:PW06→PW16 | PASS PW06 -> PW16 |
| PW07/T18d | src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | scope_restore:PW07→T18d | PASS PW07 -> T18d |
| PW07/PW08a | src/townlet/exploration/curiosity_checkpoint.py modify/read_only |  | PASS PW07 -> PW08a |
| PW07/PW08 | src/townlet/exploration/curiosity_checkpoint.py modify/read_only | scope_restore:PW07→PW08 | PASS PW07 -> PW08 |
| PW07/PW09 | src/townlet/exploration/curiosity_checkpoint.py modify/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | scope_restore:PW07→PW09 | PASS PW07 -> PW09 |
| PW07/PW10 | src/townlet/exploration/curiosity_checkpoint.py modify/modify | scope_restore:PW07→PW10 | PASS PW07 -> PW10 |
| PW07/PW12 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS PW07 -> PW12 |
| PW07/PW13 | src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS PW07 -> PW13 |
| PW07/PW14 | src/townlet/exploration/curiosity_checkpoint.py modify/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only | scope_restore:PW07→PW14 | PASS PW07 -> PW14 |
| PW07/PW15 | src/townlet/exploration/scoped_curiosity.py read_only/read_only |  | PASS PW07 -> PW15 |
| PW07/PW16 | src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | scope_restore:PW07→PW16 | PASS PW07 -> PW16 |
| T18d/T18e | src/townlet/config/exploration_policy.py modify/read_only | provider_runtime:T18d→T18e | PASS T18d -> T18e |
| T18d/PW08 | src/townlet/config/exploration_policy.py modify/read_only |  | PASS T18d -> PW08 |
| T18d/T18f |  | provider_runtime:T18d→T18f | PASS T18d -> T18f |
| T18d/PW09 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS T18d -> PW09 |
| T18d/T25 |  | provider_runtime:T18d→T25 | PASS T18d -> T25 |
| T18d/T27 |  | provider_runtime:T18d→T27 | PASS T18d -> T27 |
| T18d/T30 |  | provider_runtime:T18d→T30 | PASS T18d -> T30 |
| T18d/PW12 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS T18d -> PW12 |
| T18d/PW13 | src/townlet/config/exploration_policy.py modify/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS T18d -> PW13 |
| T18d/PW14 | src/townlet/config/exploration_policy.py modify/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only |  | PASS T18d -> PW14 |
| T18d/PW11 | src/townlet/config/exploration_policy.py modify/modify |  | PASS T18d -> PW11 |
| T18d/PW15 | src/townlet/exploration/scoped_curiosity.py read_only/read_only |  | PASS T18d -> PW15 |
| T18d/T37 |  | provider_runtime:T18d→T37 | PASS T18d -> T37 |
| T18d/T38 |  | provider_runtime:T18d→T38 | PASS T18d -> T38 |
| T18d/PW16 | src/townlet/config/exploration_policy.py modify/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS T18d -> PW16 |
| T18e/PW08 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18e -> PW08 |
| T18e/T18f |  | canonical_reward:T18e→T18f | PASS T18e -> T18f |
| T18e/T22 | src/townlet/environment/vectorized_env.py modify/modify |  | PASS T18e -> T22 |
| T18e/T25 |  | canonical_reward:T18e→T25 | PASS T18e -> T25 |
| T18e/PW12 | src/townlet/environment/vectorized_env.py modify/read_only |  | PASS T18e -> PW12 |
| T18e/T35 |  | canonical_reward:T18e→T35 | PASS T18e -> T35 |
| T18e/PW13 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18e -> PW13 |
| T18e/PW14 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18e -> PW14 |
| T18e/PW11 | src/townlet/config/exploration_policy.py read_only/modify |  | PASS T18e -> PW11 |
| T18e/T37 |  | canonical_reward:T18e→T37 | PASS T18e -> T37 |
| T18e/T38 |  | canonical_reward:T18e→T38 | PASS T18e -> T38 |
| T18e/T39 |  | canonical_reward:T18e→T39 | PASS T18e -> T39 |
| T18e/PW16 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS T18e -> PW16 |
| PW08a/PW08 | src/townlet/exploration/curiosity_checkpoint.py read_only/read_only; src/townlet/population/vectorized.py read_only/modify | staged_scoped_checkpoint_consumer:PW08a→PW08 | PASS PW08a -> PW08 |
| PW08a/T18f | src/townlet/population/vectorized.py read_only/read_only |  | PASS PW08a -> T18f |
| PW08a/T23 | src/townlet/population/vectorized.py read_only/modify |  | PASS PW08a -> T23 |
| PW08a/T24 | src/townlet/training/checkpoint_utils.py modify/modify | staged_scoped_checkpoint_consumer:PW08a→T24 | PASS PW08a -> T24 |
| PW08a/PW09 | src/townlet/exploration/curiosity_checkpoint.py read_only/read_only; src/townlet/training/checkpoint_utils.py modify/modify | staged_scoped_checkpoint_consumer:PW08a→PW09 | PASS PW08a -> PW09 |
| PW08a/T25 | src/townlet/population/vectorized.py read_only/modify | staged_scoped_checkpoint_consumer:PW08a→T25 | PASS PW08a -> T25 |
| PW08a/T26 | src/townlet/training/checkpoint_utils.py modify/read_only |  | PASS PW08a -> T26 |
| PW08a/T27 | src/townlet/training/checkpoint_utils.py modify/read_only |  | PASS PW08a -> T27 |
| PW08a/T28 | src/townlet/training/checkpoint_utils.py modify/modify |  | PASS PW08a -> T28 |
| PW08a/T30 | src/townlet/population/vectorized.py read_only/modify; src/townlet/training/checkpoint_utils.py modify/read_only |  | PASS PW08a -> T30 |
| PW08a/PW10 | src/townlet/exploration/curiosity_checkpoint.py read_only/modify |  | PASS PW08a -> PW10 |
| PW08a/PW14 | src/townlet/exploration/curiosity_checkpoint.py read_only/read_only | staged_scoped_checkpoint_consumer:PW08a→PW14 | PASS PW08a -> PW14 |
| PW08a/PW15 | src/townlet/population/vectorized.py read_only/read_only |  | PASS PW08a -> PW15 |
| PW08a/T37 | src/townlet/population/vectorized.py read_only/read_only |  | PASS PW08a -> T37 |
| PW08a/T38 |  | staged_scoped_checkpoint_consumer:PW08a→T38 | PASS PW08a -> T38 |
| PW08/T18f | src/townlet/population/vectorized.py modify/read_only |  | PASS PW08 -> T18f |
| PW08/T23 | src/townlet/population/vectorized.py modify/modify |  | PASS PW08 -> T23 |
| PW08/PW09 | src/townlet/exploration/curiosity_checkpoint.py read_only/read_only |  | PASS PW08 -> PW09 |
| PW08/T25 | src/townlet/population/vectorized.py modify/modify |  | PASS PW08 -> T25 |
| PW08/T30 | src/townlet/population/vectorized.py modify/modify |  | PASS PW08 -> T30 |
| PW08/PW10 | src/townlet/exploration/curiosity_checkpoint.py read_only/modify |  | PASS PW08 -> PW10 |
| PW08/PW13 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS PW08 -> PW13 |
| PW08/PW14 | src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/curiosity_checkpoint.py read_only/read_only |  | PASS PW08 -> PW14 |
| PW08/PW11 | src/townlet/config/exploration_policy.py read_only/modify |  | PASS PW08 -> PW11 |
| PW08/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS PW08 -> PW15 |
| PW08/T37 | src/townlet/population/vectorized.py modify/read_only |  | PASS PW08 -> T37 |
| PW08/PW16 | src/townlet/config/exploration_policy.py read_only/read_only |  | PASS PW08 -> PW16 |
| T18f/T23 | src/townlet/demo/runner.py modify/modify; src/townlet/population/vectorized.py read_only/modify |  | PASS T18f -> T23 |
| T18f/T25 | src/townlet/population/vectorized.py read_only/modify |  | PASS T18f -> T25 |
| T18f/T26 | src/townlet/demo/runner.py modify/modify |  | PASS T18f -> T26 |
| T18f/T30 | src/townlet/population/vectorized.py read_only/modify |  | PASS T18f -> T30 |
| T18f/T34 | src/townlet/demo/runner.py modify/modify |  | PASS T18f -> T34 |
| T18f/T36 | src/townlet/demo/runner.py modify/modify |  | PASS T18f -> T36 |
| T18f/PW15 | src/townlet/population/vectorized.py read_only/read_only |  | PASS T18f -> PW15 |
| T18f/T37 | src/townlet/population/vectorized.py read_only/read_only |  | PASS T18f -> T37 |
| T18f/T38 | src/townlet/demo/runner.py modify/read_only |  | PASS T18f -> T38 |
| T20/T22 |  | curriculum:T20→T22 | PASS T20 -> T22 |
| T20/T23 |  | curriculum:T20→T23 | PASS T20 -> T23 |
| T20/T26 | src/townlet/training/episode.py read_only/read_only | curriculum:T20→T26 | PASS T20 -> T26 |
| T20/T27 |  | curriculum:T20→T27 | PASS T20 -> T27 |
| T20/T35 |  | curriculum:T20→T35 | PASS T20 -> T35 |
| T20/PW15 | src/townlet/curriculum/adversarial.py modify/read_only; src/townlet/training/episode.py read_only/read_only |  | PASS T20 -> PW15 |
| T20/T37 |  | curriculum:T20→T37 | PASS T20 -> T37 |
| T20/T38 |  | curriculum:T20→T38 | PASS T20 -> T38 |
| T21/T22 |  | curriculum:T21→T22 | PASS T21 -> T22 |
| T21/T23 |  | curriculum:T21→T23 | PASS T21 -> T23 |
| T21/T26 |  | curriculum:T21→T26 | PASS T21 -> T26 |
| T21/T27 |  | curriculum:T21→T27 | PASS T21 -> T27 |
| T21/T35 |  | curriculum:T21→T35 | PASS T21 -> T35 |
| T21/T37 |  | curriculum:T21→T37 | PASS T21 -> T37 |
| T21/T38 |  | curriculum:T21→T38 | PASS T21 -> T38 |
| T22/T23 |  | world_multiplier:T22→T23 | PASS T22 -> T23 |
| T22/PW12 | src/townlet/environment/vectorized_env.py modify/read_only |  | PASS T22 -> PW12 |
| T22/T37 |  | world_multiplier:T22→T37 | PASS T22 -> T37 |
| T23/T24 |  | curriculum_route:T23→T24 | PASS T23 -> T24 |
| T23/T25 | src/townlet/population/vectorized.py modify/modify | curriculum_route:T23→T25 | PASS T23 -> T25 |
| T23/T26 | src/townlet/demo/runner.py modify/modify | curriculum_route:T23→T26 | PASS T23 -> T26 |
| T23/T30 | src/townlet/population/vectorized.py modify/modify |  | PASS T23 -> T30 |
| T23/T34 | src/townlet/demo/runner.py modify/modify |  | PASS T23 -> T34 |
| T23/T36 | src/townlet/demo/runner.py modify/modify |  | PASS T23 -> T36 |
| T23/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS T23 -> PW15 |
| T23/T37 | src/townlet/population/vectorized.py modify/read_only | curriculum_route:T23→T37 | PASS T23 -> T37 |
| T23/T38 | src/townlet/demo/runner.py modify/read_only | curriculum_route:T23→T38 | PASS T23 -> T38 |
| T24/PW09 | src/townlet/training/checkpoint_utils.py modify/modify; src/townlet/training/load_modes.py create/modify |  | PASS T24 -> PW09 |
| T24/T25 |  | checkpoint_contract:T24→T25 | PASS T24 -> T25 |
| T24/T26 | src/townlet/training/checkpoint_utils.py modify/read_only; src/townlet/training/load_modes.py create/read_only | checkpoint_contract:T24→T26 | PASS T24 -> T26 |
| T24/T27 | src/townlet/training/checkpoint_utils.py modify/read_only; src/townlet/training/load_modes.py create/read_only | checkpoint_contract:T24→T27 | PASS T24 -> T27 |
| T24/T28 | src/townlet/training/checkpoint_utils.py modify/modify | checkpoint_contract:T24→T28 | PASS T24 -> T28 |
| T24/T29 | src/townlet/config/effective_run.py read_only/read_only |  | PASS T24 -> T29 |
| T24/T30 | src/townlet/training/checkpoint_utils.py modify/read_only | checkpoint_contract:T24→T30 | PASS T24 -> T30 |
| T24/T34 |  | checkpoint_contract:T24→T34 | PASS T24 -> T34 |
| T24/T36 | src/townlet/config/effective_run.py read_only/read_only |  | PASS T24 -> T36 |
| T24/T38 |  | checkpoint_contract:T24→T38 | PASS T24 -> T38 |
| PW09/T25 |  | scope_load:PW09→T25 | PASS PW09 -> T25 |
| PW09/T26 | src/townlet/training/checkpoint_utils.py modify/read_only; src/townlet/training/load_modes.py modify/read_only |  | PASS PW09 -> T26 |
| PW09/T27 | src/townlet/training/checkpoint_utils.py modify/read_only; src/townlet/training/load_modes.py modify/read_only |  | PASS PW09 -> T27 |
| PW09/T28 | src/townlet/training/checkpoint_utils.py modify/modify |  | PASS PW09 -> T28 |
| PW09/T30 | src/townlet/training/checkpoint_utils.py modify/read_only |  | PASS PW09 -> T30 |
| PW09/PW10 | src/townlet/exploration/curiosity_checkpoint.py read_only/modify | scope_load:PW09→PW10 | PASS PW09 -> PW10 |
| PW09/PW12 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS read_only_context |
| PW09/PW13 | src/townlet/exploration/world_curiosity_state.py read_only/read_only |  | PASS read_only_context |
| PW09/PW14 | src/townlet/exploration/curiosity_checkpoint.py read_only/read_only | scope_load:PW09→PW14 | PASS PW09 -> PW14 |
| PW09/T38 |  | scope_load:PW09→T38 | PASS PW09 -> T38 |
| PW09/PW16 | src/townlet/exploration/world_curiosity_state.py read_only/read_only | scope_load:PW09→PW16 | PASS PW09 -> PW16 |
| T25/T26 |  | population_install:T25→T26 | PASS T25 -> T26 |
| T25/T27 |  | population_install:T25→T27 | PASS T25 -> T27 |
| T25/T30 | src/townlet/population/vectorized.py modify/modify | population_install:T25→T30 | PASS T25 -> T30 |
| T25/T35 | src/townlet/training/clock_ledger.py read_only/read_only |  | PASS T25 -> T35 |
| T25/T36 | src/townlet/training/clock_ledger.py read_only/read_only |  | PASS T25 -> T36 |
| T25/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS T25 -> PW15 |
| T25/T37 | src/townlet/population/vectorized.py modify/read_only; src/townlet/training/replay_contract.py read_only/read_only |  | PASS T25 -> T37 |
| T25/T38 |  | population_install:T25→T38 | PASS T25 -> T38 |
| T26/T27 | src/townlet/training/checkpoint_utils.py read_only/read_only; src/townlet/training/load_modes.py read_only/read_only | runner_boundary:T26→T27 | PASS T26 -> T27 |
| T26/T28 | src/townlet/training/checkpoint_utils.py read_only/modify |  | PASS T26 -> T28 |
| T26/T30 | src/townlet/training/checkpoint_utils.py read_only/read_only |  | PASS T26 -> T30 |
| T26/T34 | src/townlet/demo/runner.py modify/modify | runner_boundary:T26→T34 | PASS T26 -> T34 |
| T26/T36 | src/townlet/demo/runner.py modify/modify | runner_boundary:T26→T36 | PASS T26 -> T36 |
| T26/PW15 | src/townlet/training/episode.py read_only/read_only |  | PASS T26 -> PW15 |
| T26/T38 | src/townlet/demo/runner.py modify/read_only | runner_boundary:T26→T38 | PASS T26 -> T38 |
| T27/T28 | src/townlet/training/checkpoint_utils.py read_only/modify |  | PASS T27 -> T28 |
| T27/T30 | src/townlet/training/checkpoint_utils.py read_only/read_only |  | PASS T27 -> T30 |
| T27/PW10 | src/townlet/demo/evaluation_view.py create/modify; src/townlet/demo/live_inference.py modify/modify |  | PASS T27 -> PW10 |
| T27/T31 | src/townlet/demo/evaluation_view.py create/read_only; src/townlet/demo/live_inference.py modify/modify | evaluation_view:T27→T31 | PASS T27 -> T31 |
| T27/T32 | src/townlet/demo/evaluation_view.py create/read_only | evaluation_view:T27→T32 | PASS T27 -> T32 |
| T27/T38 | src/townlet/demo/live_inference.py modify/read_only | evaluation_view:T27→T38 | PASS T27 -> T38 |
| T27/PW16 | src/townlet/demo/evaluation_view.py create/read_only |  | PASS T27 -> PW16 |
| T27/T40 |  | evaluation_view:T27→T40 | PASS T27 -> T40 |
| T28/T30 | src/townlet/training/checkpoint_utils.py modify/read_only | partial_transfer:T28→T30 | PASS T28 -> T30 |
| T28/T38 |  | partial_transfer:T28→T38 | PASS T28 -> T38 |
| T29/T30 |  | artifact_identity:T29→T30 | PASS T29 -> T30 |
| T29/T36 | src/townlet/config/effective_run.py read_only/read_only |  | PASS read_only_context |
| T29/T38 |  | artifact_identity:T29→T38 | PASS T29 -> T38 |
| T30/PW10 | src/townlet/training/transfer.py create/modify |  | PASS T30 -> PW10 |
| T30/PW15 | src/townlet/population/vectorized.py modify/read_only |  | PASS T30 -> PW15 |
| T30/T37 | src/townlet/population/vectorized.py modify/read_only |  | PASS T30 -> T37 |
| T30/T38 | src/townlet/training/transfer.py create/read_only | transfer_artifact:T30→T38 | PASS T30 -> T38 |
| PW10/T31 | src/townlet/demo/evaluation_view.py modify/read_only; src/townlet/demo/live_inference.py modify/modify | scope_serving:PW10→T31 | PASS PW10 -> T31 |
| PW10/T32 | src/townlet/demo/evaluation_view.py modify/read_only |  | PASS PW10 -> T32 |
| PW10/PW14 | src/townlet/exploration/curiosity_checkpoint.py modify/read_only | scope_serving:PW10→PW14 | PASS PW10 -> PW14 |
| PW10/PW11 |  | scope_serving:PW10→PW11 | PASS PW10 -> PW11 |
| PW10/T38 | src/townlet/demo/live_inference.py modify/read_only; src/townlet/training/transfer.py modify/read_only | scope_serving:PW10→T38 | PASS PW10 -> T38 |
| PW10/PW16 | src/townlet/demo/evaluation_view.py modify/read_only | scope_serving:PW10→PW16 | PASS PW10 -> PW16 |
| PW10/T40 |  | scope_serving:PW10→T40 | PASS PW10 -> T40 |
| T31/T32 | src/townlet/demo/evaluation_view.py read_only/read_only | isolated_session:T31→T32 | PASS T31 -> T32 |
| T31/T38 | src/townlet/demo/live_inference.py modify/read_only | isolated_session:T31→T38 | PASS T31 -> T38 |
| T31/PW16 | src/townlet/demo/evaluation_view.py read_only/read_only |  | PASS T31 -> PW16 |
| T31/T40 |  | isolated_session:T31→T40 | PASS T31 -> T40 |
| T32/PW16 | src/townlet/demo/evaluation_view.py read_only/read_only |  | PASS T32 -> PW16 |
| T32/T40 | scripts/evaluate_policy.py create/read_only | current_evaluator:T32→T40 | PASS T32 -> T40 |
| T33/T34 | src/townlet/demo/database.py modify/read_only; src/townlet/recording/receipts.py create/read_only; src/townlet/recording/recorder.py modify/read_only | recording_receipt:T33→T34 | PASS T33 -> T34 |
| T33/T35 | src/townlet/demo/database.py modify/modify | recording_receipt:T33→T35 | PASS T33 -> T35 |
| T33/PW11 | src/townlet/demo/database.py modify/modify |  | PASS T33 -> PW11 |
| T33/T39 | src/townlet/demo/database.py modify/read_only; src/townlet/recording/recorder.py modify/read_only | recording_receipt:T33→T39 | PASS T33 -> T39 |
| T34/T35 | src/townlet/demo/database.py read_only/modify | cleanup:T34→T35 | PASS T34 -> T35 |
| T34/T36 | src/townlet/demo/runner.py modify/modify | cleanup:T34→T36 | PASS T34 -> T36 |
| T34/PW11 | src/townlet/demo/database.py read_only/modify |  | PASS T34 -> PW11 |
| T34/T38 | src/townlet/demo/runner.py modify/read_only |  | PASS T34 -> T38 |
| T34/T39 | src/townlet/demo/database.py read_only/read_only; src/townlet/recording/recorder.py read_only/read_only | cleanup:T34→T39 | PASS T34 -> T39 |
| PW12/T35 | src/townlet/population/runtime_registry.py read_only/modify |  | PASS PW12 -> T35 |
| PW12/PW13 | src/townlet/exploration/world_curiosity_state.py read_only/read_only; tests/test_townlet/fixtures/bac_curiosity/world_snapshot.py create/read_only | world_snapshot_inventory:PW12→PW13 | PASS PW12 -> PW13 |
| PW12/PW14 | tests/test_townlet/fixtures/bac_curiosity/world_snapshot.py create/read_only | world_snapshot_inventory:PW12→PW14 | PASS PW12 -> PW14 |
| PW12/PW11 | src/townlet/population/runtime_registry.py read_only/modify |  | PASS PW12 -> PW11 |
| PW12/PW15 |  | world_snapshot_inventory:PW12→PW15 | PASS PW12 -> PW15 |
| PW12/PW16 | src/townlet/exploration/world_curiosity_state.py read_only/read_only | world_snapshot_inventory:PW12→PW16 | PASS PW12 -> PW16 |
| T35/T36 | src/townlet/training/clock_ledger.py read_only/read_only | sink_units:T35→T36 | PASS T35 -> T36 |
| T35/PW11 | src/townlet/demo/database.py modify/modify; src/townlet/population/runtime_registry.py modify/modify; src/townlet/training/tensorboard_logger.py modify/modify |  | PASS T35 -> PW11 |
| T35/T39 | src/townlet/demo/database.py modify/read_only; src/townlet/training/tensorboard_logger.py modify/read_only | sink_units:T35→T39 | PASS T35 -> T39 |
| T36/T37 |  | effective_telemetry:T36→T37 | PASS T36 -> T37 |
| T36/T38 | src/townlet/demo/runner.py modify/read_only | effective_telemetry:T36→T38 | PASS T36 -> T38 |
| T36/T39 |  | effective_telemetry:T36→T39 | PASS T36 -> T39 |
| PW13/PW14 | src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only; tests/test_townlet/fixtures/bac_curiosity/world_snapshot.py read_only/read_only |  | PASS read_only_context |
| PW13/PW11 | src/townlet/config/exploration_policy.py read_only/modify | private_update_evidence:PW13→PW11 | PASS PW13 -> PW11 |
| PW13/PW15 | src/townlet/exploration/scoped_curiosity.py read_only/read_only |  | PASS read_only_context |
| PW13/T37 |  | private_update_evidence:PW13→T37 | PASS PW13 -> T37 |
| PW13/T38 |  | private_update_evidence:PW13→T38 | PASS PW13 -> T38 |
| PW13/T39 |  | private_update_evidence:PW13→T39 | PASS PW13 -> T39 |
| PW13/PW16 | src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only; src/townlet/exploration/world_curiosity_state.py read_only/read_only | private_update_evidence:PW13→PW16 | PASS PW13 -> PW16 |
| PW14/PW11 | src/townlet/config/exploration_policy.py read_only/modify | private_lifecycle_evidence:PW14→PW11 | PASS PW14 -> PW11 |
| PW14/PW15 | src/townlet/exploration/scoped_curiosity.py read_only/read_only |  | PASS read_only_context |
| PW14/T37 |  | private_lifecycle_evidence:PW14→T37 | PASS PW14 -> T37 |
| PW14/T38 |  | private_lifecycle_evidence:PW14→T38 | PASS PW14 -> T38 |
| PW14/T39 |  | private_lifecycle_evidence:PW14→T39 | PASS PW14 -> T39 |
| PW14/PW16 | src/townlet/config/exploration_policy.py read_only/read_only; src/townlet/exploration/scoped_curiosity.py read_only/read_only | private_lifecycle_evidence:PW14→PW16 | PASS PW14 -> PW16 |
| PW11/T37 |  | scope_telemetry:PW11→T37 | PASS PW11 -> T37 |
| PW11/T38 |  | scope_telemetry:PW11→T38 | PASS PW11 -> T38 |
| PW11/T39 | src/townlet/demo/database.py modify/read_only; src/townlet/training/tensorboard_logger.py modify/read_only | scope_telemetry:PW11→T39 | PASS PW11 -> T39 |
| PW11/PW16 | src/townlet/config/exploration_policy.py modify/read_only | scope_telemetry:PW11→PW16 | PASS PW11 -> PW16 |
| PW15/T37 | src/townlet/population/vectorized.py read_only/read_only | c09_private_boundary:PW15→T37 | PASS PW15 -> T37 |
| PW15/T38 |  | c09_private_boundary:PW15→T38 | PASS PW15 -> T38 |
| PW15/T39 |  | c09_private_boundary:PW15→T39 | PASS PW15 -> T39 |
| PW15/PW16 | src/townlet/exploration/scoped_curiosity.py read_only/read_only | c09_private_boundary:PW15→PW16 | PASS PW15 -> PW16 |
| T37/T40 |  | joint_learning:T37→T40 | PASS T37 -> T40 |
| T38/T40 |  | joint_restart:T38→T40 | PASS T38 -> T40 |
| T39/T40 |  | joint_output:T39→T40 | PASS T39 -> T40 |
| PW16/T40 |  | strict_cohort:PW16→T40 | PASS PW16 -> T40 |

## EF400 exact changed contexts

T03 5/4600; PW01 5/2700; T24 4/1970; T29 4/3250; T36 4/2430. F01 5/2750. All other worker/reviewer/lens contexts unchanged; all22 final lenses remain≤5/5000. Current T18 release actual/probe contexts remain separate from future growth.

## Current interface registry

| Contract | Producer | Consumers | Published contract |
|---|---|---|---|
| options | T02 | T08,T18,T18a,T12,T13,T14,T17,T21 | P1 BaCOptions/selected modes/preset roles |
| exploration_policy | T18a | T03,T18b,T18c,T18d,T18e,T18f,PW01,PW05 | P5a ResolvedExplorationPolicy and drive/training precedence; published API receipt /workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/task-T18a-report.md requires authored options→RP final selected batch/capacity→overall options materialization, without premature training32 validation or inactive-preset loss. |
| effective_run | T03 | T03a,T05,T06,T16,T18f,T24,T26,T27,T29,T32,T36,T38 | P1 EffectiveRunConfig + authored/execution identities |
| resolved_launch | T05 | T06,T07,T32,T38 | ResolvedLaunch/resolve_launch + content transport |
| approved_archive | T03a | T10,T11,T12,T15,T24,T25,T26,T27,T38 | P2 approved-A envelope/archive/query/export; empty active replay |
| replay_schema | T08 | T09,T10,T11,T12,T13,T14,T15,T16,T19,T25,T37 | P2 ReplayRequest/Readiness/Batch/SamplingReceipt + legality/lengths |
| active_selection | T08a | T15,T18f,T27,T37 | Strict producer API: `epsilon_greedy_action_selection_eligible(q_values, epsilons, action_masks: Tensor \| None, *, eligible: Tensor[bool,N])`. Supply actual eligibility; diagnose a live eligible empty mask before sampling. Inactive rows use unmasked argmax as transport without RNG draws. Preserved legacy `epsilon_greedy_action_selection(..., action_masks=None)` remains a no-eligibility transport adapter, with exact zero illegal weights on valid masked rows. T15/T18d/T27 must use the strict API or truthful filter/select/scatter; never infer active membership from an empty mask or fabricated temp dones=False. |
| successor_mask | T09 | T15,T37,T38 | T09 actual producer receipt: ENV.step owns/clones `info['successor_action_masks']` bool[N,A] after the same committed successor observation/status/hour. Terminal all-false is valid; live empty diagnoses. The stored successor mask is never inferred from a later environment state. |
| uniform_history | T10 | T15,T25,T37,T38 | Uniform captured storage/readiness/restore; old4 archive |
| per_history | T11,T13 | T15,T25,T37,T38 | PER captured storage/priority alignment + old4 archive |
| sequence_history | T12,T14 | T15,T25,T37,T38 | Real lengths/retained readiness/window IDs + old5 archive |
| per_estimator | T13 | T14,T15,T37 | P3 ordered conditional/replacement probability/weight receipt |
| learner | T15 | T16,T19,T25,T37,T38 | Actual legal targets/window objective/warmup and successful-update clocks |
| representation | T17 | T28,T29,T30,T37,T38,T40 | P4 linear/interaction encoder identity and exact learned parameter keys |
| rnd_service | T18 | T18d,T25,T37,T38,PW02,PW04 | P5 bounded FIFO/tail/normalization service receipt |
| count_provider | T18b | T18d,T18e,T18f,T25,T37,T38,PW02,PW03,PW04 | P5a signed quantization/LRU/count novelty/owned state |
| icm_provider | T18c | T18d,T18e,T18f,T25,T37,T38,PW02,PW03,PW04 | P5a actual s,a,s-prime ICM loss/service/owned state |
| provider_runtime | T18d | T18e,T18f,T25,T27,T30,T37,T38 | P5a all-five factory/facade/epsilon/runtime scale/continuation |
| canonical_reward | T18e | T18f,T25,T35,T37,T38,T39 | P5a bound provider phase + runtime/base/modifiers exactly once |
| owned_events | T19 | T18d,T18f,T20,T21,T23,T24,T25,T26,T34,T35,T36,T37,T38,T39 | P5 LaneOutcome identity/canonical components + ClockLedger |
| curriculum | T20,T21 | T22,T23,T26,T27,T35,T37,T38 | P6 completed fractions/dwell/adaptation and per-lane decisions |
| world_multiplier | T22 | T23,T37 | P6 scalar/vector per-world depletion API |
| curriculum_route | T23 | T24,T25,T26,T37,T38 | Once-only outcome commitment + all-lane forwarding |
| checkpoint_contract | T24 | T25,T26,T27,T28,T30,T34,T38 | P7 load modes/numeric selected-run identity/prepared boundary |
| population_install | T25 | T26,T27,T30,T38 | P2/P5/P7 atomic archive/current replay/provider/ledger install |
| runner_boundary | T26 | T27,T34,T36,T38 | P7 committed epsilon/next episode/cadence/final transaction |
| evaluation_view | T27 | T31,T32,T38,T40 | P7 EvaluationRunView/mode/one reset/recorded-Q reuse |
| partial_transfer | T28 | T30,T38 | P7 strict/partial per-parameter TokenRosterReport |
| artifact_identity | T29 | T30,T38 | P1 coherent old/current semantic import |
| transfer_artifact | T30 | T38 | P7 TransferArtifact/fresh-or-retained target state report |
| isolated_session | T31 | T32,T38,T40 | P7 process-owned inference load/reset/play/display contract |
| current_evaluator | T32 | T40 | Current declared four-family CLI and preserved historical FF protocol |
| recording_receipt | T33 | T34,T35,T39 | P8 acceptance fence/ordered drain/durable file-index receipt |
| cleanup | T34 | T35,T36,T39 | P8 drain-before-DB-close + explicit failures/status |
| sink_units | T35 | T36,T39 | P5/P8 owned SQL/TB/registry canonical outputs and units |
| effective_telemetry | T36 | T37,T38,T39 | P1/P5/P7 actual settings/clock/intervention identities |
| joint_learning | T37 | T40 | Current authored family/provider/replay support matrix |
| joint_restart | T38 | T40 | Current full/approved archive/transfer/serving cross-seam evidence |
| joint_output | T39 | T40 | Owned durable real sink concordance evidence |
| scope_policy | PW01 | PW02,PW05,PW06,PW07,PW08,PW09,PW10,PW11,PW12,PW13,PW14,PW15,PW16,T12,T13,T14,T17,T18b,T18c,T21 | Explicit shared default/per_world ownership identity, stable WorldId/seed derivation |
| private_rng | PW02 | PW03,PW04,PW05,PW06,PW07,PW08,PW13,PW14,PW15 | Owned RNG domains/global restoration and stamp/cursor initialization |
| local_service | PW04 | PW03,PW05,T18d,T25,PW13,PW14 | Per-world admission/service/optimizer/loss clocks with current native POP validator coherence |
| backend_factory | PW03 | PW05,T18d | Existing five backend classes and disjoint instances; no duplicated algorithms |
| curiosity_bank | PW05 | PW06,PW07,PW08,PW13,PW14,PW15,PW16,T18d,T18e | World-ID registry, vector reward scales, private mutable instances and real updates |
| scope_restore | PW06,PW07 | PW08,PW09,PW10,PW14,PW16,T18d | Strict off-side ID/binding restore and explicit fresh/clone conversion/archive policy |
| scope_load | PW09 | T25,PW10,PW14,PW16,T38 | Top-level mode/identity dispatch and atomic refusal |
| scope_serving | PW10 | T31,PW11,PW14,PW16,T38,T40 | Explicit target/source-world/update policy; no lane0 clone broadcast |
| scope_telemetry | PW11 | PW16,T37,T38,T39 | Truthful per-world values, units, origin and coupled shared-mode guarantee |
| world_snapshot_inventory | PW12 | PW13,PW14,PW15,PW16 | Named complete present world-state/RNG owner inventory; immutable row snapshots |
| private_update_evidence | PW13 | PW11,PW16,T37,T38,T39 | Real predictor/ICM updates, counts/LRU/anneal and strict reward/full-state differential |
| private_lifecycle_evidence | PW14 | PW11,PW16,T37,T38,T39 | Private tails/reset/resume/conversion and preserved historical A/shared access |
| c09_private_boundary | PW15 | PW16,T37,T38,T39 | Own-lane actual controller application versus allowed shared-Q feedback |
| strict_cohort | PW16 | T40 | Truthful both-scope support matrix and finite additional 12-run strict cohort |
| inactive_action_admission | T09a | T15,T18e,PW12,PW13,PW14,PW15,T37,T38,T39 | Actual eligible-on-entry rows alone may execute physical action side effects; completed transport slots are inert; terminal-causing live action still executes once. |
| staged_scoped_checkpoint_consumer | PW08a | PW08,T24,PW09,T25,PW14,T38 | prepare_scoped_curiosity_payload(payload, *, target_descriptor, load_mode, conversion_policy) -> CuriosityRestoreCandidate; accepted CP off-side preparation and compatible existing shared/current paths before scoped POP producer. |

## Preserved completion criteria

G1–G7/B1/B2, all early-full triggers, final22 same-SHA source/spec/design lenses and independent synthesis, final repository/coverage/slow/hardware/remote-CI, original T40 plus12-run strict cohort, historicalA/shared defaults/explicit per_world and zero unresolved P1/P2/zero unapproved in-scope gaps remain unchanged. T03 exact P1/RP selected-context/cache1.40 controls remain in its own unchanged specification text. PW12 full named owner evidence and finalF22 still owed. Root owns progress/ledger/source/index and final disposition.


## Effective HC700/test400 source floor — latest routine override

Nine packages including T03 are released; T03 qualified source1c995109/tree d3c1f499/full5865. Current receipt HEAD1f9d831a. The following inventory ceilings replace prior HC450/test350 rows only. Source paths, requirements, task count66, lens count22, interfaces and dependency edges are unchanged. Root authorized because actual formatted HC grew while exact archive/validation requirements remain. No approval or scope reduction is inferred.

| Task | Whole files/projected lines |
|---|---:|
| T03a | 5/3100 |
| T10 | 4/2150 |
| T11 | 4/2300 |
| T12 | 5/3000 |
| PW06 | 5/2550 |
| PW07 | 5/2550 |

Final F02 is5/4650; all22 lenses remain <=5/5000. Prior metadata archived at /workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/archives/pre-HC700-874260f4439b. Current tasks SHA256 26dbf1344343f84b78cd553eceaad3757d67620acc2f0de7448a048220a0829e; final lenses d39f988849f6cbf572c0c62f9458140da48d2b9c9f280027f313cbd627ec36d7. Active execution briefs are wave03/{T03a,T04,PW01}-brief.md; older extracted briefs are historical estimates and must be recounted at next dispatch. No code or approved plan/addendum byte changed by this metadata update.


## Reviewed wave04 interface clarification

Exact artifact548523c1...06b1 has Astra MEDIUM technical PASS. T10 may modify its existing HC source for explicit standalone replay provenance; no new source path or task. Every affected HC pair remains ordered by existing DAG. T33 preserves canonical v1 and adds a separately owned strict recording-index family with complete lifecycle. Source floors: [('T10', 4, 2200), ('T33', 4, 2300), ('T34', 5, 3700), ('T35', 5, 2480), ('PW11', 5, 3300), ('T39', 4, 2700)]. All66 task and22 lens inventories remain <=5/5000; F14=5/2900. Mutating shared-file pairs now304. Source/gates/owner requirements unchanged. Prior metadata archived at /workspace/hamlet/.superpowers/sdd/2026-11-01-bac-remediation-upgrades/archives/pre-wave04-interface-6280df2a4fa2.
