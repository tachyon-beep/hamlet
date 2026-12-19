# Exploration experiment on L0_5: results

Design `declared`: seeds [42, 43, 44], 500000 live transitions per run, study cohort sequences 1 to 10, fresh cohort sequences 31 to 50. Training and evaluation devices were cpu.

## Training runs

| Arm | Seed | Batch episodes | Transitions | Optimizer updates | Final epsilon | Device | Launches | Seconds, last launch |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| control | 42 | 828 | 499994 | 18765 | 0.0158 | cpu | 1 | 3675 |
| control | 43 | 830 | 499993 | 18187 | 0.0156 | cpu | 1 | 3651 |
| control | 44 | 832 | 500000 | 18835 | 0.0154 | cpu | 1 | 3661 |
| treatment | 42 | 1358 | 499998 | 19618 | 0.5070 | cpu | 1 | 3904 |
| treatment | 43 | 1357 | 499998 | 19434 | 0.5073 | cpu | 1 | 3856 |
| treatment | 44 | 1358 | 499996 | 19586 | 0.5070 | cpu | 1 | 3869 |

A run with more than one launch was interrupted and continued from its last checkpoint.

## Pipeline checks

| Check | Result |
| --- | --- |
| WAIT and the uniform baseline equal the study on the study cohort | True |
| Baselines identical across all runs | True |
| Long evaluations match the corresponding study prefix | True |

The declaration needs the first check to be True and every control seed to be close enough.

The control against the study's L0_5 runs, on the study cohort at the declared exploration:

| Seed | Batch episodes, here / study | Transitions | Optimizer updates | Mean steps | Return | WAIT share | Same run | Same evaluation | Close enough |
| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 42 | 828 / 828 | 499994 / 499994 | 18765 / 18765 | 100.30 / 100.30 | 66.34 / 66.34 | 0.952 / 0.952 | True | True | True |
| 43 | 830 / 830 | 499993 / 499993 | 18187 / 18187 | 100.30 / 100.30 | 65.36 / 65.36 | 0.982 / 0.982 | True | True | True |
| 44 | 832 / 832 | 500000 / 500000 | 18835 / 18835 | 99.95 / 99.95 | 66.15 / 66.15 | 0.949 / 0.949 | True | True | True |

## Held-out evaluation, fresh cohort (sequences 31 to 50)

Greedy is exploration off. Declared is the evaluation's declared epsilon of 0.01. W/T/L counts world episodes longer than, equal to and shorter than WAIT on the same start. Bands: wait 99 or fewer steps, energy 100 to 180, partial 181 to 999, cap 1,000.

| Arm | Seed | Setting | World episodes | Mean steps | Median | Min | Max | Mean return | W/T/L vs WAIT | wait / energy / partial / cap | WAIT share | SLEEPs | SLEEPs below 0.3 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| control | 42 | greedy | 40 | 99.00 | 99 | 99 | 99 | 64.99 | 0/40/0 | 40 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| control | 42 | declared | 40 | 99.92 | 99 | 96 | 178 | 66.28 | 1/20/19 | 39 / 1 / 0 / 0 | 0.953 | 162 | 0 |
| control | 43 | greedy | 40 | 99.00 | 99 | 99 | 99 | 64.99 | 0/40/0 | 40 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| control | 43 | declared | 40 | 99.92 | 99 | 96 | 178 | 66.28 | 1/20/19 | 39 / 1 / 0 / 0 | 0.953 | 162 | 0 |
| control | 44 | greedy | 40 | 99.00 | 99 | 99 | 99 | 64.99 | 0/40/0 | 40 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| control | 44 | declared | 40 | 97.90 | 98.5 | 96 | 99 | 64.37 | 0/20/20 | 40 / 0 / 0 / 0 | 0.993 | 0 | 0 |
| treatment | 42 | greedy | 40 | 99.00 | 99 | 99 | 99 | 64.99 | 0/40/0 | 40 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| treatment | 42 | declared | 40 | 97.90 | 98.5 | 96 | 99 | 64.37 | 0/20/20 | 40 / 0 / 0 / 0 | 0.993 | 0 | 0 |
| treatment | 43 | greedy | 40 | 99.00 | 99 | 99 | 99 | 64.99 | 0/40/0 | 40 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| treatment | 43 | declared | 40 | 97.90 | 98.5 | 96 | 99 | 64.37 | 0/20/20 | 40 / 0 / 0 / 0 | 0.993 | 0 | 0 |
| treatment | 44 | greedy | 40 | 99.00 | 99 | 99 | 99 | 64.99 | 0/40/0 | 40 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| treatment | 44 | declared | 40 | 97.90 | 98.5 | 96 | 99 | 64.37 | 0/20/20 | 40 / 0 / 0 / 0 | 0.993 | 0 | 0 |
| baseline | | wait | 40 | 99.00 | 99 | 99 | 99 | 64.99 | 0/40/0 | 40 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| baseline | | random | 40 | 37.62 | 37 | 24 | 64 | 26.48 | 0/0/40 | 40 / 0 / 0 / 0 | 0.144 | 5 | 1 |

## Held-out evaluation, study cohort (sequences 1 to 10)

Greedy is exploration off. Declared is the evaluation's declared epsilon of 0.01. W/T/L counts world episodes longer than, equal to and shorter than WAIT on the same start. Bands: wait 99 or fewer steps, energy 100 to 180, partial 181 to 999, cap 1,000.

| Arm | Seed | Setting | World episodes | Mean steps | Median | Min | Max | Mean return | W/T/L vs WAIT | wait / energy / partial / cap | WAIT share | SLEEPs | SLEEPs below 0.3 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| control | 42 | greedy | 20 | 99.00 | 99 | 99 | 99 | 64.99 | 0/20/0 | 20 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| control | 42 | declared | 20 | 100.30 | 97 | 92 | 165 | 66.34 | 1/6/13 | 19 / 1 / 0 / 0 | 0.952 | 69 | 0 |
| control | 43 | greedy | 20 | 99.00 | 99 | 99 | 99 | 64.99 | 0/20/0 | 20 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| control | 43 | declared | 20 | 100.30 | 97 | 92 | 165 | 65.36 | 1/6/13 | 19 / 1 / 0 / 0 | 0.982 | 10 | 1 |
| control | 44 | greedy | 20 | 99.00 | 99 | 99 | 99 | 64.99 | 0/20/0 | 20 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| control | 44 | declared | 20 | 99.95 | 97 | 92 | 158 | 66.15 | 1/6/13 | 19 / 1 / 0 / 0 | 0.949 | 69 | 0 |
| treatment | 42 | greedy | 20 | 99.00 | 99 | 99 | 99 | 64.99 | 0/20/0 | 20 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| treatment | 42 | declared | 20 | 100.30 | 97 | 92 | 165 | 66.34 | 1/6/13 | 19 / 1 / 0 / 0 | 0.952 | 69 | 0 |
| treatment | 43 | greedy | 20 | 99.00 | 99 | 99 | 99 | 64.99 | 0/20/0 | 20 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| treatment | 43 | declared | 20 | 96.85 | 97 | 92 | 99 | 63.70 | 0/6/14 | 20 / 0 / 0 / 0 | 0.987 | 0 | 0 |
| treatment | 44 | greedy | 20 | 99.00 | 99 | 99 | 99 | 64.99 | 0/20/0 | 20 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| treatment | 44 | declared | 20 | 96.85 | 97 | 92 | 99 | 63.70 | 0/6/14 | 20 / 0 / 0 / 0 | 0.987 | 0 | 0 |
| baseline | | wait | 20 | 99.00 | 99 | 99 | 99 | 64.99 | 0/20/0 | 20 / 0 / 0 / 0 | 1.000 | 0 | 0 |
| baseline | | random | 20 | 39.90 | 37 | 35 | 61 | 27.96 | 0/0/20 | 20 / 0 / 0 / 0 | 0.119 | 5 | 2 |

## Treatment minus control, same seed, fresh cohort

| Setting | Mean steps, per seed | Mean | Sample SD | Descriptive 95% interval | Mean return, per seed |
| --- | --- | ---: | ---: | --- | --- |
| greedy | +0.00 / +0.00 / +0.00 | +0.00 | 0.00 | [0.000, 0.000] | +0.00 / +0.00 / +0.00 |
| declared | -2.02 / -2.02 / +0.00 | -1.35 | 1.17 | [-4.254, 1.554] | -1.91 / -1.91 / +0.00 |

## The declared rule

A seed is above WAIT if its greedy median on the fresh cohort is more than 99 steps. K is the number of training episodes of the recorded world with a SLEEP below 0.3 energy.

| Arm | Seed | Greedy median, fresh cohort | Above WAIT | Declared-exploration median | K |
| --- | ---: | ---: | --- | ---: | ---: |
| control | 42 | 99 | False | 99 | 14 |
| control | 43 | 99 | False | 99 | 17 |
| control | 44 | 99 | False | 98.5 | 12 |
| treatment | 42 | 99 | False | 98.5 | 28 |
| treatment | 43 | 99 | False | 98.5 | 32 |
| treatment | 44 | 99 | False | 98.5 | 16 |

Greedy and declared exploration fall on different sides of 99: no seed.

Control valid: True.

**Verdict: C: the learner does not meet the paying step even with more exploration.**

## Training-time behaviour

### Training behaviour: control__seed42

Level `L0_5_dual_resource`. 828 batch episodes, 499994 live transitions, epsilon 1.0000 at the first batch episode and 0.0158 at the last.
Sources: database yes, event files yes, recording yes, world w0.
The database's visits table, lane 0 only: 44 batch episodes with two or more successful interactions, 41 of them with a SLEEP.

#### All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 146 | 1.000 to 0.481 | 1176 | 42.67 | 6 | 0 | 141 | 302 | 0 | 0 |
| 2 | 147 to 254 | 0.479 to 0.280 | 864 | 57.81 | 11 | 0 | 74 | 365 | 0 | 0 |
| 3 | 255 to 343 | 0.279 to 0.179 | 712 | 70.28 | 24 | 1 | 67 | 658 | 0 | 0 |
| 4 | 344 to 422 | 0.178 to 0.121 | 632 | 79.35 | 26 | 0 | 33 | 368 | 0 | 0 |
| 5 | 423 to 495 | 0.120 to 0.084 | 584 | 85.88 | 22 | 3 | 28 | 456 | 0 | 0 |
| 6 | 496 to 566 | 0.083 to 0.059 | 568 | 88.30 | 7 | 1 | 7 | 228 | 0 | 0 |
| 7 | 567 to 633 | 0.058 to 0.042 | 536 | 92.37 | 15 | 3 | 16 | 835 | 0 | 0 |
| 8 | 634 to 698 | 0.042 to 0.030 | 520 | 96.53 | 23 | 10 | 23 | 1012 | 0 | 0 |
| 9 | 699 to 763 | 0.030 to 0.022 | 520 | 96.26 | 12 | 7 | 13 | 763 | 0 | 0 |
| 10 | 764 to 827 | 0.022 to 0.016 | 504 | 97.18 | 14 | 7 | 15 | 725 | 0 | 0 |
| all | 0 to 827 | 1.000 to 0.016 | 6616 | 75.48 | 160 | 32 | 417 | 5712 | 0 | 0 |

#### World w0, from its recording

Energy is the value before the action. The last three columns say what the network ranked first among the legal actions, whatever was played; they leave out the first decision of each episode.

| Block | Episodes | Decisions | On the bed | SLEEPs | SLEEPs below 0.3 | Below 0.2 | Episodes with a SLEEP below 0.3 | Greedy INTERACT on the bed below 0.3 | Greedy INTERACT on the bed at 0.3 or above | Greedy WAIT off the bed | Greedy move nearer the bed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | 147 | 6207 | 159 | 40 | 4 | 2 | 4 | 10/17 | 68/142 | 3269/5901 | 788/5901 |
| 2 | 108 | 6100 | 176 | 66 | 0 | 0 | 0 | 0/22 | 79/154 | 5210/5816 | 187/5816 |
| 3 | 89 | 6372 | 208 | 101 | 2 | 2 | 2 | 0/37 | 124/171 | 5743/6075 | 105/6075 |
| 4 | 79 | 6256 | 86 | 47 | 2 | 2 | 2 | 1/10 | 50/76 | 6002/6091 | 14/6091 |
| 5 | 73 | 6346 | 233 | 145 | 1 | 0 | 1 | 1/12 | 155/221 | 5988/6040 | 9/6040 |
| 6 | 71 | 6338 | 91 | 15 | 1 | 1 | 1 | 1/42 | 15/49 | 6131/6176 | 19/6176 |
| 7 | 67 | 6195 | 252 | 139 | 0 | 0 | 0 | 0/44 | 143/208 | 5832/5876 | 8/5876 |
| 8 | 65 | 6285 | 297 | 237 | 2 | 2 | 2 | 2/29 | 237/268 | 5892/5923 | 2/5923 |
| 9 | 65 | 6345 | 243 | 228 | 1 | 1 | 1 | 1/5 | 231/238 | 6024/6037 | 1/6037 |
| 10 | 64 | 6173 | 128 | 107 | 1 | 1 | 1 | 1/20 | 108/108 | 5954/5981 | 3/5981 |
| all | 828 | 62617 | 1873 | 1125 | 14 | 11 | 14 | 17/238 | 1210/1635 | 56045/59916 | 1136/59916 |

#### The energy bound against the recording

58 episodes of the recorded world had a SLEEP. The bound was below the true energy in 0 of them (it must be 0). Below 0.3: 14 episodes in truth, 0 certified by the bound. Below 0.2: 11 episodes in truth, 0 certified by the bound.

### Training behaviour: control__seed43

Level `L0_5_dual_resource`. 830 batch episodes, 499993 live transitions, epsilon 1.0000 at the first batch episode and 0.0157 at the last.
Sources: database yes, event files yes, recording yes, world w0.
The database's visits table, lane 0 only: 34 batch episodes with two or more successful interactions, 30 of them with a SLEEP.

#### All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 143 | 1.000 to 0.488 | 1152 | 43.50 | 4 | 0 | 117 | 205 | 0 | 0 |
| 2 | 144 to 254 | 0.486 to 0.280 | 888 | 56.59 | 5 | 0 | 82 | 277 | 0 | 0 |
| 3 | 255 to 342 | 0.279 to 0.180 | 704 | 71.08 | 19 | 0 | 49 | 178 | 0 | 0 |
| 4 | 343 to 421 | 0.179 to 0.121 | 632 | 78.53 | 18 | 1 | 35 | 386 | 0 | 0 |
| 5 | 422 to 495 | 0.121 to 0.084 | 592 | 85.12 | 14 | 1 | 14 | 295 | 0 | 0 |
| 6 | 496 to 565 | 0.083 to 0.059 | 560 | 89.10 | 10 | 2 | 10 | 113 | 0 | 0 |
| 7 | 566 to 633 | 0.059 to 0.042 | 544 | 91.87 | 7 | 1 | 9 | 213 | 0 | 0 |
| 8 | 634 to 699 | 0.042 to 0.030 | 528 | 94.27 | 5 | 0 | 6 | 83 | 0 | 0 |
| 9 | 700 to 765 | 0.030 to 0.022 | 528 | 95.89 | 11 | 4 | 11 | 524 | 0 | 0 |
| 10 | 766 to 829 | 0.022 to 0.016 | 504 | 96.45 | 11 | 6 | 12 | 532 | 0 | 0 |
| all | 0 to 829 | 1.000 to 0.016 | 6632 | 75.29 | 104 | 15 | 345 | 2806 | 0 | 0 |

#### World w0, from its recording

Energy is the value before the action. The last three columns say what the network ranked first among the legal actions, whatever was played; they leave out the first decision of each episode.

| Block | Episodes | Decisions | On the bed | SLEEPs | SLEEPs below 0.3 | Below 0.2 | Episodes with a SLEEP below 0.3 | Greedy INTERACT on the bed below 0.3 | Greedy INTERACT on the bed at 0.3 or above | Greedy WAIT off the bed | Greedy move nearer the bed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | 144 | 6278 | 192 | 35 | 9 | 5 | 8 | 20/47 | 16/145 | 3266/5942 | 937/5942 |
| 2 | 111 | 6221 | 97 | 16 | 2 | 2 | 2 | 1/33 | 15/64 | 5250/6013 | 195/6013 |
| 3 | 88 | 6236 | 141 | 31 | 2 | 2 | 2 | 0/23 | 35/118 | 5840/6007 | 33/6007 |
| 4 | 79 | 6328 | 104 | 46 | 1 | 0 | 1 | 0/20 | 52/84 | 6077/6145 | 14/6145 |
| 5 | 74 | 6322 | 106 | 47 | 1 | 1 | 1 | 2/48 | 49/58 | 6118/6142 | 4/6142 |
| 6 | 70 | 6176 | 70 | 0 | 0 | 0 | 0 | 0/29 | 0/41 | 6029/6036 | 1/6036 |
| 7 | 68 | 6267 | 64 | 0 | 0 | 0 | 0 | 0/8 | 0/56 | 6123/6135 | 0/6135 |
| 8 | 66 | 6248 | 66 | 6 | 1 | 1 | 1 | 1/24 | 7/42 | 6110/6116 | 0/6116 |
| 9 | 66 | 6297 | 56 | 15 | 1 | 1 | 1 | 0/7 | 15/49 | 6152/6175 | 3/6175 |
| 10 | 64 | 6227 | 122 | 105 | 1 | 1 | 1 | 1/17 | 105/105 | 6029/6041 | 0/6041 |
| all | 830 | 62600 | 1018 | 301 | 18 | 13 | 17 | 25/256 | 294/762 | 56994/60752 | 1187/60752 |

#### The energy bound against the recording

52 episodes of the recorded world had a SLEEP. The bound was below the true energy in 0 of them (it must be 0). Below 0.3: 17 episodes in truth, 0 certified by the bound. Below 0.2: 13 episodes in truth, 0 certified by the bound.

### Training behaviour: control__seed44

Level `L0_5_dual_resource`. 832 batch episodes, 500000 live transitions, epsilon 1.0000 at the first batch episode and 0.0155 at the last.
Sources: database yes, event files yes, recording yes, world w0.
The database's visits table, lane 0 only: 40 batch episodes with two or more successful interactions, 37 of them with a SLEEP.

#### All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 148 | 1.000 to 0.476 | 1192 | 42.08 | 3 | 0 | 173 | 464 | 0 | 0 |
| 2 | 149 to 257 | 0.474 to 0.276 | 872 | 57.27 | 12 | 0 | 88 | 425 | 0 | 0 |
| 3 | 258 to 346 | 0.274 to 0.177 | 712 | 70.31 | 17 | 0 | 77 | 608 | 0 | 0 |
| 4 | 347 to 425 | 0.176 to 0.119 | 632 | 79.77 | 29 | 2 | 45 | 637 | 0 | 0 |
| 5 | 426 to 497 | 0.118 to 0.083 | 576 | 86.14 | 28 | 6 | 33 | 691 | 0 | 0 |
| 6 | 498 to 567 | 0.082 to 0.058 | 560 | 89.10 | 12 | 2 | 14 | 316 | 0 | 0 |
| 7 | 568 to 634 | 0.058 to 0.042 | 536 | 93.39 | 16 | 7 | 18 | 1032 | 0 | 0 |
| 8 | 635 to 701 | 0.041 to 0.030 | 536 | 94.04 | 16 | 6 | 16 | 923 | 0 | 0 |
| 9 | 702 to 766 | 0.030 to 0.022 | 520 | 95.64 | 10 | 6 | 10 | 643 | 0 | 0 |
| 10 | 767 to 831 | 0.021 to 0.016 | 512 | 95.85 | 6 | 2 | 7 | 363 | 0 | 0 |
| all | 0 to 831 | 1.000 to 0.016 | 6648 | 75.11 | 149 | 31 | 481 | 6102 | 0 | 0 |

#### World w0, from its recording

Energy is the value before the action. The last three columns say what the network ranked first among the legal actions, whatever was played; they leave out the first decision of each episode.

| Block | Episodes | Decisions | On the bed | SLEEPs | SLEEPs below 0.3 | Below 0.2 | Episodes with a SLEEP below 0.3 | Greedy INTERACT on the bed below 0.3 | Greedy INTERACT on the bed at 0.3 or above | Greedy WAIT off the bed | Greedy move nearer the bed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | 149 | 6174 | 138 | 31 | 3 | 3 | 3 | 18/25 | 97/113 | 2725/5887 | 904/5887 |
| 2 | 109 | 6345 | 243 | 77 | 2 | 2 | 2 | 1/57 | 96/186 | 5249/5993 | 250/5993 |
| 3 | 89 | 6260 | 226 | 84 | 0 | 0 | 0 | 0/60 | 96/166 | 5710/5945 | 81/5945 |
| 4 | 79 | 6258 | 114 | 18 | 4 | 3 | 3 | 2/33 | 17/81 | 5970/6065 | 19/6065 |
| 5 | 72 | 6009 | 87 | 45 | 0 | 0 | 0 | 0/11 | 49/76 | 5799/5850 | 2/5850 |
| 6 | 70 | 6032 | 93 | 15 | 0 | 0 | 0 | 0/22 | 15/71 | 5824/5869 | 9/5869 |
| 7 | 67 | 6415 | 232 | 206 | 2 | 2 | 2 | 2/18 | 208/214 | 6115/6116 | 0/6116 |
| 8 | 67 | 6217 | 40 | 16 | 1 | 0 | 1 | 0/13 | 18/27 | 6071/6110 | 14/6110 |
| 9 | 65 | 6260 | 105 | 76 | 1 | 1 | 1 | 1/15 | 79/90 | 6075/6090 | 4/6090 |
| 10 | 65 | 6167 | 52 | 20 | 0 | 0 | 0 | 0/31 | 21/21 | 6025/6050 | 3/6050 |
| all | 832 | 62137 | 1330 | 588 | 13 | 11 | 12 | 24/285 | 696/1045 | 55563/59975 | 1286/59975 |

#### The energy bound against the recording

51 episodes of the recorded world had a SLEEP. The bound was below the true energy in 0 of them (it must be 0). Below 0.3: 12 episodes in truth, 0 certified by the bound. Below 0.2: 10 episodes in truth, 0 certified by the bound.

### Training behaviour: treatment__seed42

Level `L0_5_dual_resource`. 1358 batch episodes, 499998 live transitions, epsilon 1.0000 at the first batch episode and 0.5073 at the last.
Sources: database yes, event files yes, recording yes, world w0.
The database's visits table, lane 0 only: 39 batch episodes with two or more successful interactions, 35 of them with a SLEEP.

#### All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 162 | 1.000 to 0.922 | 1304 | 38.44 | 1 | 0 | 116 | 186 | 0 | 0 |
| 2 | 163 to 317 | 0.922 to 0.853 | 1240 | 40.33 | 2 | 0 | 118 | 156 | 0 | 0 |
| 3 | 318 to 464 | 0.853 to 0.793 | 1176 | 42.49 | 1 | 0 | 78 | 108 | 0 | 0 |
| 4 | 465 to 605 | 0.793 to 0.739 | 1128 | 44.27 | 1 | 0 | 68 | 102 | 0 | 0 |
| 5 | 606 to 742 | 0.739 to 0.690 | 1096 | 45.90 | 2 | 0 | 66 | 111 | 0 | 0 |
| 6 | 743 to 872 | 0.690 to 0.647 | 1040 | 47.75 | 2 | 0 | 73 | 129 | 0 | 0 |
| 7 | 873 to 999 | 0.646 to 0.607 | 1016 | 49.33 | 2 | 0 | 70 | 172 | 0 | 0 |
| 8 | 1000 to 1122 | 0.606 to 0.571 | 984 | 50.86 | 5 | 0 | 43 | 83 | 0 | 0 |
| 9 | 1123 to 1241 | 0.570 to 0.538 | 952 | 52.40 | 2 | 0 | 70 | 155 | 0 | 0 |
| 10 | 1242 to 1357 | 0.537 to 0.507 | 920 | 54.08 | 4 | 0 | 60 | 135 | 0 | 0 |
| all | 0 to 1357 | 1.000 to 0.507 | 10856 | 46.04 | 22 | 0 | 762 | 1337 | 0 | 0 |

#### World w0, from its recording

Energy is the value before the action. The last three columns say what the network ranked first among the legal actions, whatever was played; they leave out the first decision of each episode.

| Block | Episodes | Decisions | On the bed | SLEEPs | SLEEPs below 0.3 | Below 0.2 | Episodes with a SLEEP below 0.3 | Greedy INTERACT on the bed below 0.3 | Greedy INTERACT on the bed at 0.3 or above | Greedy WAIT off the bed | Greedy move nearer the bed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | 163 | 6240 | 121 | 26 | 4 | 4 | 4 | 15/20 | 81/101 | 2748/5956 | 1063/5956 |
| 2 | 155 | 6279 | 102 | 19 | 4 | 2 | 4 | 16/16 | 36/86 | 5250/6022 | 219/6022 |
| 3 | 147 | 6378 | 144 | 21 | 8 | 5 | 8 | 7/32 | 3/112 | 5973/6087 | 51/6087 |
| 4 | 141 | 6303 | 155 | 16 | 3 | 3 | 3 | 0/37 | 0/118 | 5995/6007 | 9/6007 |
| 5 | 137 | 6222 | 91 | 7 | 1 | 0 | 1 | 0/29 | 6/62 | 5985/5994 | 0/5994 |
| 6 | 130 | 6199 | 131 | 17 | 2 | 0 | 2 | 0/30 | 10/101 | 5926/5938 | 0/5938 |
| 7 | 127 | 6090 | 100 | 9 | 1 | 1 | 1 | 0/25 | 14/75 | 5851/5863 | 0/5863 |
| 8 | 123 | 6367 | 134 | 15 | 2 | 1 | 2 | 0/25 | 15/109 | 6106/6110 | 0/6110 |
| 9 | 119 | 6151 | 107 | 10 | 1 | 0 | 1 | 0/23 | 9/84 | 5919/5925 | 0/5925 |
| 10 | 116 | 6282 | 115 | 14 | 2 | 0 | 2 | 0/23 | 13/92 | 6050/6051 | 0/6051 |
| all | 1358 | 62511 | 1200 | 154 | 28 | 16 | 28 | 38/260 | 187/940 | 55803/59953 | 1342/59953 |

#### The energy bound against the recording

97 episodes of the recorded world had a SLEEP. The bound was below the true energy in 0 of them (it must be 0). Below 0.3: 28 episodes in truth, 0 certified by the bound. Below 0.2: 16 episodes in truth, 0 certified by the bound.

### Training behaviour: treatment__seed43

Level `L0_5_dual_resource`. 1357 batch episodes, 499998 live transitions, epsilon 1.0000 at the first batch episode and 0.5075 at the last.
Sources: database yes, event files yes, recording yes, world w0.
The database's visits table, lane 0 only: 27 batch episodes with two or more successful interactions, 23 of them with a SLEEP.

#### All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 162 | 1.000 to 0.922 | 1304 | 38.58 | 0 | 0 | 108 | 141 | 0 | 0 |
| 2 | 163 to 316 | 0.922 to 0.854 | 1232 | 40.43 | 0 | 0 | 102 | 155 | 0 | 0 |
| 3 | 317 to 463 | 0.853 to 0.793 | 1176 | 42.51 | 1 | 0 | 73 | 108 | 0 | 0 |
| 4 | 464 to 604 | 0.793 to 0.739 | 1128 | 44.23 | 1 | 0 | 80 | 111 | 0 | 0 |
| 5 | 605 to 740 | 0.739 to 0.691 | 1088 | 46.05 | 1 | 0 | 66 | 92 | 0 | 0 |
| 6 | 741 to 871 | 0.690 to 0.647 | 1048 | 47.73 | 0 | 0 | 65 | 86 | 0 | 0 |
| 7 | 872 to 999 | 0.647 to 0.607 | 1024 | 48.81 | 4 | 0 | 52 | 67 | 0 | 0 |
| 8 | 1000 to 1121 | 0.606 to 0.571 | 976 | 51.12 | 1 | 0 | 64 | 82 | 0 | 0 |
| 9 | 1122 to 1240 | 0.571 to 0.538 | 952 | 52.58 | 1 | 0 | 53 | 93 | 0 | 0 |
| 10 | 1241 to 1356 | 0.538 to 0.508 | 920 | 54.15 | 1 | 0 | 64 | 131 | 0 | 0 |
| all | 0 to 1356 | 1.000 to 0.508 | 10848 | 46.08 | 10 | 0 | 727 | 1066 | 0 | 0 |

#### World w0, from its recording

Energy is the value before the action. The last three columns say what the network ranked first among the legal actions, whatever was played; they leave out the first decision of each episode.

| Block | Episodes | Decisions | On the bed | SLEEPs | SLEEPs below 0.3 | Below 0.2 | Episodes with a SLEEP below 0.3 | Greedy INTERACT on the bed below 0.3 | Greedy INTERACT on the bed at 0.3 or above | Greedy WAIT off the bed | Greedy move nearer the bed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | 163 | 6253 | 127 | 15 | 4 | 3 | 4 | 26/37 | 9/90 | 3457/5963 | 900/5963 |
| 2 | 154 | 6259 | 156 | 28 | 6 | 5 | 6 | 20/36 | 23/120 | 5262/5949 | 187/5949 |
| 3 | 147 | 6244 | 131 | 12 | 2 | 2 | 2 | 0/36 | 1/95 | 5929/5966 | 7/5966 |
| 4 | 141 | 6299 | 168 | 12 | 4 | 2 | 4 | 0/58 | 1/110 | 5956/5990 | 13/5990 |
| 5 | 136 | 6438 | 157 | 17 | 4 | 3 | 4 | 0/22 | 0/135 | 6143/6145 | 0/6145 |
| 6 | 131 | 6261 | 139 | 16 | 5 | 3 | 5 | 0/25 | 3/114 | 5987/5991 | 0/5991 |
| 7 | 128 | 6143 | 81 | 6 | 2 | 2 | 2 | 0/23 | 0/58 | 5934/5934 | 0/5934 |
| 8 | 122 | 6148 | 120 | 6 | 2 | 0 | 2 | 0/30 | 0/90 | 5906/5906 | 0/5906 |
| 9 | 119 | 6114 | 109 | 6 | 0 | 0 | 0 | 0/23 | 3/86 | 5886/5886 | 0/5886 |
| 10 | 116 | 6287 | 155 | 15 | 3 | 2 | 3 | 0/29 | 9/126 | 6011/6016 | 0/6016 |
| all | 1357 | 62446 | 1343 | 133 | 32 | 22 | 32 | 46/319 | 49/1024 | 56471/59746 | 1107/59746 |

#### The energy bound against the recording

99 episodes of the recorded world had a SLEEP. The bound was below the true energy in 0 of them (it must be 0). Below 0.3: 32 episodes in truth, 0 certified by the bound. Below 0.2: 22 episodes in truth, 0 certified by the bound.

### Training behaviour: treatment__seed44

Level `L0_5_dual_resource`. 1358 batch episodes, 499996 live transitions, epsilon 1.0000 at the first batch episode and 0.5073 at the last.
Sources: database yes, event files yes, recording yes, world w0.
The database's visits table, lane 0 only: 29 batch episodes with two or more successful interactions, 22 of them with a SLEEP.

#### All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 164 | 1.000 to 0.921 | 1320 | 38.07 | 0 | 0 | 93 | 122 | 0 | 0 |
| 2 | 165 to 317 | 0.921 to 0.853 | 1224 | 40.66 | 4 | 0 | 102 | 157 | 0 | 0 |
| 3 | 318 to 465 | 0.853 to 0.793 | 1184 | 42.32 | 0 | 0 | 84 | 109 | 0 | 0 |
| 4 | 466 to 606 | 0.792 to 0.739 | 1128 | 44.40 | 0 | 0 | 78 | 110 | 0 | 0 |
| 5 | 607 to 740 | 0.738 to 0.691 | 1072 | 46.46 | 1 | 0 | 78 | 96 | 0 | 0 |
| 6 | 741 to 872 | 0.690 to 0.647 | 1056 | 47.66 | 0 | 0 | 73 | 95 | 0 | 0 |
| 7 | 873 to 998 | 0.646 to 0.607 | 1008 | 49.56 | 2 | 0 | 65 | 90 | 0 | 0 |
| 8 | 999 to 1121 | 0.607 to 0.571 | 984 | 50.70 | 1 | 0 | 49 | 73 | 0 | 0 |
| 9 | 1122 to 1241 | 0.571 to 0.538 | 960 | 52.10 | 1 | 0 | 53 | 70 | 0 | 0 |
| 10 | 1242 to 1357 | 0.537 to 0.507 | 920 | 53.94 | 6 | 0 | 59 | 91 | 0 | 0 |
| all | 0 to 1357 | 1.000 to 0.507 | 10856 | 46.04 | 15 | 0 | 734 | 1013 | 0 | 0 |

#### World w0, from its recording

Energy is the value before the action. The last three columns say what the network ranked first among the legal actions, whatever was played; they leave out the first decision of each episode.

| Block | Episodes | Decisions | On the bed | SLEEPs | SLEEPs below 0.3 | Below 0.2 | Episodes with a SLEEP below 0.3 | Greedy INTERACT on the bed below 0.3 | Greedy INTERACT on the bed at 0.3 or above | Greedy WAIT off the bed | Greedy move nearer the bed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| 1 | 165 | 6272 | 113 | 10 | 2 | 2 | 2 | 21/28 | 28/85 | 2869/5994 | 1016/5994 |
| 2 | 153 | 6125 | 142 | 21 | 4 | 2 | 3 | 12/29 | 5/113 | 5211/5830 | 215/5830 |
| 3 | 148 | 6358 | 146 | 17 | 4 | 2 | 4 | 5/33 | 2/113 | 5991/6064 | 16/6064 |
| 4 | 141 | 6051 | 111 | 16 | 0 | 0 | 0 | 1/21 | 1/90 | 5772/5799 | 19/5799 |
| 5 | 134 | 6195 | 130 | 10 | 3 | 2 | 3 | 0/33 | 0/97 | 5927/5931 | 1/5931 |
| 6 | 132 | 6276 | 170 | 15 | 1 | 0 | 1 | 0/41 | 8/129 | 5970/5974 | 0/5974 |
| 7 | 126 | 6192 | 151 | 6 | 0 | 0 | 0 | 0/34 | 2/117 | 5913/5915 | 0/5915 |
| 8 | 123 | 6191 | 136 | 11 | 0 | 0 | 0 | 0/35 | 4/101 | 5929/5932 | 0/5932 |
| 9 | 120 | 6379 | 117 | 9 | 1 | 0 | 1 | 0/39 | 2/78 | 6142/6142 | 0/6142 |
| 10 | 116 | 6074 | 118 | 8 | 2 | 1 | 2 | 0/43 | 0/75 | 5840/5840 | 0/5840 |
| all | 1358 | 62113 | 1334 | 123 | 17 | 9 | 16 | 39/336 | 52/998 | 55564/59421 | 1267/59421 |

#### The energy bound against the recording

85 episodes of the recorded world had a SLEEP. The bound was below the true energy in 0 of them (it must be 0). Below 0.3: 16 episodes in truth, 0 certified by the bound. Below 0.2: 9 episodes in truth, 0 certified by the bound.

## Pack copies against the shipped pack

See the `pack_diffs.txt` file beside this report.
