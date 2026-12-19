# Training behaviour: study__L1__seed43

Level `L1_full_observability`. 849 batch episodes, 499997 live transitions, epsilon 1.0000 at the first batch episode and 0.0143 at the last.
Sources: database yes, event files yes, recording no.
The database's visits table, lane 0 only: 24 batch episodes with two or more successful interactions, 7 of them with a SLEEP.

## All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 153 | 1.000 to 0.464 | 1232 | 40.68 | 1 | 0 | 70 | 90 | 0 | 0 |
| 2 | 154 to 269 | 0.462 to 0.260 | 928 | 53.95 | 2 | 0 | 22 | 28 | 0 | 0 |
| 3 | 270 to 361 | 0.258 to 0.164 | 736 | 67.92 | 7 | 0 | 18 | 23 | 0 | 0 |
| 4 | 362 to 440 | 0.163 to 0.110 | 632 | 79.49 | 5 | 0 | 10 | 12 | 0 | 0 |
| 5 | 441 to 513 | 0.110 to 0.076 | 584 | 85.14 | 3 | 0 | 5 | 5 | 0 | 0 |
| 6 | 514 to 584 | 0.076 to 0.054 | 568 | 88.92 | 3 | 0 | 3 | 3 | 0 | 0 |
| 7 | 585 to 651 | 0.053 to 0.038 | 536 | 92.47 | 4 | 0 | 4 | 5 | 0 | 0 |
| 8 | 652 to 718 | 0.038 to 0.027 | 536 | 94.06 | 1 | 0 | 1 | 1 | 0 | 0 |
| 9 | 719 to 783 | 0.027 to 0.020 | 520 | 95.67 | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | 784 to 848 | 0.020 to 0.014 | 512 | 96.04 | 0 | 0 | 0 | 0 | 0 | 0 |
| all | 0 to 848 | 1.000 to 0.014 | 6784 | 73.63 | 26 | 0 | 133 | 167 | 0 | 0 |
