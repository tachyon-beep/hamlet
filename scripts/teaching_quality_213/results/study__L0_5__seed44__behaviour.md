# Training behaviour: study__L0_5__seed44

Level `L0_5_dual_resource`. 832 batch episodes, 500000 live transitions, epsilon 1.0000 at the first batch episode and 0.0155 at the last.
Sources: database yes, event files yes, recording no.
The database's visits table, lane 0 only: 40 batch episodes with two or more successful interactions, 37 of them with a SLEEP.

## All worlds, by tenth of the run's transitions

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
