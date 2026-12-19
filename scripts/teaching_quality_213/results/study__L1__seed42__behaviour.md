# Training behaviour: study__L1__seed42

Level `L1_full_observability`. 851 batch episodes, 499997 live transitions, epsilon 1.0000 at the first batch episode and 0.0141 at the last.
Sources: database yes, event files yes, recording no.
The database's visits table, lane 0 only: 23 batch episodes with two or more successful interactions, 4 of them with a SLEEP.

## All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 156 | 1.000 to 0.458 | 1256 | 39.88 | 1 | 0 | 43 | 59 | 0 | 0 |
| 2 | 157 to 271 | 0.455 to 0.257 | 920 | 54.42 | 1 | 0 | 21 | 30 | 0 | 0 |
| 3 | 272 to 363 | 0.256 to 0.162 | 736 | 68.01 | 7 | 0 | 16 | 22 | 0 | 0 |
| 4 | 364 to 442 | 0.161 to 0.109 | 632 | 78.96 | 6 | 0 | 10 | 13 | 0 | 0 |
| 5 | 443 to 516 | 0.109 to 0.075 | 592 | 85.41 | 7 | 1 | 9 | 11 | 0 | 0 |
| 6 | 517 to 585 | 0.075 to 0.053 | 552 | 89.64 | 5 | 0 | 5 | 6 | 0 | 0 |
| 7 | 586 to 653 | 0.053 to 0.038 | 544 | 91.94 | 3 | 0 | 3 | 5 | 0 | 0 |
| 8 | 654 to 720 | 0.038 to 0.027 | 536 | 94.12 | 3 | 0 | 3 | 3 | 0 | 0 |
| 9 | 721 to 785 | 0.027 to 0.020 | 520 | 95.40 | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | 786 to 850 | 0.019 to 0.014 | 512 | 96.33 | 0 | 0 | 0 | 0 | 0 | 0 |
| all | 0 to 850 | 1.000 to 0.014 | 6800 | 73.46 | 33 | 1 | 110 | 149 | 0 | 0 |
