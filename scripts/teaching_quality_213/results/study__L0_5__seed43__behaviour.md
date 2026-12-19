# Training behaviour: study__L0_5__seed43

Level `L0_5_dual_resource`. 830 batch episodes, 499993 live transitions, epsilon 1.0000 at the first batch episode and 0.0157 at the last.
Sources: database yes, event files yes, recording no.
The database's visits table, lane 0 only: 34 batch episodes with two or more successful interactions, 30 of them with a SLEEP.

## All worlds, by tenth of the run's transitions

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
