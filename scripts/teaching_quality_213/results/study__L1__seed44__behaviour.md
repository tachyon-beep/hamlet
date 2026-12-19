# Training behaviour: study__L1__seed44

Level `L1_full_observability`. 848 batch episodes, 499999 live transitions, epsilon 1.0000 at the first batch episode and 0.0143 at the last.
Sources: database yes, event files yes, recording no.
The database's visits table, lane 0 only: 28 batch episodes with two or more successful interactions, 9 of them with a SLEEP.

## All worlds, by tenth of the run's transitions

A world episode counts once it ended on a terminal or the cap. "Certainly below" counts world episodes whose energy budget proves a SLEEP below that energy; it is a lower bound.

| Block | Batch episodes | Epsilon | World episodes | Mean steps | Longer than 99 | Ended on health | With a SLEEP | SLEEPs | SLEEP certainly below 0.3 | Certainly below 0.2 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0 to 157 | 1.000 to 0.455 | 1264 | 39.71 | 0 | 0 | 77 | 112 | 0 | 0 |
| 2 | 158 to 269 | 0.453 to 0.260 | 896 | 55.61 | 2 | 0 | 26 | 51 | 0 | 0 |
| 3 | 270 to 359 | 0.258 to 0.165 | 720 | 69.56 | 11 | 0 | 27 | 74 | 0 | 0 |
| 4 | 360 to 439 | 0.165 to 0.111 | 640 | 78.94 | 6 | 0 | 8 | 26 | 0 | 0 |
| 5 | 440 to 512 | 0.110 to 0.077 | 584 | 84.91 | 1 | 0 | 1 | 1 | 0 | 0 |
| 6 | 513 to 582 | 0.076 to 0.054 | 560 | 89.77 | 7 | 0 | 7 | 9 | 0 | 0 |
| 7 | 583 to 650 | 0.054 to 0.038 | 544 | 92.12 | 2 | 0 | 2 | 2 | 0 | 0 |
| 8 | 651 to 716 | 0.038 to 0.028 | 528 | 93.71 | 1 | 0 | 1 | 1 | 0 | 0 |
| 9 | 717 to 782 | 0.027 to 0.020 | 528 | 95.32 | 0 | 0 | 0 | 0 | 0 | 0 |
| 10 | 783 to 847 | 0.020 to 0.014 | 512 | 96.23 | 2 | 0 | 2 | 2 | 0 | 0 |
| all | 0 to 847 | 1.000 to 0.014 | 6776 | 73.74 | 32 | 0 | 151 | 278 | 0 | 0 |
