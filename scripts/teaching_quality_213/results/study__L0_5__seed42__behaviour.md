# Training behaviour: study__L0_5__seed42

Level `L0_5_dual_resource`. 828 batch episodes, 499994 live transitions, epsilon 1.0000 at the first batch episode and 0.0158 at the last.
Sources: database yes, event files yes, recording no.
The database's visits table, lane 0 only: 44 batch episodes with two or more successful interactions, 41 of them with a SLEEP.

## All worlds, by tenth of the run's transitions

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
