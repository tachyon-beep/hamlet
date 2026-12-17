# L1_full_observability, dev cohort, exploration

Worlds w0, w1, w2, w3, w4, w5, w6, w7; seed 42; 25 episodes per world; cap 1000; grid 8x8; discount 0.99.

## Exploration around a fixed greedy policy

| policy | world episodes | mean steps | max steps | episodes longer than 99 | episodes with a SLEEP | episodes with a SLEEP below 0.3 energy | SLEEPs per 1,000 decisions | mean energy at SLEEP | INTERACT legal | INTERACT taken | with no effect | on another affordance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random | 200 | 35.43 | 61 | 0 | 9 | 2 | 1.69 | 0.60 | 0.227 | 192 | 98 | 82 |
| eps:wait:0.5 | 200 | 51.98 | 117 | 1 | 4 | 1 | 0.77 | 0.66 | 0.221 | 148 | 81 | 59 |
| eps:wait:0.2 | 200 | 74.05 | 138 | 6 | 7 | 3 | 0.81 | 0.58 | 0.221 | 72 | 32 | 28 |
| eps:wait:0.05 | 200 | 91.64 | 135 | 1 | 1 | 0 | 0.11 | 0.63 | 0.160 | 19 | 9 | 8 |
| eps:wait:0.01 | 200 | 97.61 | 99 | 0 | 0 | 0 | 0.00 | n/a | 0.061 | 0 | 0 | 0 |
| eps:sleep_on_bed:0.5 | 200 | 54.73 | 138 | 5 | 17 | 8 | 6.94 | 0.78 | 0.223 | 220 | 83 | 61 |
| eps:sleep_on_bed:0.2 | 200 | 77.56 | 171 | 16 | 26 | 7 | 14.96 | 0.92 | 0.221 | 296 | 34 | 30 |
| eps:sleep_on_bed:0.05 | 200 | 92.89 | 174 | 6 | 6 | 0 | 12.70 | 0.98 | 0.166 | 253 | 9 | 8 |
| eps:sleep_on_bed:0.01 | 200 | 99.13 | 178 | 4 | 4 | 3 | 14.07 | 0.98 | 0.070 | 279 | 0 | 0 |
