# L0_5_dual_resource, dev cohort, exploration

Worlds w0, w1, w2, w3, w4, w5, w6, w7; seed 42; 25 episodes per world; cap 1000; grid 7x7; discount 0.99.

## Exploration around a fixed greedy policy

| policy | world episodes | mean steps | max steps | episodes longer than 99 | episodes with a SLEEP | episodes with a SLEEP below 0.3 energy | SLEEPs per 1,000 decisions | mean energy at SLEEP | INTERACT legal | INTERACT taken | with no effect | on another affordance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random | 200 | 39.20 | 86 | 0 | 23 | 12 | 4.46 | 0.51 | 0.082 | 89 | 41 | 13 |
| eps:wait:0.5 | 200 | 54.47 | 96 | 0 | 12 | 4 | 1.38 | 0.54 | 0.087 | 59 | 32 | 12 |
| eps:wait:0.2 | 200 | 74.29 | 116 | 3 | 3 | 1 | 0.27 | 0.43 | 0.071 | 26 | 21 | 1 |
| eps:wait:0.05 | 200 | 92.17 | 149 | 3 | 3 | 0 | 0.22 | 0.62 | 0.070 | 11 | 7 | 0 |
| eps:wait:0.01 | 200 | 97.61 | 99 | 0 | 0 | 0 | 0.00 | n/a | 0.023 | 0 | 0 | 0 |
| eps:sleep_on_bed:0.5 | 200 | 58.78 | 125 | 2 | 40 | 14 | 11.31 | 0.79 | 0.088 | 183 | 37 | 13 |
| eps:sleep_on_bed:0.2 | 200 | 79.89 | 168 | 21 | 25 | 14 | 18.40 | 0.92 | 0.076 | 316 | 21 | 1 |
| eps:sleep_on_bed:0.05 | 200 | 95.28 | 176 | 13 | 13 | 3 | 18.79 | 0.97 | 0.074 | 365 | 7 | 0 |
| eps:sleep_on_bed:0.01 | 200 | 98.42 | 178 | 2 | 2 | 1 | 10.72 | 0.98 | 0.031 | 211 | 0 | 0 |
