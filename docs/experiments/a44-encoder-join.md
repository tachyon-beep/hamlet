# A44 M1 · Can a token-set brain bind a changing scalar to its item?

## Protocol fixed before training

[The A44 decision](../design/a44-groups-and-capacity.md#63-the-three-questions-left-to-a44)
concerns supervised readout from real observations. We measure an encoder's ability to
predict one scalar from one frame. We make no claim about policy learning or reward.

### Worlds and labels

Two purpose-built versions of `items_smoke` have one group of ground items on a 5 × 5
board with eight item slots, no inventory and full vision. One version exposes
`charge`. The other exposes `charge`, `wear` and `heat`. Values are independent draws
from the integers 128 through 1024 divided by 1024. An authored item effect subtracts
1/128 from each scalar every tick. The values remain in the declared normalization
interval. Public defaults 1, 0.5 and 0 and bounds [0, 1] on charge only give three
linearly independent descriptor vectors even after removing the owner coordinate.
The collector checks their rank. Identical public descriptors with no learned keys
would make a symmetric sum invariant to exchanging the values of two members. A
charge-specific answer in that case would require additional distinguishing information.

For each eight-tick trajectory, draw two to four items uniformly and place them
without replacement outside the start and station. Before actions 3, 5 and 7,
despawn one uniformly chosen live item and spawn a new one. The script calls
the environment's item and effect managers directly for these events. A random
policy samples uniformly from legal moves and WAIT. Keys are 184410 plus the
trajectory number for world draws and 392140 plus that number for policy draws.
The observations come from actual environment steps.

For live item positions and registry values after each step, set
`g(x, y) = 0.5 + (x − y) / 4`. The target is the sum of `charge × g` over live
items. The no-binding reference is the mean live charge times the sum of `g`.
We check every live row, value, position and surviving item's decay against the
published observation. We keep the product label outside the network input.

| Split | Trajectory numbers | Frames | Occupied slots |
| --- | --- | ---: | --- |
| Train | 0–1023 | 8192 | 0–3 |
| Seen | 1024–1279 | 2048 | 0–3 |
| Unseen | 1024–1279 replayed | 2048 | 4–7 |
| Swap A and B, three-member pack only | 1280–1535 | 256 per direction | 0–1 |

The held-out replay fills and then frees four temporary slots through normal
allocation around each birth. We require identical observations after applying
the known row shift and slot-lane adjustment, with identical actions, labels and
reference predictions. In the swap probe two items have distinct `g` and member
tuples (0.875, 0.125, 0.5) and (0.125, 0.875, 0.5) before one decay step. Reversing
the assignment preserves every per-item sum and the multiset for each member.
We record predicted differences, sign accuracy and difference MSE divided by
the MSE of always predicting zero change. This diagnostic has no selection cutoff.

### Arms, budgets and decision

Cross both packs, interaction MLP with mean pooling and linear rows with four-head
attention, learned and no slot identity, and seeds 0 through 4. In each cell run
the stock encoder and two variants of the [experimental encoder](../../scripts/a44_encoder_join/join.py)
that sum present member projections into the appropriate item row. One retains
the two slot lanes. The other zeroes them before any projection. Each member
projection reuses the variable row's first linear layer, including its bias,
and adds the available identity vector. Variable rows remain in the pool.

All arms have identical initial weights within a seed and cell. Embedding,
interaction and head widths are 64. Each of the 120 fits uses 3,000 Adam steps,
learning rate 0.002 decaying linearly to zero, batches of 64 drawn with replacement
and targets standardized by training statistics. The model seed is 1000 plus
the seed index and the batch seed is 2000 plus the index. CPU operations use one
thread per worker. We report the final model without checkpoint selection.
Relative error is MSE divided by the same split's MSE of predicting the training mean.

A join qualifies if **each** seed's seen error is at most one tenth of the
same-frame no-binding error in **each** cell, with stock missing the bar on
each seed. Choose zeroed lanes only if that arm qualifies and its unrounded
five-seed mean is no worse on seen rows and strictly better on unseen rows in
every cell. Keep both means and all paired differences. There is no tolerance
on the seen comparison.

If the one-member arm qualifies and the three-member arm fails, run a separate
80-job redesign using the identical data, initial states and stock controls.
Multiply each projection, including the identity vector, by the row's own
normalized scalar before summing. The original sum of affine projections can
discard which member supplied which value. This multiplication retains
value × descriptor terms without adding trainable parameters. Apply the same
decision rule to the redesign. Report failures alongside successes.

### Reproduction

Run from the clean source revision stamped in the evidence using the locked
environment. `OUT` must name an unused directory outside the checkout. The second
command applies only when the redesign condition is met.

```bash
export PYTHONPATH="$PWD/src:$PWD" CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python -m scripts.a44_encoder_join.measure --stage primary --jobs 6 --out "$OUT"
python -m scripts.a44_encoder_join.measure --stage redesign --jobs 6 --out "$OUT"
```

The manifest records data digests, observation and layout hashes, births by slot,
sample sizes, optimizer settings and runtime versions. Each stage retains predictions
and final weights locally alongside per-fit metrics. Summary JSON contains the
manifest, all metrics and paired decisions without machine paths.

## Primary result

The [120 runs and paired differences](../../scripts/a44_encoder_join/results/m1-primary.json)
use the source revision stamped in their manifest. The no-binding relative errors are
0.09655945 for one member and 0.10370866 for three. Their decision thresholds are
0.00965594 and 0.01037087 respectively. Each pair below gives five-seed mean relative
MSE on seen and unseen rows. The JSON also records raw MSE by seed.

| Members | Brain | Identity | Stock seen | Stock unseen | Shared seen | Shared unseen | Zeroed seen | Zeroed unseen |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | imlp | none | 0.100379 | 0.644496 | 0.001580 | 0.108855 | 0.001356 | 0.001356 |
| 1 | imlp | learned | 0.100299 | 0.611500 | 0.001320 | 0.156177 | 0.001430 | 0.001430 |
| 1 | attn | none | 0.099073 | 1.233281 | 0.001691 | 0.428452 | 0.002196 | 0.002196 |
| 1 | attn | learned | 0.098811 | 0.979385 | 0.001854 | 0.365392 | 0.002112 | 0.002112 |
| 3 | imlp | none | 0.109865 | 1.457990 | 0.069681 | 0.789096 | 0.069216 | 0.069216 |
| 3 | imlp | learned | 0.110145 | 1.379251 | 0.069688 | 0.702914 | 0.069144 | 0.069144 |
| 3 | attn | none | 0.108573 | 4.286286 | 0.068463 | 2.901442 | 0.068665 | 0.068665 |
| 3 | attn | learned | 0.108524 | 4.108612 | 0.068125 | 2.272991 | 0.068858 | 0.068858 |

All 40 single-member join fits pass and all 40 three-member fits fail. Every stock
control misses its threshold. In the three-member case, adding projections before
the nonlinearity reduces the variable contribution to a projected sum plus a fixed
sum of descriptors and keys. Exchanging the values preserves that sum. With both slot
coordinates zeroed, the variable rows also have the same multiset on both sides of
the equal-sum challenge. Predictions change by at most 3.88 × 10⁻⁷.
Their difference error rounds to 1, the error of always predicting no change.
The one-member success and three-member failure trigger the predeclared redesign.

## Member-sensitive redesign

The [80 new fits](../../scripts/a44_encoder_join/results/m1-redesign.json) share
all 40 stock controls with the primary comparison. Both lane treatments pass the
seen-row binding criterion on all seeds. The worst relative errors are 0.001056
for one member and 0.004317 for three. The last column applies the strict mean
comparison in that cell only.

| Members | Brain | Identity | Gated seen | Gated unseen | Zeroed seen | Zeroed unseen | Remove slots? |
| ---: | --- | --- | ---: | ---: | ---: | ---: | --- |
| 1 | imlp | none | 0.000809 | 0.066177 | 0.000789 | 0.000789 | yes |
| 1 | imlp | learned | 0.000817 | 0.056130 | 0.000714 | 0.000714 | yes |
| 1 | attn | none | 0.000540 | 0.254188 | 0.000497 | 0.000497 | yes |
| 1 | attn | learned | 0.000497 | 0.165591 | 0.000495 | 0.000495 | yes |
| 3 | imlp | none | 0.002495 | 0.223078 | 0.003052 | 0.003052 | no |
| 3 | imlp | learned | 0.002104 | 0.235254 | 0.002259 | 0.002259 | no |
| 3 | attn | none | 0.003432 | 0.676983 | 0.003143 | 0.003143 | yes |
| 3 | attn | learned | 0.002695 | 0.753699 | 0.002701 | 0.002701 | no |

All 40 redesigned three-member fits predict the direction of all 256 equal-sum
swaps correctly. The largest difference MSE relative to predicting zero change is
0.013785. That supports the claim that the redesigned join binds charge to its owner
even when the sum alone cannot identify charge.

**Build the gated join and retain both slot coordinates.** Zeroing improves held-out
slot means in all eight cells, but worsens the seen mean in three. For example,
under three members, interaction MLP and no learned identities the mean rises from
0.002495 to 0.003052. This fails the predeclared no-worse condition. The retained
lane design still has substantial errors when important slots were absent in
training. Its qualification is limited to the seen-row task.

The local audit recomputed errors and SHA-256 digests from the stored predictions
for all 200 fits. The means above summarize five network seeds on one shared set
of trajectories. They do not estimate variation over independently resampled world
distributions.

## P3 protocol fixed before confirmation

Use a fresh directory and the integrated compiler, publisher and network factory.
For the rollout confirmation, collect the same trajectories from packs written
with explicit groups. Fit both production settings on both packs for both brains,
both identities and all five seeds. Apply the M1 error rule. As a separate replay
check compare every input digest, initial weight digest and prediction digest to
its corresponding experimental arm. Report any disagreements. The layout hash
can move when the name of an owning group changes.

For the four-type confirmation, use four real observed item groups with weights
+1, −1, +0.5 and −0.5 in an arena of 13 slots. Preserve the original #135 sampler,
first assigning the four types to the alpha-first order using Torch seed 2718.
Keep the first 5,000 candidate worlds for training and 1,000 for evaluation,
excluding held-out type-at-position sets already used in training. Apply the
three-items-per-type filter from the historical comparison and shuffle occupied
slots with seeds 777 and 4242. That leaves 4,976 training worlds and 883 test worlds.
Place the items at reset through the item manager. Compute the label from live
types and positions, using the sum of type weight times the same position function
as M1. Verify publication against the manager and use the stock `flat_mlp` with
one hidden layer of width 128 and a 64-wide Q head. Its only type input is the
production publisher and network's own encoding. Use five seeds, the same Adam
budget and relative error as M1. The [section 6.3 criterion](../design/a44-groups-and-capacity.md#63-the-three-questions-left-to-a44)
is **at most 0.01 on every seed**.

The production scalar contribution is the normalized value times the member's
first projected payload plus any available identity, with the value multiplying
both terms. For cyclic members the sine and cosine need separate coefficients.
The sine uses the same projection as a scalar. The cosine uses that projection
rotated by one channel. For a one-channel projection `p`, rotation would do
nothing, so the cosine coefficient is `tanh(p)`. A continuous scalar projection
cannot uniquely represent every phase. The original member rows remain in the
pool. Unit tests cover these two-lane cases, while the rollout regression
measures scalar members.

From the clean P3 revision, reuse the CPU environment above with fresh paths.

```bash
python -m scripts.a44_encoder_join.measure --stage production --jobs 6 --out "$ROLLOUT"
python -m scripts.a44_encoder_join.confirm_flat --jobs 5 --out "$FLAT"
```

## P3 confirmation on the integrated compiler and networks

Both confirmations used revision `35710a913b4` on top of the B2 and B3
integration at `651850f4f9f`. The [rollout results](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/a44_encoder_join/results/p3-production.json)
and [four-group results](https://github.com/tachyon-beep/hamlet/blob/23f0de1a4b6/scripts/a44_encoder_join/results/p3-flat.json) record
the unrounded per-seed measurements, settings and digests.

**The production join passes all eight comparisons.** All 40 member fits clear
their seen-slot threshold. All 40 coordinate controls miss it. The 20 three-member
fits with the join predict every equal-sum swap in the correct direction.
Each table entry gives seen / unseen relative MSE. The errors on unseen slots
remain large in several cells, especially for attention.

### Coordinate controls

| Members | Brain | Identity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | imlp | none | 0.101357 / 0.585609 | 0.100396 / 0.896314 | 0.100516 / 0.420477 | 0.099741 / 0.383622 | 0.099886 / 0.936458 |
| 1 | imlp | learned | 0.100857 / 0.642066 | 0.100230 / 0.716870 | 0.100582 / 0.410513 | 0.099793 / 0.417153 | 0.100031 / 0.870899 |
| 1 | attn | none | 0.099419 / 0.958730 | 0.099054 / 1.344230 | 0.098514 / 1.750607 | 0.098938 / 0.487262 | 0.099442 / 1.625574 |
| 1 | attn | learned | 0.099410 / 0.844176 | 0.098576 / 1.019770 | 0.098761 / 1.284719 | 0.098903 / 0.342976 | 0.098406 / 1.405284 |
| 3 | imlp | none | 0.111800 / 1.573714 | 0.108844 / 2.100111 | 0.109973 / 1.234425 | 0.108578 / 0.726596 | 0.110129 / 1.655104 |
| 3 | imlp | learned | 0.111956 / 1.671649 | 0.109271 / 2.047870 | 0.110448 / 1.116762 | 0.108808 / 0.765351 | 0.110242 / 1.294625 |
| 3 | attn | none | 0.109860 / 4.261040 | 0.108097 / 4.006567 | 0.108628 / 3.845691 | 0.107238 / 3.313728 | 0.109040 / 6.004406 |
| 3 | attn | learned | 0.110341 / 3.564637 | 0.107815 / 3.922180 | 0.108785 / 3.848004 | 0.106926 / 3.022172 | 0.108753 / 6.186067 |

### Member join

| Members | Brain | Identity | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | imlp | none | 0.000771 / 0.109349 | 0.000813 / 0.097738 | 0.000604 / 0.077383 | 0.000981 / 0.029213 | 0.000874 / 0.017203 |
| 1 | imlp | learned | 0.000782 / 0.043459 | 0.000888 / 0.109811 | 0.000576 / 0.075460 | 0.001056 / 0.034339 | 0.000782 / 0.017580 |
| 1 | attn | none | 0.000669 / 0.303437 | 0.000422 / 0.216909 | 0.000502 / 0.193999 | 0.000501 / 0.197896 | 0.000609 / 0.358700 |
| 1 | attn | learned | 0.000543 / 0.219042 | 0.000442 / 0.144839 | 0.000406 / 0.117100 | 0.000508 / 0.135371 | 0.000584 / 0.211605 |
| 3 | imlp | none | 0.002015 / 0.178038 | 0.002579 / 0.298067 | 0.002125 / 0.269489 | 0.003022 / 0.145005 | 0.002733 / 0.224791 |
| 3 | imlp | learned | 0.001882 / 0.253342 | 0.002233 / 0.098258 | 0.001933 / 0.260791 | 0.002381 / 0.299127 | 0.002090 / 0.264749 |
| 3 | attn | none | 0.003956 / 0.532707 | 0.003045 / 0.762458 | 0.003179 / 0.760546 | 0.003244 / 0.596817 | 0.003734 / 0.732388 |
| 3 | attn | learned | 0.003351 / 0.634500 | 0.002593 / 0.876253 | 0.002616 / 0.623657 | 0.002462 / 0.582350 | 0.002454 / 1.051735 |

Both layout and observation schema hashes changed with the declaration migration.
The two new data digests match M1 exactly. All 80 initial weight digests and all
80 prediction digests match their M1 counterparts. The local audit also recomputed
the errors from saved predictions and compared every final model tensor with M1.
All matched exactly.

### Four observed groups with the flat encoder

**All five seeds pass the 0.01 limit.** The production network expands
461 compact inputs to 500. We checked every one-hot vector, every
empty row and the surrounding lanes on all 5,859 worlds.
Reloading the five fitted models reproduced all 883 test predictions
per seed exactly.

| Seed | Test MSE | Relative MSE |
| ---: | ---: | ---: |
| 0 | 0.003947847 | 0.004084401 |
| 1 | 0.003471200 | 0.003591268 |
| 2 | 0.003694054 | 0.003821830 |
| 3 | 0.003544834 | 0.003667449 |
| 4 | 0.003128948 | 0.003237177 |
