# Split multistep cooldown (roll2w)

Multistep finetuning backpropagates forecast errors through a rollout and generally improves long-lead skill, but its cost grows with each step, which is costly within a fixed budget. It was found best to roll out only a subset of each batch's initial conditions for $k=2$ steps, and only in the last 20% of training with fewer total training steps. This increased ensemble spread by ~2% and reduced ensemble-mean RMSE and CRPS by ~1% at 2–5 days. The change is more obvious but interesting to see the shortcuts under fixed time.

Training runs for 14000 steps (down from 15000). In the last 20% (`--rollout 0.2`), half of each rank's initial conditions are advanced a second step from each member's own forecast, and the fair energy score of both steps is summed.

| seed | score | time (s) |
|------|-------|----------|
| 42 | -3.25 | 860 |
| 43 | -4.61 | 862 |
| 44 | -4.10 | 857 |
| 45 | -3.11 | 868 |
| 46 | -4.32 | 865 |
| 47 | -3.64 | 863 |
| 48 | -3.15 | 865 |
| 49 | -3.76 | 864 |
| 50 | -3.45 | 864 |
| 51 | -3.59 | 868 |

Mean -3.70 ± 0.51 (std), 864 s. One-sided t-test against the previous best (-4.53): p = 0.0003.
