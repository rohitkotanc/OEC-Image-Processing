# PPO: Bandwidth Adaptation and Deferral Analysis

## 1. Objective

Evaluate PPO-based compression-depth selection under varying ground
station bandwidth constraints using the unified utility formulation
defined in `utility.py` and `FORMULATION.md`.

The experiments investigate:

- Bandwidth-aware policy learning.
- Generalization across ground station capacity regimes.
- The effect of deferral on final episode utility.
- The relationship between delivery, tardiness, and maximin fairness.
- Congestion-aware intervention during PPO inference.

## 2. Simulation configuration

| Parameter | Value |
|---|---|
| Scenario | `gbs-limited` |
| Constellation | Kuiper-630 |
| Satellites | 1156 |
| Ground stations | 4 |
| Slot duration | 30 s |
| Simulation slots | 601 |
| Maximum tasks | 64 |
| ISL capacity | 100 Mbps |
| GSL capacity | 100 Mbps |
| Evaluation GBS capacities | 0.75, 1, 2, 3, 4 Mbps |
| Task size | 100,000–300,000 images |
| Deadline interval | 1800–3600 s |
| Encoding rate | Approximately 81.04 images/s |
| Compression depths | 2, 4, 8, 16 |

All reported PPO comparisons use the unified evaluation utility,
including evaluations of policies originally trained with legacy rewards.

## 3. Unified utility

The final episode objective combines downstream segmentation quality,
freshness-weighted concave coverage, tardiness, resource cost, and
maximin fairness.

| Utility weight | Value |
|---|---:|
| Quality | 1.00 |
| Tardiness | 0.25 |
| Resource cost | 0.05 |
| Fairness | 0.10 |

The measured floor-anchored downstream quality values are:

| Depth | Payload (bytes/image) | Quality |
|---:|---:|---:|
| 2 | 176 | 0.221178 |
| 4 | 352 | 0.302873 |
| 8 | 704 | 0.353424 |
| 16 | 1408 | 0.399024 |

The fairness contribution is proportional to the minimum normalized
task utility across the episode. Consequently, a single task with
substantially negative utility can reduce the overall episode score.

Delivery fraction alone is therefore insufficient to determine
scheduler performance.

## 4. PPO models

Four trained policies are compared.

| Model | Observation dimensions | Training objective |
|---|---:|---|
| Original Legacy PPO | 16 | Legacy reward |
| Previous Unified PPO | 16 | Unified utility |
| Bandwidth-Aware PPO | 17 | Unified utility difference |
| Expanded Bandwidth-Aware PPO | 17 | Unified utility difference |

The bandwidth-aware observation includes normalized ground station
capacity, allowing the policy to condition compression-depth
decisions on available bandwidth.

Both bandwidth-aware models use MaskablePPO with the following
configuration:

| Hyperparameter | Value |
|---|---|
| Network architecture | [128, 128] |
| Learning rate | 0.0003 |
| Rollout steps | 2048 |
| Batch size | 256 |
| Discount factor | 0.999 |
| GAE lambda | 0.95 |
| Entropy coefficient | 0.01 |
| Action space | Discrete(6) |

The action space consists of four compression-depth commitments,
one deferral action, and one drop action.

| Model | Training bandwidths (Mbps) | Actual timesteps |
|---|---|---:|
| Bandwidth-Aware PPO | 1.5, 2, 2.5 | 5,068,800 |
| Expanded Bandwidth-Aware PPO | 0.75, 1, 1.5, 2, 2.5 | 5,120,000 |

The expanded model uses 100 parallel environments, with 20 task
generation seeds per bandwidth. The preceding bandwidth-aware model
uses 99 environments, with 33 seeds per bandwidth.

## 5. Matched PPO evaluation

Each policy is evaluated across five ground station bandwidths and
20 held-out task generation seeds (100–119), producing 100 matched
scenarios per policy.

### Mean final episode utility

| GBS rate (Mbps) | Original Legacy | Previous Unified | Bandwidth-Aware | Expanded Bandwidth-Aware |
|---:|---:|---:|---:|---:|
| 0.75 | 7.9302 | -3.0136 | 2.8599 | 9.0654 |
| 1.00 | 9.7611 | 10.0042 | 13.1152 | 10.5856 |
| 2.00 | 9.7674 | 13.3124 | 15.2368 | 15.2957 |
| 3.00 | 9.7674 | 13.3124 | 16.3786 | 16.3330 |
| 4.00 | 9.7674 | 13.3124 | 16.7492 | 16.7228 |
| Overall | 9.3987 | 9.3855 | 12.8680 | 13.6005 |

The bandwidth-aware model improves mean utility by 37.10% relative
to the previous unified policy.

The expanded bandwidth-aware model improves mean utility by:

- 44.71% relative to Original Legacy PPO.
- 44.91% relative to Previous Unified PPO.
- 5.69% relative to Bandwidth-Aware PPO.

The largest improvement over the preceding bandwidth-aware model
occurs at 0.75 Mbps, where utility increases from 2.8599 to 9.0654.

Performance decreases at 1 Mbps, demonstrating that the expanded
training distribution does not uniformly improve every regime.

The paired comparison between the two bandwidth-aware policies
gives a mean utility difference of 0.7325, with a 95% confidence
interval of approximately [0.4413, 1.0238] and p = 0.0000443.
Differences are averaged across bandwidths within each evaluation
seed before statistical testing.

### Expanded policy delivery and action selection

| GBS rate (Mbps) | Image delivery | Drop actions | Deferral actions |
|---:|---:|---:|---:|
| 0.75 | 70.62% | 27.73% | 0% |
| 1.00 | 84.92% | 14.30% | 0% |
| 2.00 | 100% | 0% | 0% |
| 3.00 | 100% | 0% | 0% |
| 4.00 | 100% | 0% | 0% |

The expanded policy learns to drop tasks under severe bandwidth
constraints but does not voluntarily defer tasks in these evaluations.

## 6. Standard heuristic-guided deferral

To investigate whether reconsidering dropped tasks improves
long-term performance, the expanded policy is evaluated with
an inference-time intervention.

A proposed drop is replaced by deferral when:

- Remaining deadline slack is at least 600 seconds.
- The task has not exceeded the forced-deferral limit.
- The deferral action is valid.

The underlying PPO checkpoint and utility formulation remain unchanged.

### Deferral sensitivity

Five seeds (200–204) are evaluated at 0.75 and 1 Mbps for six
forced-deferral limits, producing 60 simulations.

| Maximum forced deferrals | Mean utility | Image delivery |
|---:|---:|---:|
| 0 | 9.8249 | 73.68% |
| 1 | 9.8036 | 74.90% |
| 3 | 9.9095 | 77.02% |
| 5 | 10.0124 | 79.08% |
| 10 | 10.1259 | 81.69% |
| 20 | 10.3013 | 88.47% |

A limit of 20 forced deferrals produces the highest mean utility
among the tested configurations.

### Independent validation

The selected configuration is evaluated using seeds 300–319
at 0.75 and 1 Mbps, producing 40 matched scenarios and 80 simulations.

| Metric | Baseline PPO | Standard deferral |
|---|---:|---:|
| Final utility | 10.2679 | 10.2356 |
| Image delivery | 79.18% | 91.60% |
| Dropped tasks | 12.700 | 4.225 |
| Quality contribution | 12.1403 | 12.6977 |
| Tardiness penalty | 0.5235 | 0.6473 |
| Resource cost penalty | 1.2939 | 1.3776 |
| Fairness contribution | -0.0550 | -0.4371 |

The improvement in delivery is statistically significant
(p approximately 5.76e-15), but the utility difference is not
(p approximately 0.9125).

The initial sensitivity-study utility improvement does not
replicate on the independent validation scenarios.

## 7. Fairness and congestion diagnostics

Task-level inspection shows that heuristic deferral can delay
compression-depth commitment and increase late delivery.

In several scenarios, tasks that were not themselves deferred
also experience increased tardiness, consistent with indirect
effects from shared network capacity.

The standard intervention improves quality and delivery on
average, but increased tardiness, resource costs, and negative
maximin fairness contributions offset these gains.

Excluding the fairness contribution, the mean utility difference
in the independent validation is approximately +0.3498.

This decomposition identifies fairness as an important mechanism
behind the observed utility losses. It does not establish that
the fairness formulation itself is incorrect.

## 8. Congestion-aware deferral

A congestion-aware intervention estimates task completion using
remaining image volume, compression depth, committed backlog
at the same destination ground station, encoding completion,
ground station capacity, and a one-slot safety margin.

Let B denote the remaining committed backlog in bits, b_q the
payload per image, R the remaining image count, and C_g the
ground station capacity in bits per second.

The approximate completion time is

    max(current_time + waiting_time + (B + 8 * b_q * R) / C_g,
        encoding_finish_time) + slot_duration

The intervention replaces a proposed drop with deferral only
when at least one compression depth is estimated to remain
feasible and the standard slack and deferral-limit conditions hold.

For previously forced-deferred tasks, the intervention also
rechecks proposed depth commitments and can select an alternative
feasible depth or drop the task when no alternative is available.

This completion estimate is a heuristic, not a guarantee of
deadline feasibility.

### Held-out evaluation

Three strategies are evaluated at 0.75 and 1 Mbps using seeds
400–419, producing 40 matched scenarios and 120 simulations.

| GBS rate | Baseline utility | Standard deferral | Congestion-aware |
|---:|---:|---:|---:|
| 0.75 | 9.3829 | 9.0068 | 9.6244 |
| 1.00 | 10.6273 | 10.9144 | 10.8013 |
| Overall | 10.0051 | 9.9606 | 10.2129 |

Congestion-aware deferral improves mean final utility by 2.08%
relative to baseline PPO and wins 37 of the 40 matched scenarios.

The paired mean utility difference is +0.2078, with a 95%
confidence interval of [0.0134, 0.4021] and an unadjusted
p-value of approximately 0.0374.

Image delivery increases by 5.17 percentage points, while
the mean number of dropped tasks decreases from 13.575 to 9.

## 9. Ablation study

The congestion-aware intervention is evaluated again with
commitment adjustments disabled to isolate their contribution.

The ablation uses the same 40 matched scenarios.

| Strategy | Utility | Delivery | Dropped tasks | Fairness contribution |
|---|---:|---:|---:|---:|
| Baseline PPO | 10.0051 | 78.23% | 13.575 | 0.0000 |
| Standard deferral | 9.9606 | 91.04% | 4.725 | -0.4109 |
| Congestion-aware deferral only | 9.8289 | 83.41% | 9.000 | -0.4129 |
| Full congestion-aware intervention | 10.2129 | 83.41% | 9.000 | -0.0702 |

### Paired utility comparisons

| Comparison | Mean difference | 95% confidence interval | p-value |
|---|---:|---|---:|
| Deferral only vs. baseline | -0.1762 | [-0.6316, 0.2792] | 0.4281 |
| Full intervention vs. deferral only | +0.3840 | [-0.0722, 0.8401] | 0.0942 |
| Full intervention vs. standard | +0.2523 | [-0.2590, 0.7636] | 0.3147 |
| Full intervention vs. baseline | +0.2078 | [0.0134, 0.4021] | 0.0374 |

The full intervention and deferral-only variant have identical
aggregate delivery and dropped-task outcomes.

However, the full intervention achieves approximately 3.91%
higher mean utility than the deferral-only variant. Approximately
89.3% of this mean utility difference is accounted for by the
difference in fairness contribution.

The utility improvement over deferral alone is not statistically
significant at the conventional 0.05 threshold.

These results suggest that congestion-aware commitment decisions
are important when reconsidering tasks under limited bandwidth.
Deferral alone improves delivery but does not demonstrate a
corresponding improvement in final episode utility.

## 10. Reproducibility

Run the following from `hypatia_sim` using the RL Python environment.

Congestion-aware validation:

    python -B validate_ppo_congestion_20261127_225836_685398.py

Ablation:

    python -B validate_ppo_deferral_ablation_20261127_230622_842577.py

The scripts create uniquely named CSV outputs without overwriting
previous results.

Repeated execution produced numerically identical CSV results:

| Experiment | Repeated runs | Rows per run |
|---|---:|---:|
| Standard deferral validation | 2 | 80 |
| Congestion-aware validation | 2 | 120 |
| Deferral ablation | 4 | 40 |

### Primary evaluation data

Files under `oec_scenario/sweep/`:

- `results_ppo_original_legacy_unified_20261117_114228_725173.csv`
- `results_ppo_eval_integrated_full_20261117_094811_163737.csv`
- `results_ppo_expanded_unified_20261127_221031_198370.csv`
- `results_ppo_deferral_sensitivity_20261127_222410_034740.csv`
- `results_ppo_deferral_validation_20261127_223121_704974.csv`
- `results_ppo_congestion_validation_20261127_224945_410099.csv`
- `results_ppo_congestion_validation_20261127_225907_688051.csv`
- `results_ppo_deferral_ablation_20261127_230220_833749.csv`
- `results_ppo_deferral_ablation_20261127_231018_153361.csv`

In the integrated evaluation CSV, `ppo-legacy` identifies the
previous unified policy and `ppo-unified` identifies the newer
bandwidth-aware policy.

### Trained checkpoints

- `ppo_integrated_unified_full_20261116.zip`
- `ppo_bandwidth_expanded_unified_20261117.zip`

### Figures

Four-model comparison:

![PPO utility comparison](../ppo_model_comparison_figures_20261127_231555_864001/ppo_comparison_utility.png)

![PPO delivery comparison](../ppo_model_comparison_figures_20261127_231555_864001/ppo_comparison_delivery_frac.png)

![PPO dropped-task comparison](../ppo_model_comparison_figures_20261127_231555_864001/ppo_comparison_n_dropped.png)

Deferral strategy comparison:

![Deferral utility](../ppo_deferral_figures_20261127_231201_027000/deferral_utility.png)

![Deferral delivery](../ppo_deferral_figures_20261127_231201_027000/deferral_delivery.png)

![Deferral dropped tasks](../ppo_deferral_figures_20261127_231201_027000/deferral_dropped.png)

![Deferral fairness](../ppo_deferral_figures_20261127_231201_027000/deferral_fairness.png)

The PPO comparison figures include 95% confidence intervals
across evaluation seeds. The deferral figures show descriptive
means.

## 11. Limitations and remaining evaluation

- Each PPO configuration is represented by a trained checkpoint,
  rather than multiple independent training replicates.
- Evaluation-seed confidence intervals do not quantify
  variability across independent training runs.
- The expanded training configuration changes both bandwidth
  coverage and the number of task generation seeds per bandwidth.
  Its improvement cannot be attributed exclusively to bandwidth
  coverage.
- The congestion estimate does not explicitly forecast future
  arrivals, route changes, or all competing transmission decisions.
- Statistical comparisons are unadjusted for multiple testing.
- The ablation uses the congestion-aware validation scenarios
  and should be interpreted as exploratory.
- The current results concern the `gbs-limited` scenario and
  should not be generalized to other network regimes without
  additional evaluation.
- The final comparison against Flat-MPC, OrbitFlow, and
  Two-Level-MPC remains pending a finalized common network
  configuration.

## 12. Conclusions

Bandwidth-aware PPO substantially improves average unified
utility relative to the earlier PPO policies. Expanding training
to include more congested bandwidth regimes improves performance
at 0.75 Mbps, although performance at 1 Mbps decreases.

Standard heuristic deferral consistently improves image delivery
and reduces task dropping, but does not reliably improve final
episode utility.

Congestion-aware deferral combined with commitment adjustments
produces a modest improvement in mean utility while reducing
negative fairness contributions relative to standard deferral.

The results support further investigation of congestion-aware
observations and long-term reward learning. They do not establish
that deferral alone improves final utility or that the existing
reward formulation is defective.
