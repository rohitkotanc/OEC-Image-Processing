
import csv
import time
from pathlib import Path
from datetime import datetime
from statistics import mean
from scipy import stats


from collections import Counter
from statistics import mean
from oec_sim import config as C, topology as T, tasks as TK, utility as U
from oec_sim.rl_train import RLScheduler

MODEL = "ppo_bandwidth_expanded_unified_20261117.zip"

SCENARIOS = [
    (0.75, 302),
    (0.75, 306),
    (1.00, 311),
    (1.00, 303),
    (0.75, 311),
]

def estimated_completion(env, task, depth, wait_s=0):
    now = env.t * C.SLOT_S

    backlog_bits = 0.0

    for other in env.tasks:
        if (
            other.kid != task.kid
            and other.arrival_slot <= env.t
            and other.dst_gs == task.dst_gs
            and not other.dropped
            and other.depth is not None
            and other.delivered < other.n_images
        ):
            backlog_bits += (
                (other.n_images - other.delivered)
                * C.PAYLOAD_B[other.depth] * 8
            )

    task_bits = (
        (task.n_images - task.delivered)
        * C.PAYLOAD_B[depth] * 8
    )

    transmission_time = (
        backlog_bits + task_bits
    ) / C.GS_RATE_BPS

    encoding_finish = (
        task.arrival_slot * C.SLOT_S
        + task.n_images / C.ENC_IMGS_PER_S
    )

    return max(
        now + wait_s + transmission_time,
        encoding_finish
    ) + C.SLOT_S


def evaluate(rate, seed, strategy):
    with C.config_override(
        utility_mode="unified",
        GS_RATE_BPS=rate * 1e6,
        RNG_SEED=seed
    ):
        topo = T.build_topology()
        tasks = TK.generate_tasks(topo)
        scheduler = RLScheduler(
            topo, tasks, model_path=MODEL
        )

        forced = Counter()
        decisions = Counter()
        original_predict = scheduler.model.predict

        def guided_predict(*args, **kwargs):
            action, state = original_predict(*args, **kwargs)
            action = int(action)

            env = scheduler._env
            k = env._active_queue[0]

            slack = k.deadline_s - env.t * C.SLOT_S

            if strategy == "standard":
                if (
                    action == 5
                    and slack >= 600
                    and forced[k.kid] < 20
                    and env.action_masks()[4]
                ):
                    action = 4
                    forced[k.kid] += 1

            elif strategy == "congestion-aware":

                feasible = [
                    i for i, q in enumerate(C.DEPTHS)
                    if estimated_completion(
                        env, k, q, wait_s=C.SLOT_S
                    ) <= k.deadline_s
                ]

                if (
                    action == 5
                    and slack >= 600
                    and forced[k.kid] < 20
                    and feasible
                    and env.action_masks()[4]
                ):
                    action = 4
                    forced[k.kid] += 1

                elif action < 4 and forced[k.kid] > 0:

                    q = C.DEPTHS[action]

                    if estimated_completion(
                        env, k, q
                    ) > k.deadline_s:

                        alternatives = [
                            i for i, depth in enumerate(C.DEPTHS)
                            if env.action_masks()[i]
                            and estimated_completion(
                                env, k, depth
                            ) <= k.deadline_s
                        ]

                        if alternatives:
                            action = max(alternatives)
                            decisions["depth_reductions"] += 1
                        else:
                            action = 5
                            decisions["prevented_commits"] += 1

                elif (
                    action == 4
                    and forced[k.kid] > 0
                    and not feasible
                ):
                    action = 5
                    decisions["prevented_deferrals"] += 1

            decisions[action] += 1
            return action, state

        scheduler.model.predict = guided_predict
        scheduler.run()

        total, terms, jain, u_min = U.run_utility(tasks)

        return {
            "utility": total,
            "delivery": sum(k.delivered for k in tasks)
                        / sum(k.n_images for k in tasks),
            "dropped": sum(k.dropped for k in tasks),
            "fairness": terms["fairness"],
            "u_min": u_min,
            "forced_deferrals": sum(forced.values()),
            "depth_reductions": decisions["depth_reductions"],
            "prevented_commits": decisions["prevented_commits"],
            "prevented_deferrals": decisions["prevented_deferrals"],
        }



assert C.SCENARIO == "gbs-limited"

RATES = [0.75, 1.0]
SEEDS = range(400, 420)

STRATEGIES = [
    "baseline",
    "standard",
    "congestion-aware"
]

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

path = Path(
    f"oec_scenario/sweep/results_ppo_congestion_validation_{timestamp}.csv"
)

rows = []
start = time.perf_counter()

print("=" * 80)
print("HELD-OUT CONGESTION-AWARE DEFERRAL VALIDATION")
print("Model:", MODEL)
print("Seeds: 400-419")
print("Bandwidths:", RATES)
print("Total simulations: 120")
print("Output:", path)
print("=" * 80, flush=True)

with path.open("x", newline="") as file:
    writer = None

    for rate in RATES:
        for seed in SEEDS:
            baseline = None

            for strategy in STRATEGIES:
                result = evaluate(rate, seed, strategy)

                if strategy == "baseline":
                    baseline = result["utility"]

                row = {
                    "scenario": C.SCENARIO,
                    "utility_mode": "unified",
                    "model": MODEL,
                    "gs_rate_mbps": rate,
                    "seed": seed,
                    "strategy": strategy,
                    **result,
                    "utility_improvement": (
                        result["utility"] - baseline
                    )
                }

                rows.append(row)

                if writer is None:
                    writer = csv.DictWriter(
                        file, fieldnames=list(row.keys())
                    )
                    writer.writeheader()

                writer.writerow(row)
                file.flush()

                print(
                    f"[{len(rows):03d}/120] "
                    f"Rate={rate:.2f} | "
                    f"Seed={seed} | "
                    f"{strategy:18s} | "
                    f"Utility={row['utility']:.4f} | "
                    f"Change={row['utility_improvement']:+.4f} | "
                    f"Delivery={row['delivery']:.2%}",
                    flush=True
                )

assert len(rows) == 120

def summarize(group):
    for strategy in STRATEGIES:
        selected = [
            r for r in group
            if r["strategy"] == strategy
        ]

        print(
            f"{strategy:18s} | "
            f"Utility={mean(r['utility'] for r in selected):.4f} | "
            f"Change={mean(r['utility_improvement'] for r in selected):+.4f} | "
            f"Delivery={mean(r['delivery'] for r in selected):.2%} | "
            f"Dropped={mean(r['dropped'] for r in selected):.2f} | "
            f"Fairness={mean(r['fairness'] for r in selected):.4f}"
        )

print("\nAVERAGE RESULTS BY BANDWIDTH")

for rate in RATES:
    print(f"\nBandwidth: {rate:.2f} Mbps")
    summarize([
        r for r in rows
        if r["gs_rate_mbps"] == rate
    ])

print("\nOVERALL RESULTS")
summarize(rows)

lookup = {
    (r["gs_rate_mbps"], r["seed"], r["strategy"]): r
    for r in rows
}

print("\nPAIRED STATISTICAL ANALYSIS")

for strategy in STRATEGIES[1:]:
    print(f"\n{strategy} versus baseline")

    for metric in ["utility", "delivery"]:
        differences = [
            mean(
                lookup[(rate, seed, strategy)][metric]
                - lookup[(rate, seed, "baseline")][metric]
                for rate in RATES
            )
            for seed in SEEDS
        ]

        test = stats.ttest_1samp(differences, 0)

        ci = stats.t.interval(
            0.95,
            len(differences) - 1,
            loc=mean(differences),
            scale=stats.sem(differences)
        )

        print(f"Metric: {metric}")
        print(f"Mean difference: {mean(differences):+.6f}")
        print(f"p-value: {test.pvalue:.8g}")
        print("95% confidence interval:", ci)

print("\nUTILITY WIN COUNTS")

for strategy in STRATEGIES[1:]:
    selected = [
        r for r in rows
        if r["strategy"] == strategy
    ]

    print(
        f"{strategy}: "
        f"Wins={sum(r['utility_improvement'] > 1e-9 for r in selected)} | "
        f"Losses={sum(r['utility_improvement'] < -1e-9 for r in selected)} | "
        f"Ties={sum(abs(r['utility_improvement']) <= 1e-9 for r in selected)}"
    )

print("\nHEURISTIC INTERVENTION COUNTS")

for strategy in STRATEGIES:
    selected = [
        r for r in rows
        if r["strategy"] == strategy
    ]

    print(f"\nStrategy: {strategy}")

    for metric in [
        "forced_deferrals",
        "depth_reductions",
        "prevented_commits",
        "prevented_deferrals"
    ]:
        print(metric, sum(r[metric] for r in selected))

    print(
        "Negative fairness scenarios:",
        sum(r["fairness"] < -1e-9 for r in selected)
    )

print("\nPASS: All 120 simulations completed.")
print(f"Elapsed time: {(time.perf_counter() - start) / 60:.2f} minutes")
print("Saved:", path)
print("Configuration restored:", C.UTIL_MODE)
print("All existing files and checkpoints preserved.")
