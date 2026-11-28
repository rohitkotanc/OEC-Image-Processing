import argparse
import csv
import hashlib
import json
import math
import time

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from oec_sim import config as C
from oec_sim import topology as T
from oec_sim import tasks as TK
from oec_sim import utility as U
from oec_sim.schedulers import GreedyScheduler, MPCScheduler
from oec_sim.twolevel import TwoLevelMPCScheduler
from oec_sim.rl_train import RLScheduler
from oec_sim.sweep import _row


ROOT = Path(__file__).resolve().parent

MODELS = {
    "ppo-original-legacy": ROOT / "ppo_legacy_corrected.zip",
    "ppo-previous-unified": ROOT / "ppo_unified.zip",
    "ppo-bandwidth-aware": ROOT / "ppo_integrated_unified_full_20261116.zip",
    "ppo-expanded": ROOT / "ppo_bandwidth_expanded_unified_20261117.zip",
}

SCHEDULERS = [
    "Flat-MPC",
    "OrbitFlow",
    "Two-Level-MPC",
    "greedy-adaptive",
    "greedy-fixed-2",
    "greedy-fixed-4",
    "greedy-fixed-8",
    "greedy-fixed-16",
    *MODELS,
]


def workload_hash(tasks):
    workload = [
        (
            k.kid,
            k.aoi,
            k.src_sat,
            k.dst_gs,
            k.arrival_slot,
            k.n_images,
            k.weight,
            k.deadline_s,
        )
        for k in tasks
    ]

    data = json.dumps(workload, default=str).encode()
    return hashlib.sha256(data).hexdigest()


def evaluate(combo):
    scenario, rates, seed, name, overrides, smoke = combo
    isl, gsl, gbs = rates

    C.apply_scenario(scenario)
    C.apply_utility_mode("unified")

    settings = dict(overrides)
    settings.update(
        ISL_RATE_BPS=isl * 1e6,
        GSL_RATE_BPS=gsl * 1e6,
        GS_RATE_BPS=gbs * 1e6,
        RNG_SEED=seed,
    )

    with C.config_override(**settings):
        assert C.UTIL_MODE == "unified"

        topo = T.build_topology()
        tasks = TK.generate_tasks(topo)

        total_images = sum(k.n_images for k in tasks)
        fingerprint = workload_hash(tasks)

        assert tasks and total_images > 0

        actions = Counter()
        checkpoint = ""
        checkpoint_hash = ""

        if name in MODELS:
            path = MODELS[name]
            checkpoint = path.name
            checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()

            scheduler = RLScheduler(topo, tasks, model_path=str(path))
            scheduler.name = name

            original_predict = scheduler.model.predict

            def counted_predict(*args, **kwargs):
                action, state = original_predict(*args, **kwargs)
                actions[int(action)] += 1
                return action, state

            scheduler.model.predict = counted_predict

        elif name == "Flat-MPC":
            scheduler = MPCScheduler(topo, tasks)

        elif name == "OrbitFlow":
            scheduler = MPCScheduler(
                topo, tasks, route_mode="predictive"
            )

        elif name == "Two-Level-MPC":
            scheduler = TwoLevelMPCScheduler(topo, tasks)

        elif name == "greedy-adaptive":
            scheduler = GreedyScheduler(topo, tasks, depth=None)

        else:
            depth = int(name.split("-")[-1])
            scheduler = GreedyScheduler(topo, tasks, depth=depth)

        start = time.perf_counter()
        history = scheduler.run()
        elapsed = time.perf_counter() - start

        total, terms, jain, umin = U.run_utility(tasks)

        row = _row(
            gbs, seed, name, tasks, history,
            total_images, elapsed, obj=scheduler,
            rate_key="gbs_mbps",
        )

        history_utility = float(history["utility"][-1])

        row.update(
            scenario=scenario,
            smoke_test=smoke,
            utility_mode=C.UTIL_MODE,
            isl_mbps=isl,
            gsl_mbps=gsl,
            workload_hash=fingerprint,
            total_tasks=len(tasks),
            total_images=total_images,
            max_tasks=C.MAX_TASKS,
            task_size_mode=C.TASK_SIZE_MODE,
            task_deadline_mode=C.TASK_DEADLINE_MODE,
            utility=float(total),
            utility_history=history_utility,
            utility_consistent=math.isclose(
                total, history_utility,
                rel_tol=1e-6, abs_tol=1e-4,
            ),
            utility_fairness=float(terms["fairness"]),
            n_rejected=sum(k.rejected for k in tasks),
            checkpoint=checkpoint,
            checkpoint_sha256=checkpoint_hash,
            total_decisions=sum(actions.values()) if checkpoint else None,
        )

        for index, label in enumerate(
            ["depth_2", "depth_4", "depth_8", "depth_16", "defer", "drop"]
        ):
            row[label] = actions[index] if checkpoint else None

        return row


def run(scenario, rate_grid, seeds, schedulers,
        overrides, workers, smoke):

    combos = [
        (scenario, rates, seed, name, overrides, smoke)
        for rates in rate_grid
        for seed in seeds
        for name in schedulers
    ]

    for name in schedulers:
        if name in MODELS:
            assert MODELS[name].is_file(), MODELS[name]

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    run_type = "smoke" if smoke else "comparison"

    output = ROOT / "oec_scenario" / "sweep"
    output.mkdir(parents=True, exist_ok=True)

    path = output / f"results_ppo_mpc_{run_type}_{timestamp}.csv"

    manifest = {
        "scenario": scenario,
        "utility_mode": "unified",
        "rate_grid_mbps": rate_grid,
        "seeds": seeds,
        "schedulers": schedulers,
        "overrides": overrides,
        "workers": workers,
        "smoke_test": smoke,
        "expected_rows": len(combos),
    }

    with path.with_suffix(".json").open("x") as file:
        json.dump(manifest, file, indent=2)

    fingerprints = {}
    rows = []

    with path.open("x", newline="") as file:
        writer = None

        def save(row):
            nonlocal writer

            key = (
                row["isl_mbps"],
                row["gsl_mbps"],
                row["gbs_mbps"],
                row["seed"],
            )

            expected = fingerprints.setdefault(
                key, row["workload_hash"]
            )

            assert row["workload_hash"] == expected, (
                f"Workload mismatch: {key}"
            )

            if writer is None:
                writer = csv.DictWriter(
                    file, fieldnames=list(row.keys())
                )
                writer.writeheader()

            writer.writerow(row)
            file.flush()
            rows.append(row)

            print(
                f"[{len(rows)}/{len(combos)}] "
                f"{row['scheduler']} "
                f"seed={row['seed']} "
                f"utility={row['utility']:.4f} "
                f"delivery={row['delivery_frac']:.4f} "
                f"runtime={row['wall_s']:.2f}s",
                flush=True,
            )

            if not row["utility_consistent"]:
                print("WARNING: Utility history mismatch", flush=True)

        if workers == 1:
            for combo in combos:
                save(evaluate(combo))
        else:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                futures = [
                    executor.submit(evaluate, combo)
                    for combo in combos
                ]

                for future in as_completed(futures):
                    save(future.result())

    assert len(rows) == len(combos)

    print("PASS: All matched workloads verified.")
    print("Saved:", path)
    print("Rows:", len(rows))

    return rows


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--scenario", choices=list(C._SCENARIOS))
    parser.add_argument("--rates", nargs=3, type=float, action="append")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--schedulers", nargs="+", choices=SCHEDULERS)
    parser.add_argument("--overrides", default="{}")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--confirmed-config", action="store_true")

    args = parser.parse_args()

    if args.workers < 1:
        parser.error("Workers must be positive.")

    if args.smoke:
        scenario = "gbs-limited"
        rates = [(100.0, 100.0, 2.0)]
        seeds = [100]
        schedulers = args.schedulers or [
            "greedy-adaptive",
            "ppo-expanded",
        ]
        overrides = {"MAX_TASKS": 8}

    else:
        if not args.confirmed_config:
            parser.error("Final network configuration must be confirmed.")

        if not all([args.scenario, args.rates, args.seeds]):
            parser.error("Explicit scenario, rates, and seeds are required.")

        scenario = args.scenario
        rates = args.rates
        seeds = args.seeds
        schedulers = args.schedulers or SCHEDULERS
        overrides = json.loads(args.overrides)

        forbidden = {
            "scenario", "utility_mode", "UTIL_MODE",
            "ISL_RATE_BPS", "GSL_RATE_BPS", "GS_RATE_BPS", "RNG_SEED",
        }

        if forbidden.intersection(overrides):
            parser.error("Conflicting configuration overrides.")

    if any(rate <= 0 for group in rates for rate in group):
        parser.error("All bandwidths must be positive.")

    run(
        scenario, rates, seeds, schedulers,
        overrides, args.workers, args.smoke,
    )


if __name__ == "__main__":
    main()
