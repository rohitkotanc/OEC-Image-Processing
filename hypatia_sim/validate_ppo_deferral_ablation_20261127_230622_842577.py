
import csv
import time
import ast
import pandas as pd
from pathlib import Path
from datetime import datetime
from scipy import stats

folder = Path("oec_scenario/sweep")

original = pd.read_csv(
    folder / "results_ppo_congestion_validation_20261127_224945_410099.csv"
)

reproduced = pd.read_csv(
    folder / "results_ppo_congestion_validation_20261127_225907_688051.csv"
)

pd.testing.assert_frame_equal(original, reproduced)

print("PASS: Original and reproduced CSV results match.")

source = Path(
    "validate_ppo_congestion_20261127_225836_685398.py"
).read_text()

source = source.split(
    'assert C.SCENARIO == "gbs-limited"', 1
)[0]

begin = source.index(
    "                elif action < 4 and forced[k.kid] > 0:"
)

end = source.index(
    "                elif (", begin
)

source = source[:begin] + source[end:]

compile(source, "<ablation>", "exec")

namespace = {}
exec(source, namespace)

evaluate = namespace["evaluate"]
C = namespace["C"]

assert C.SCENARIO == "gbs-limited"

rates = [0.75, 1.0]
seeds = range(400, 420)

timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")

path = folder / f"results_ppo_deferral_ablation_{timestamp}.csv"

rows = []
start = time.perf_counter()

print("\nCONGESTION-AWARE DEFERRAL ABLATION")
print("Model:", namespace["MODEL"])
print("Commit adjustments: DISABLED")
print("Congestion-aware deferral: ENABLED")
print("Total simulations: 40")
print("Output:", path, flush=True)

with path.open("x", newline="") as file:
    writer = None

    for rate in rates:
        for seed in seeds:
            result = evaluate(rate, seed, "congestion-aware")

            assert result["depth_reductions"] == 0
            assert result["prevented_commits"] == 0

            row = {
                "scenario": C.SCENARIO,
                "utility_mode": "unified",
                "model": namespace["MODEL"],
                "gs_rate_mbps": rate,
                "seed": seed,
                "strategy": "deferral-only",
                **result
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
                f"[{len(rows):02d}/40] "
                f"Rate={rate:.2f} | "
                f"Seed={seed} | "
                f"Utility={row['utility']:.4f} | "
                f"Delivery={row['delivery']:.2%}",
                flush=True
            )

assert len(rows) == 40

ablation = pd.DataFrame(rows)
combined = pd.concat([original, ablation], ignore_index=True)

print("\nOVERALL RESULTS")

for strategy in [
    "baseline",
    "standard",
    "congestion-aware",
    "deferral-only"
]:
    group = combined[combined["strategy"] == strategy]

    print(
        f"{strategy:18s} | "
        f"Utility={group['utility'].mean():.4f} | "
        f"Delivery={group['delivery'].mean():.2%} | "
        f"Dropped={group['dropped'].mean():.2f} | "
        f"Fairness={group['fairness'].mean():.4f}"
    )

print("\nPAIRED STATISTICAL COMPARISONS")

for first, second in [
    ("deferral-only", "baseline"),
    ("congestion-aware", "deferral-only"),
    ("congestion-aware", "standard")
]:
    a = combined[combined["strategy"] == first]
    b = combined[combined["strategy"] == second]

    matched = a.merge(
        b,
        on=["gs_rate_mbps", "seed"],
        suffixes=("_a", "_b"),
        validate="one_to_one"
    )

    assert len(matched) == 40

    print(f"\n{first} versus {second}")

    for metric in ["utility", "delivery", "fairness", "dropped"]:
        matched["difference"] = (
            matched[f"{metric}_a"] - matched[f"{metric}_b"]
        )

        differences = matched.groupby("seed")["difference"].mean()

        test = stats.ttest_1samp(differences, 0)

        print(f"Metric: {metric}")
        print(f"Mean difference: {differences.mean():+.6f}")

        if differences.std() > 0:
            ci = stats.t.interval(
                0.95,
                len(differences) - 1,
                loc=differences.mean(),
                scale=stats.sem(differences)
            )

            print("p-value:", test.pvalue)
            print("95% confidence interval:", ci)
        else:
            print("All seed-level differences identical.")

    delta = matched["utility_a"] - matched["utility_b"]

    print("Utility wins:", (delta > 1e-9).sum())
    print("Utility losses:", (delta < -1e-9).sum())
    print("Utility ties:", (delta.abs() <= 1e-9).sum())

print("\nPASS: All 40 ablation simulations completed.")
print(f"Elapsed time: {(time.perf_counter() - start) / 60:.2f} minutes")
print("Saved:", path)
print("Configuration restored:", C.UTIL_MODE)
print("All existing files and checkpoints preserved.")