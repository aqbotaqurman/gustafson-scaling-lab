
import os
import time
import json
import hashlib
import resource
import statistics
import random

from concurrent.futures import ProcessPoolExecutor

WORKERS = [1, 2, 4, 8]
TRIALS = 2
TARGET_TIME = 150
LOG_FILE = "logs/task3.jsonl"


def telemetry():
    r = resource.getrusage(resource.RUSAGE_SELF)

    return {
        "pid": os.getpid(),
        "ru_utime": r.ru_utime,
        "ru_stime": r.ru_stime,
        "ru_maxrss": r.ru_maxrss,
        "ru_nvcsw": r.ru_nvcsw,
        "ru_nivcsw": r.ru_nivcsw
    }


def worker(args):

    worker_id, k = args

    start = time.perf_counter_ns()
    before = telemetry()

    seed = int(
        hashlib.sha256(
            f"{os.uname().nodename}:{worker_id}".encode()
        ).hexdigest(),
        16
    )

    rng = random.Random(seed)

    candidates = []

    for i in range(k):

        value = rng.getrandbits(64)

        digest = hashlib.sha256(
            value.to_bytes(8, "little")
        ).digest()

        for _ in range(64):
            digest = hashlib.sha256(digest).digest()

        if digest[0] < 8:

            prefix = int.from_bytes(
                digest[:3], "big"
            )

            feature = int.from_bytes(
                digest[3:7], "big"
            )

            candidates.append(
                (prefix, feature, value)
            )

    after = telemetry()
    end = time.perf_counter_ns()

    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "records": k,
        "candidates": candidates,
        "filtered_count": len(candidates),
        "start_ns": start,
        "end_ns": end,
        "resources_before": before,
        "resources_after": after
    }


def merge_sort(values):

    if len(values) <= 1:
        return values

    mid = len(values) // 2

    left = merge_sort(values[:mid])
    right = merge_sort(values[mid:])

    result = []

    i = 0
    j = 0

    while i < len(left) and j < len(right):

        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1

    result.extend(left[i:])
    result.extend(right[j:])

    return result


def run_trial(p, k, trial):

    start = time.perf_counter_ns()
    parent_before = telemetry()

    args = [(i, k) for i in range(p)]

    with ProcessPoolExecutor(
        max_workers=p
    ) as pool:

        setup_end = time.perf_counter_ns()

        results = list(
            pool.map(worker, args)
        )

    parallel_end = time.perf_counter_ns()

    # Centralized serial aggregation.

    combined = []

    for result in results:
        combined.extend(
            result.pop("candidates")
        )

    raw_count = len(combined)

    unique = list(set(combined))

    ordered = merge_sort(unique)

    collisions = 0
    correlation = 0

    digest = hashlib.sha256()

    for i, item in enumerate(ordered):

        prefix, feature, value = item

        digest.update(
            prefix.to_bytes(3, "big")
        )

        digest.update(
            feature.to_bytes(4, "big")
        )

        digest.update(
            value.to_bytes(8, "big")
        )

        if i > 0:

            previous = ordered[i - 1]

            if previous[0] == prefix:

                collisions += 1

                correlation += (
                    previous[1] * feature
                )

    digest.update(
        str(correlation).encode()
    )

    parent_after = telemetry()
    end = time.perf_counter_ns()

    t_setup = (setup_end - start) / 1e9

    t_parallel = (
        parallel_end - setup_end
    ) / 1e9

    t_reduce = (
        end - parallel_end
    ) / 1e9

    tp = (end - start) / 1e9

    alpha = (t_setup + t_reduce) / tp

    return {
        "task": 3,
        "trial": trial,
        "p": p,
        "K1": k,
        "K": p * k,
        "work_ratio": p,
        "parent_pid": os.getpid(),
        "worker_pids": [
            r["pid"] for r in results
        ],
        "start_ns": start,
        "end_ns": end,
        "Tsetup": t_setup,
        "Tparallel": t_parallel,
        "Treduce": t_reduce,
        "Tp": tp,
        "alpha": alpha,
        "Sscaled": p - alpha * (p - 1),
        "raw_candidates": raw_count,
        "unique_candidates": len(ordered),
        "collision_pairs": collisions,
        "correlation": correlation,
        "sha256": digest.hexdigest(),
        "parent_before": parent_before,
        "parent_after": parent_after,
        "workers": results
    }


def calibrate():

    print(
        "\n=== AUTOMATIC CALIBRATION ===",
        flush=True
    )

    k = 50_000

    result = run_trial(1, k, 0)
    elapsed = result["Tp"]

    print(
        f"K={k:,} | Time={elapsed:.3f}s",
        flush=True
    )

    k = max(
        1, int(k * TARGET_TIME / elapsed)
    )

    for attempt in range(6):

        print(
            f"Testing K1={k:,}",
            flush=True
        )

        result = run_trial(1, k, 0)
        elapsed = result["Tp"]

        print(
            f"Calibration time: {elapsed:.2f}s",
            flush=True
        )

        if 135 <= elapsed <= 165:

            print(
                f"Calibration successful: K1={k:,}",
                flush=True
            )

            return k

        k = max(
            1,
            int(k * TARGET_TIME / elapsed)
        )

    raise SystemExit("Calibration failed.")


def main():

    os.makedirs("logs", exist_ok=True)

    if os.path.exists(LOG_FILE):
        raise SystemExit(
            "Log already exists. Preserve it."
        )

    print("=== TASK 3: SERIAL AGGREGATION ===")
    print("CPU count:", os.cpu_count())
    print("Architecture:", os.uname().machine)

    k = calibrate()

    baseline = None
    cumulative = 0.0

    with open(LOG_FILE, "x") as log:

        for p in WORKERS:

            group = []

            for trial in range(1, TRIALS + 1):

                print(
                    f"\nRunning p={p}, trial={trial}/2",
                    flush=True
                )

                result = run_trial(p, k, trial)

                group.append(result)

                cumulative += result["Tp"]

                print(
                    f"Tp={result['Tp']:.3f}s | "
                    f"Treduce={result['Treduce']:.3f}s",
                    flush=True
                )

            if p == 1:

                baseline = statistics.mean(
                    r["Tp"] for r in group
                )

            for result in group:

                result["Eweak"] = (
                    baseline / result["Tp"]
                )

                log.write(
                    json.dumps(result) + "\n"
                )

                log.flush()
                os.fsync(log.fileno())

                print(
                    f"p={p} | "
                    f"Trial={result['trial']} | "
                    f"Tp={result['Tp']:.3f}s | "
                    f"Alpha={result['alpha']:.6f} | "
                    f"Eweak={result['Eweak']:.6f} | "
                    f"Sscaled={result['Sscaled']:.6f}",
                    flush=True
                )

                print(
                    "Candidates:",
                    result["unique_candidates"]
                )

                print(
                    "Collisions:",
                    result["collision_pairs"]
                )

                print(
                    "SHA256:",
                    result["sha256"]
                )

            print(
                f"Cumulative time: "
                f"{cumulative / 60:.2f} min",
                flush=True
            )

    print("\n=== TASK 3 COMPLETED ===")
    print(f"Total runtime: {cumulative:.2f}s")
    print(f"Total minutes: {cumulative / 60:.2f}")
    print("Results saved to:", LOG_FILE)


if __name__ == "__main__":
    main()
