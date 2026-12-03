
import os
import time
import math
import random
import hashlib
import resource
import json
import getpass
import statistics

from concurrent.futures import ProcessPoolExecutor

WORKERS = [1, 2, 4, 8]
TRIALS = 3
TARGET_TIME = 195
LOG_FILE = "logs/task1.jsonl"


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
    worker_id, n = args

    try:
        username = os.getlogin()
    except OSError:
        username = getpass.getuser()

    identity = (
        f"{os.uname().nodename}:"
        f"{username}:{worker_id}"
    )

    seed = int(
        hashlib.sha256(identity.encode()).hexdigest(),
        16
    )

    rng = random.Random(seed)

    start = time.perf_counter_ns()
    before = telemetry()

    total = 0.0
    total_sq = 0.0

    for _ in range(n):
        x = 0.0

        for _ in range(8):
            x += rng.gauss(0.0, 0.125)

        value = math.exp(-x * x)

        total += value
        total_sq += value * value

    after = telemetry()
    end = time.perf_counter_ns()

    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "samples": n,
        "total": total,
        "total_sq": total_sq,
        "start_ns": start,
        "end_ns": end,
        "elapsed": (end - start) / 1e9,
        "resources_before": before,
        "resources_after": after
    }


def run_trial(p, n, trial):
    start = time.perf_counter_ns()
    parent_before = telemetry()

    args = [(i, n) for i in range(p)]

    with ProcessPoolExecutor(max_workers=p) as pool:
        setup_end = time.perf_counter_ns()

        results = list(pool.map(worker, args))

    parallel_end = time.perf_counter_ns()

    total = math.fsum(r["total"] for r in results)
    total_sq = math.fsum(
        r["total_sq"] for r in results
    )

    samples = p * n
    estimate = total / samples

    variance = max(
        0.0,
        total_sq / samples - estimate ** 2
    )

    standard_error = math.sqrt(variance / samples)

    state = [
        (r["worker_id"], r["samples"],
         r["total"], r["total_sq"])
        for r in results
    ]

    digest = hashlib.sha256(
        repr(state).encode()
    ).hexdigest()

    parent_after = telemetry()
    end = time.perf_counter_ns()

    t_setup = (setup_end - start) / 1e9
    t_parallel = (parallel_end - setup_end) / 1e9
    t_reduce = (end - parallel_end) / 1e9
    tp = (end - start) / 1e9

    alpha = (t_setup + t_reduce) / tp

    return {
        "task": 1,
        "trial": trial,
        "p": p,
        "N1": n,
        "N": samples,
        "work_ratio": p,
        "parent_pid": os.getpid(),
        "worker_pids": [r["pid"] for r in results],
        "start_ns": start,
        "end_ns": end,
        "Tsetup": t_setup,
        "Tparallel": t_parallel,
        "Treduce": t_reduce,
        "Tp": tp,
        "alpha": alpha,
        "Sscaled": p - alpha * (p - 1),
        "estimate": estimate,
        "standard_error": standard_error,
        "sha256": digest,
        "parent_before": parent_before,
        "parent_after": parent_after,
        "workers": results
    }


def calibrate():
    print("\n=== AUTOMATIC CALIBRATION ===", flush=True)

    n = 100_000

    while True:
        result = run_trial(1, n, 0)
        elapsed = result["Tp"]

        print(
            f"N={n:,} | Time={elapsed:.3f}s",
            flush=True
        )

        if elapsed >= 3:
            break

        n *= 4

    n = max(1, int(n * TARGET_TIME / elapsed))

    while True:
        print(
            f"Testing calibrated N1={n:,}",
            flush=True
        )

        result = run_trial(1, n, 0)
        elapsed = result["Tp"]

        print(
            f"Calibration time: {elapsed:.2f}s",
            flush=True
        )

        if 180 <= elapsed <= 210:
            print(
                f"Calibration successful: N1={n:,}",
                flush=True
            )
            return n

        n = max(1, int(n * TARGET_TIME / elapsed))


def main():
    os.makedirs("logs", exist_ok=True)

    if os.path.exists(LOG_FILE):
        raise SystemExit(
            "Log already exists. Preserve it before restarting."
        )

    print("=== TASK 1: MONTE CARLO WEAK SCALING ===")
    print("CPU count:", os.cpu_count())
    print("Architecture:", os.uname().machine)
    print("Parent PID:", os.getpid())

    n = calibrate()

    baseline_times = []
    baseline = None
    cumulative = 0.0

    with open(LOG_FILE, "x") as log:

        for p in WORKERS:

            for trial in range(1, TRIALS + 1):

                print(
                    f"\nRunning p={p}, trial={trial}/3",
                    flush=True
                )

                result = run_trial(p, n, trial)

                if p == 1:
                    baseline_times.append(result["Tp"])
                    result["Eweak"] = 1.0
                else:
                    result["Eweak"] = (
                        baseline / result["Tp"]
                    )

                cumulative += result["Tp"]

                log.write(json.dumps(result) + "\n")
                log.flush()
                os.fsync(log.fileno())

                print(
                    f"p={p} | "
                    f"Trial={trial} | "
                    f"Tp={result['Tp']:.3f}s | "
                    f"Alpha={result['alpha']:.6f} | "
                    f"Eweak={result['Eweak']:.6f} | "
                    f"Sscaled={result['Sscaled']:.6f}",
                    flush=True
                )

                print("SHA256:", result["sha256"])
                print(
                    f"Cumulative time: "
                    f"{cumulative / 60:.2f} min",
                    flush=True
                )

            if p == 1:
                baseline = statistics.mean(
                    baseline_times
                )

                print(
                    f"\nBaseline T1={baseline:.3f}s",
                    flush=True
                )

    print("\n=== TASK 1 COMPLETED ===")
    print(f"Total runtime: {cumulative:.2f}s")
    print(f"Total minutes: {cumulative / 60:.2f}")
    print("Results saved to:", LOG_FILE)


if __name__ == "__main__":
    main()
