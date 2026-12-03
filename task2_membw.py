
import os
import time
import math
import json
import hashlib
import resource
import statistics

from array import array
from concurrent.futures import ProcessPoolExecutor

WORKERS = [1, 2, 4, 8]
TRIALS = 2
PASSES = 40
TARGET_TIME = 150
LOG_FILE = "logs/task2.jsonl"

MASK = (1 << 64) - 1
MIN_M = 1_048_576

# Maximum 256 MiB per worker.
MAX_M = 33_554_432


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


def memory_worker(args):
    worker_id, m = args

    start = time.perf_counter_ns()
    before = telemetry()

    buffer = array("Q", [worker_id + 1]) * m

    allocation_end = time.perf_counter_ns()

    checksum = 0

    for sweep in range(PASSES):

        stride = 104729 + sweep * 2

        while math.gcd(stride, m) != 1:
            stride += 2

        index = (worker_id + sweep) % m

        for _ in range(m):

            value = buffer[index]

            value = (
                value * 6364136223846793005
                + index
                + sweep
                + worker_id
            ) & MASK

            value ^= value >> 21

            buffer[index] = value

            checksum ^= value

            index += stride

            if index >= m:
                index %= m

    compute_end = time.perf_counter_ns()

    digest = hashlib.sha256(
        memoryview(buffer).cast("B")
    ).hexdigest()

    after = telemetry()
    end = time.perf_counter_ns()

    return {
        "worker_id": worker_id,
        "pid": os.getpid(),
        "elements": m,
        "memory_bytes": m * 8,
        "passes": PASSES,
        "checksum": checksum,
        "sha256": digest,
        "start_ns": start,
        "end_ns": end,
        "allocation_time": (
            allocation_end - start
        ) / 1e9,
        "compute_time": (
            compute_end - allocation_end
        ) / 1e9,
        "elapsed": (end - start) / 1e9,
        "resources_before": before,
        "resources_after": after
    }


def run_trial(p, m, trial):

    start = time.perf_counter_ns()
    parent_before = telemetry()

    args = [(i, m) for i in range(p)]

    with ProcessPoolExecutor(
        max_workers=p
    ) as pool:

        setup_end = time.perf_counter_ns()

        results = list(
            pool.map(memory_worker, args)
        )

    parallel_end = time.perf_counter_ns()

    combined_hash = hashlib.sha256()

    for result in results:
        combined_hash.update(
            bytes.fromhex(result["sha256"])
        )

    digest = combined_hash.hexdigest()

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

    total_memory = p * m * 8

    # Logical read + write traffic estimate.
    traffic_bytes = (
        p * m * PASSES * 16
    )

    bandwidth = (
        traffic_bytes / t_parallel / 1e9
    )

    return {
        "task": 2,
        "trial": trial,
        "p": p,
        "M1": m,
        "M": p * m,
        "work_ratio": p,
        "passes": PASSES,
        "memory_bytes": total_memory,
        "memory_mib": total_memory / 1024**2,
        "logical_bandwidth_gbps": bandwidth,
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
        "sha256": digest,
        "parent_before": parent_before,
        "parent_after": parent_after,
        "workers": results
    }


def calibrate():

    print(
        "\n=== AUTOMATIC CALIBRATION ===",
        flush=True
    )

    m = MIN_M

    result = run_trial(1, m, 0)
    elapsed = result["Tp"]

    print(
        f"M={m:,} | Time={elapsed:.2f}s",
        flush=True
    )

    m = int(m * TARGET_TIME / elapsed)
    m = max(MIN_M, min(MAX_M, m))

    for attempt in range(5):

        print(
            f"Calibration attempt {attempt + 1}",
            flush=True
        )

        print(
            f"M1={m:,} | "
            f"Memory={m * 8 / 1024**2:.2f} MiB",
            flush=True
        )

        result = run_trial(1, m, 0)
        elapsed = result["Tp"]

        print(
            f"Calibration time: {elapsed:.2f}s",
            flush=True
        )

        if 135 <= elapsed <= 165:

            print(
                f"Calibration successful: M1={m:,}",
                flush=True
            )

            return m

        new_m = int(
            m * TARGET_TIME / elapsed
        )

        new_m = max(
            MIN_M,
            min(MAX_M, new_m)
        )

        if new_m == m:
            break

        m = new_m

    raise SystemExit(
        "Calibration did not reach the target "
        "within the memory limit. "
        "Review the calibration output."
    )


def main():

    os.makedirs("logs", exist_ok=True)

    if os.path.exists(LOG_FILE):
        raise SystemExit(
            "Log already exists. "
            "Preserve it before restarting."
        )

    print(
        "=== TASK 2: MEMORY BANDWIDTH ==="
    )

    print("CPU count:", os.cpu_count())
    print("Architecture:", os.uname().machine)
    print("Parent PID:", os.getpid())
    print("Passes:", PASSES)

    m = calibrate()

    print(
        f"\nFinal M1: {m:,}"
    )

    print(
        f"Memory per worker: "
        f"{m * 8 / 1024**2:.2f} MiB"
    )

    baseline = None
    cumulative = 0.0

    with open(LOG_FILE, "x") as log:

        for p in WORKERS:

            group = []

            for trial in range(1, TRIALS + 1):

                print(
                    f"\nRunning p={p}, "
                    f"trial={trial}/{TRIALS}",
                    flush=True
                )

                result = run_trial(p, m, trial)

                group.append(result)

                cumulative += result["Tp"]

                print(
                    f"Tp={result['Tp']:.3f}s | "
                    f"Memory={result['memory_mib']:.2f} MiB",
                    flush=True
                )

                print(
                    "SHA256:",
                    result["sha256"],
                    flush=True
                )

            if p == 1:
                baseline = statistics.mean(
                    r["Tp"] for r in group
                )

                print(
                    f"\nBaseline T1={baseline:.3f}s",
                    flush=True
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
                    "Logical bandwidth: "
                    f"{result['logical_bandwidth_gbps']:.4f} GB/s",
                    flush=True
                )

            print(
                f"Cumulative time: "
                f"{cumulative / 60:.2f} min",
                flush=True
            )

    print("\n=== TASK 2 COMPLETED ===")

    print(
        f"Total runtime: {cumulative:.2f}s"
    )

    print(
        f"Total minutes: {cumulative / 60:.2f}"
    )

    print("Results saved to:", LOG_FILE)


if __name__ == "__main__":
    main()
