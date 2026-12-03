
import os
import json
import math
import re
import statistics

FILES = {
    1: ("logs/task1.jsonl", 12),
    2: ("logs/task2.jsonl", 8),
    3: ("logs/task3.jsonl", 8),
    4: ("logs/task4.jsonl", 8)
}

WORKERS = [1, 2, 4, 8]
MIN_RUNTIME = 5700

errors = []
all_results = []


def load_logs(path):

    records = []

    with open(path, "r") as file:

        for line in file:

            if line.strip():
                records.append(json.loads(line))

    return records


def check(condition, message):

    if not condition:
        errors.append(message)


def main():

    print("=" * 95)
    print("GUSTAFSON SCALING LAB - FINAL VERIFICATION")
    print("=" * 95)

    total_runtime = 0.0
    task4_results = []

    for task, (path, expected) in FILES.items():

        print(f"\nChecking Task {task}...")

        if not os.path.exists(path):

            errors.append(f"Missing file: {path}")
            continue

        try:
            records = load_logs(path)

        except (ValueError, OSError) as exc:
            errors.append(f"{path}: {exc}")
            continue

        print(
            f"Records: {len(records)}/{expected}"
        )

        check(
            len(records) == expected,
            f"Task {task}: incorrect record count"
        )

        for p in WORKERS:

            group = [
                r for r in records
                if r.get("p") == p
            ]

            required = 3 if task == 1 else 2

            check(
                len(group) == required,
                f"Task {task}: incorrect trials for p={p}"
            )

        task_runtime = 0.0

        for index, r in enumerate(records, 1):

            label = f"Task {task}, record {index}"

            required_fields = [
                "p", "Tp", "Tsetup",
                "Tparallel", "Treduce",
                "alpha", "Sscaled", "Eweak",
                "sha256", "parent_pid",
                "worker_pids", "start_ns",
                "end_ns", "work_ratio"
            ]

            missing = [
                key for key in required_fields
                if key not in r
            ]

            if missing:

                errors.append(
                    f"{label}: missing {missing}"
                )

                continue

            p = r["p"]
            tp = r["Tp"]

            check(
                p in WORKERS,
                f"{label}: invalid worker count"
            )

            check(
                tp > 0 and math.isfinite(tp),
                f"{label}: invalid runtime"
            )

            if tp <= 0 or not math.isfinite(tp):
                continue

            check(
                bool(re.fullmatch(
                    r"[0-9a-fA-F]{64}",
                    r["sha256"]
                )),
                f"{label}: invalid SHA-256"
            )

            check(
                len(set(r["worker_pids"])) == p,
                f"{label}: worker PID count mismatch"
            )

            check(
                r["end_ns"] > r["start_ns"],
                f"{label}: invalid timestamps"
            )

            measured_time = (
                r["end_ns"] - r["start_ns"]
            ) / 1e9

            check(
                math.isclose(
                    measured_time, tp,
                    rel_tol=1e-5,
                    abs_tol=0.001
                ),
                f"{label}: timestamp mismatch"
            )

            phases = (
                r["Tsetup"]
                + r["Tparallel"]
                + r["Treduce"]
            )

            check(
                math.isclose(
                    phases, tp,
                    rel_tol=1e-5,
                    abs_tol=0.001
                ),
                f"{label}: phase timing mismatch"
            )

            expected_alpha = (
                r["Tsetup"] + r["Treduce"]
            ) / tp

            expected_speedup = (
                p - expected_alpha * (p - 1)
            )

            check(
                math.isclose(
                    r["alpha"],
                    expected_alpha,
                    abs_tol=1e-5
                ),
                f"{label}: incorrect alpha"
            )

            check(
                math.isclose(
                    r["Sscaled"],
                    expected_speedup,
                    abs_tol=1e-5
                ),
                f"{label}: incorrect scaled speedup"
            )

            check(
                r["Eweak"] > 0,
                f"{label}: invalid efficiency"
            )

            r["task"] = task

            task_runtime += tp
            all_results.append(r)

            if task == 4:
                task4_results.append(r)

        # Verify weak-scaling efficiency.
        for r in records:

            if not all(
                key in r
                for key in ["p", "Tp", "Eweak"]
            ):
                continue

            baseline = [
                x["Tp"] for x in records
                if x.get("p") == 1
                and "Tp" in x
                and (
                    task != 4
                    or x.get("mode") == r.get("mode")
                )
            ]

            if not baseline or r["Tp"] <= 0:
                continue

            expected_efficiency = (
                statistics.mean(baseline) / r["Tp"]
            )

            # Task 1 stored p=1 efficiency as 1.0.
            if task == 1 and r["p"] == 1:
                expected_efficiency = 1.0

            check(
                math.isclose(
                    r["Eweak"],
                    expected_efficiency,
                    abs_tol=1e-5
                ),
                f"Task {task}, p={r['p']}: "
                "efficiency mismatch"
            )

        total_runtime += task_runtime

        print(
            f"Runtime: {task_runtime:.2f} seconds"
        )

        print(
            f"Runtime: {task_runtime / 60:.2f} minutes"
        )

    print("\n" + "=" * 95)
    print("TASK 4 - HASH CONSISTENCY")
    print("=" * 95)

    for p in WORKERS:

        ipc = [
            r for r in task4_results
            if r["p"] == p
            and r.get("mode") == "IPC"
        ]

        shared = [
            r for r in task4_results
            if r["p"] == p
            and r.get("mode") == "SharedMemory"
        ]

        if len(ipc) != 1 or len(shared) != 1:

            errors.append(
                f"Task 4: missing modes for p={p}"
            )

            print(f"p={p}: MISSING DATA")
            continue

        match = (
            ipc[0]["sha256"]
            == shared[0]["sha256"]
        )

        check(
            match,
            f"Task 4: hash mismatch for p={p}"
        )

        print(
            f"p={p}: "
            f"{'PASS' if match else 'FAIL'}"
        )

    print("\n" + "=" * 95)
    print("COMPLETE EXPERIMENTAL SUMMARY")
    print("=" * 95)

    header = (
        f"{'Task':<6}"
        f"{'Mode':<15}"
        f"{'p':>3}"
        f"{'Trial':>7}"
        f"{'W/W1':>10}"
        f"{'Tp(s)':>12}"
        f"{'Alpha':>12}"
        f"{'Eweak':>12}"
        f"{'Sscaled':>12}"
    )

    print(header)
    print("-" * 95)

    for r in all_results:

        print(
            f"{r['task']:<6}"
            f"{r.get('mode', '-'): <15}"
            f"{r['p']:>3}"
            f"{r.get('trial', 1):>7}"
            f"{r['work_ratio']:>10.3f}"
            f"{r['Tp']:>12.3f}"
            f"{r['alpha']:>12.6f}"
            f"{r['Eweak']:>12.6f}"
            f"{r['Sscaled']:>12.6f}"
        )

    print("-" * 95)

    print("\nTOTAL EXECUTION SUMMARY")

    print(
        f"Total experiments: {len(all_results)}/36"
    )

    print(
        f"Total runtime: {total_runtime:.2f} seconds"
    )

    print(
        f"Total runtime: {total_runtime / 60:.2f} minutes"
    )

    print(
        f"Required runtime: {MIN_RUNTIME} seconds"
    )

    check(
        len(all_results) == 36,
        "Incorrect total experiment count"
    )

    check(
        total_runtime >= MIN_RUNTIME,
        "Total runtime is below 95 minutes"
    )

    print(
        "Runtime verification:",
        "PASS" if total_runtime >= MIN_RUNTIME
        else "FAIL"
    )

    print("\n" + "=" * 95)

    if errors:

        print("FINAL VERIFICATION: FAIL")

        for error in errors:
            print("-", error)

        raise SystemExit(1)

    else:

        print("FINAL VERIFICATION: PASS")
        print("All automated checks passed.")

    print("=" * 95)


if __name__ == "__main__":
    main()
