import os
import time
import math
import json
import random
import hashlib
import resource
import multiprocessing as mp
import queue
from array import array
from multiprocessing.shared_memory import SharedMemory

WORKERS = [1, 2, 4, 8]
STEPS = 25
TARGET_TIME = 160
LOG_FILE = 'logs/task4.jsonl'
DT = 0.001
SOFTENING = 0.0001


def telemetry():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(pid=os.getpid(), ru_utime=r.ru_utime,
                ru_stime=r.ru_stime, ru_maxrss=r.ru_maxrss,
                ru_nvcsw=r.ru_nvcsw, ru_nivcsw=r.ru_nivcsw)


def initial_state(n):
    rng = random.Random(230103276)
    state = array('d')
    for _ in range(n):
        state.extend([rng.uniform(-1, 1), rng.uniform(-1, 1),
                      rng.uniform(-1, 1), 0., 0., 0.])
    return state


def calculate_chunk(state, n, lo, hi):
    output = array('d')
    for i in range(lo, hi):
        offset = i * 6
        x, y, z, vx, vy, vz = state[offset:offset+6]
        ax = ay = az = 0.0
        for j in range(n):
            if i == j:
                continue
            other = j * 6
            dx = state[other] - x
            dy = state[other+1] - y
            dz = state[other+2] - z
            distance_sq = dx*dx + dy*dy + dz*dz + SOFTENING
            inv = 1.0 / (distance_sq * math.sqrt(distance_sq))
            ax += dx * inv
            ay += dy * inv
            az += dz * inv
        vx += DT * ax / n
        vy += DT * ay / n
        vz += DT * az / n
        x += DT * vx
        y += DT * vy
        z += DT * vz
        output.extend([x, y, z, vx, vy, vz])
    return output


def ipc_worker(args):
    state, n, lo, hi = args
    start = time.perf_counter_ns()
    before = telemetry()
    output = calculate_chunk(state, n, lo, hi)
    return output, dict(pid=os.getpid(), lo=lo, hi=hi,
                        start_ns=start, end_ns=time.perf_counter_ns(),
                        resources_before=before, resources_after=telemetry())


def shared_worker(names, n, lo, hi, barrier, results):
    start = time.perf_counter_ns()
    before = telemetry()
    memories = []
    views = []
    try:
        for name in names:
            memory = SharedMemory(name=name)
            memories.append(memory)
            # macOS may allocate a page-rounded buffer.
            views.append(memory.buf[:n * 6 * 8].cast('d'))
        for step in range(STEPS):
            output = calculate_chunk(views[step % 2], n, lo, hi)
            views[(step+1) % 2][lo*6:hi*6] = output
            barrier.wait()
            if lo == 0 and (step+1) % 5 == 0:
                print(f'SharedMemory: step {step+1}/{STEPS}', flush=True)
        results.put(dict(pid=os.getpid(), lo=lo, hi=hi,
                         start_ns=start, end_ns=time.perf_counter_ns(),
                         resources_before=before, resources_after=telemetry()))
    except BaseException:
        barrier.abort()
        raise
    finally:
        for view in views:
            view.release()
        for memory in memories:
            memory.close()


def run_trial(p, n1, mode):
    n = round(math.sqrt(p) * n1)
    start = time.perf_counter_ns()
    parent_before = telemetry()
    state = initial_state(n)
    ctx = mp.get_context('spawn')
    ranges = [(i*n//p, (i+1)*n//p) for i in range(p)]
    worker_stats = []
    if mode == 'IPC':
        with ctx.Pool(p) as pool:
            setup_end = time.perf_counter_ns()
            for step in range(STEPS):
                results = pool.map(ipc_worker, [(state,n,lo,hi) for lo,hi in ranges])
                next_state = array('d')
                for output, stats in results:
                    next_state.extend(output)
                    worker_stats.append(stats)
                state = next_state
                if (step+1) % 5 == 0:
                    print(f'IPC p={p}: step {step+1}/{STEPS}', flush=True)
        parallel_end = time.perf_counter_ns()
    else:
        size = len(state) * state.itemsize
        memories = []
        processes = []
        results = ctx.Queue()
        barrier = ctx.Barrier(p)
        try:
            for _ in range(2):
                memories.append(SharedMemory(create=True, size=size))
            memories[0].buf[:size] = state.tobytes()
            names = [m.name for m in memories]
            for lo, hi in ranges:
                proc = ctx.Process(target=shared_worker,
                                   args=(names,n,lo,hi,barrier,results))
                processes.append(proc)
                proc.start()
            setup_end = time.perf_counter_ns()
            while len(worker_stats) < p:
                try:
                    worker_stats.append(results.get(timeout=1))
                except queue.Empty:
                    if any(proc.exitcode not in (None,0) for proc in processes):
                        raise RuntimeError('SharedMemory worker failed')
                    if all(not proc.is_alive() for proc in processes):
                        raise RuntimeError('Missing worker telemetry')
            for proc in processes:
                proc.join()
                if proc.exitcode != 0:
                    raise RuntimeError('SharedMemory worker failed')
            parallel_end = time.perf_counter_ns()
            state = array('d')
            state.frombytes(bytes(memories[STEPS % 2].buf[:size]))
        finally:
            for proc in processes:
                if proc.is_alive():
                    proc.terminate()
                if proc.pid is not None:
                    proc.join()
            results.close()
            results.join_thread()
            for memory in memories:
                memory.close()
                memory.unlink()
    digest = hashlib.sha256(state.tobytes()).hexdigest()
    parent_after = telemetry()
    end = time.perf_counter_ns()
    ts = (setup_end-start)/1e9
    tp = (end-start)/1e9
    tr = (end-parallel_end)/1e9
    alpha = (ts+tr)/tp
    return dict(task=4, trial=1, mode=mode, p=p, N1=n1, N=n,
                steps=STEPS, work_ratio=n*(n-1)/(n1*(n1-1)),
                parent_pid=os.getpid(), worker_pids=sorted({r['pid'] for r in worker_stats}),
                start_ns=start, end_ns=end, Tsetup=ts,
                Tparallel=(parallel_end-setup_end)/1e9, Treduce=tr,
                Tp=tp, alpha=alpha, Sscaled=p-alpha*(p-1), sha256=digest,
                parent_before=parent_before, parent_after=parent_after, workers=worker_stats)


def calibrate():
    n = 200
    for attempt in range(7):
        print(f'Calibration: testing N1={n}', flush=True)
        elapsed = run_trial(1,n,'IPC')['Tp']
        print(f'Calibration time: {elapsed:.2f}s', flush=True)
        if 145 <= elapsed <= 175:
            print(f'Calibration successful: N1={n}', flush=True)
            return n
        n = max(2, int(n*math.sqrt(TARGET_TIME/elapsed)))
    raise SystemExit('Calibration failed')


def main():
    os.makedirs('logs', exist_ok=True)
    if os.path.exists(LOG_FILE) and os.path.getsize(LOG_FILE):
        raise SystemExit('Nonempty log exists. Preserve it before restarting.')
    print('=== TASK 4: N-BODY WEAK SCALING ===', flush=True)
    print('CPU count:', os.cpu_count(), 'Architecture:', os.uname().machine)
    n1 = calibrate()
    baseline = {}
    cumulative = 0.0
    all_match = True
    with open(LOG_FILE, 'a') as log:
        for p in WORKERS:
            group = []
            for mode in ['IPC','SharedMemory']:
                print(f'Running p={p}, mode={mode}', flush=True)
                result = run_trial(p,n1,mode)
                if p == 1:
                    baseline[mode] = result['Tp']
                result['Eweak'] = baseline[mode]/result['Tp']
                cumulative += result['Tp']
                group.append(result)
                print(f"p={p} | Mode={mode} | Tp={result['Tp']:.3f}s | Alpha={result['alpha']:.6f} | Eweak={result['Eweak']:.6f} | Sscaled={result['Sscaled']:.6f}", flush=True)
                print('SHA256:',result['sha256'],flush=True)
            match = group[0]['sha256'] == group[1]['sha256']
            all_match = all_match and match
            print(f"Hash verification p={p}: {'PASS' if match else 'FAIL'}",flush=True)
            for result in group:
                result['hash_match'] = match
                log.write(json.dumps(result)+'\n')
                log.flush()
                os.fsync(log.fileno())
            print(f'Cumulative time: {cumulative/60:.2f} min',flush=True)
    print('=== TASK 4 COMPLETED ===')
    print('Hash verification:', 'PASS' if all_match else 'FAIL')
    print(f'Total runtime: {cumulative:.2f}s')
    print(f'Total minutes: {cumulative/60:.2f}')
    print('Results saved to:',LOG_FILE)
    if not all_match:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
