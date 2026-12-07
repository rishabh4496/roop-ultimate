"""GIL cost of a callable: how much interpreter-lock time it takes from another thread.

gil_cost(fn, seconds) runs fn() in a loop on a worker thread while this thread spins a pure-Python counter.
The counter needs the GIL for every iteration, so the iterations it loses (vs. running alone) are the time fn's
thread held the GIL. Returns (wall_ms_per_call_alone, gil_ms_per_call).
"""
import sys
import threading
import time


def _spin(seconds):
    n = 0
    end = time.perf_counter() + seconds
    pc = time.perf_counter
    while pc() < end:
        for _ in range(200):
            n += 1
    return n


def wall_ms(fn, reps=50):
    fn()
    t = time.perf_counter()
    for _ in range(reps):
        fn()
    return 1000.0 * (time.perf_counter() - t) / reps


def gil_cost(fn, seconds=3.0):
    fn()
    alone = _spin(seconds)
    stop = threading.Event()
    calls = [0]

    def work():
        while not stop.is_set():
            fn()
            calls[0] += 1

    t = threading.Thread(target=work, daemon=True)
    t.start()
    shared = _spin(seconds)
    stop.set()
    t.join()
    lost_s = seconds * (1.0 - shared / float(alone))
    return 1000.0 * lost_s / max(calls[0], 1), calls[0]


def report(name, fn, seconds=3.0, reps=50):
    w = wall_ms(fn, reps)
    g, n = gil_cost(fn, seconds)
    print(f"{name:40s} wall {w:8.3f} ms/call   GIL {g:8.3f} ms/call  ({n} calls under contention)", flush=True)
    return w, g


if __name__ == "__main__":
    import numpy as np
    sys.setswitchinterval(0.005)
    a = np.random.rand(1500, 1500).astype(np.float32)
    report("calibration: pure python loop", lambda: sum(range(20000)))
    report("calibration: numpy matmul (releases)", lambda: a @ a, reps=5)
