import time

import numpy as np
import torch

from ..simulation.runner import make_estimator

TIMED_REGION = ("one call of estimator.step(measurement): EKF prediction, feature extraction and "
                "confidence-network inference (ML method only), and all measurement updates; "
                "excludes simulation, metric computation, plotting, and file I/O")


def _summary(ns: np.ndarray) -> dict:
    us = ns / 1000.0
    return {
        "n_steps": int(us.size),
        "mean_us": float(us.mean()),
        "median_us": float(np.median(us)),
        "p05_us": float(np.percentile(us, 5)),
        "p95_us": float(np.percentile(us, 95)),
        "p99_us": float(np.percentile(us, 99)),
        "sd_us": float(us.std(ddof=1)),
    }


def benchmark_methods(episodes, noise, bundle, methods, warmup_episodes: int = 2, torch_threads: int = 1) -> dict:
    prev_threads = torch.get_num_threads()
    torch.set_num_threads(torch_threads)
    try:
        prepared = [(ep, ep.measurements()) for ep in episodes]
        out = {}
        for method in methods:
            for ep, meas in prepared[:warmup_episodes]:
                est = make_estimator(method, ep, noise, bundle)
                for m in meas:
                    est.step(m)
            samples = []
            for ep, meas in prepared[warmup_episodes:]:
                est = make_estimator(method, ep, noise, bundle)
                for m in meas:
                    t0 = time.perf_counter_ns()
                    est.step(m)
                    samples.append(time.perf_counter_ns() - t0)
            out[method] = _summary(np.array(samples, dtype=float))
        return {
            "timed_region": TIMED_REGION,
            "clock": "time.perf_counter_ns",
            "torch_threads": torch_threads,
            "warmup_episodes": warmup_episodes,
            "timed_episodes": len(prepared) - warmup_episodes,
            "methods": out,
        }
    finally:
        torch.set_num_threads(prev_threads)
