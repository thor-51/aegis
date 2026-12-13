"""Measure how long `kubectl rollout restart` leaves a service failing its health probe on the live cluster.
Run with the cluster up and the probe pod installed:  python scripts/live_measure_restart.py --reps 3
Prints, per service, the seconds until the probe passes again, and the suggested --tau LO HI (in steps of --step-seconds)."""
import argparse, math, subprocess, sys, time
import numpy as np
sys.path.insert(0, ".")
sys.path.insert(0, "scripts")
from live_run import KubeBackend, NAMES, sh

ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--step-seconds", type=float, default=4.0)
ap.add_argument("--services", nargs="*", default=["adservice", "currencyservice", "productcatalogservice", "cartservice", "frontend"])
a = ap.parse_args()
be = KubeBackend(); be.baseline()
secs = []
for name in a.services:
    v = NAMES.index(name)
    for r in range(a.reps):
        t0 = time.time(); be.restart(v); seen_fail = False; t_end = None
        while time.time() - t0 < 150:
            ms, fail = be._probe_all()
            if fail[v]: seen_fail = True
            elif seen_fail: t_end = time.time() - t0; break
            elif time.time() - t0 > 40: break         # no failure within 40 s: no downtime
            time.sleep(0.5)
        if t_end is None: t_end = 0.0   # never failed: no downtime
        secs.append(t_end); print(f"{name} rep{r}: failing for {t_end:5.1f}s (saw failure: {seen_fail})", flush=True)
        time.sleep(15)
be.cleanup()
q = np.percentile(secs, [10, 90]) / a.step_seconds
lo, hi = max(1, int(math.floor(q[0]))), max(2, int(math.ceil(q[1])) + 1)
print(f"median {np.median(secs):.1f}s, p10-p90 {np.percentile(secs,10):.1f}-{np.percentile(secs,90):.1f}s -> suggested: --tau {lo} {hi}")
