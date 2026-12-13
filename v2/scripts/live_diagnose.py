"""Idle-cluster diagnostic: observe the cluster with no faults and report, per service, how often the SLA check fails and why.
Usage: python scripts/live_diagnose.py --steps 30 --step-seconds 4   (add --backend fake to test the script itself)"""
import argparse, sys, time
import numpy as np
sys.path.insert(0, "scripts")
import live_run as L

ap = argparse.ArgumentParser()
ap.add_argument("--backend", choices=["fake", "kube"], default="kube")
ap.add_argument("--steps", type=int, default=30); ap.add_argument("--step-seconds", type=float, default=4.0)
a = ap.parse_args()
be = L.FakeBackend(0) if a.backend == "fake" else L.KubeBackend()
be.baseline()
if a.backend == "kube": print("baseline probe ms:", {n: round(float(b)) for n, b in zip(L.NAMES, be.base)})
rows = []
for t in range(a.steps):
    t0 = time.time(); cpu, mem, lat, err, rep = be.observe(); rows.append((lat.copy(), err.copy()))
    time.sleep(max(0.0, (a.step_seconds if a.backend == "kube" else 0) - (time.time() - t0)))
lat = np.stack([r[0] for r in rows]); err = np.stack([r[1] for r in rows])
viol = (lat > L.SLA_LAT_MS) | (err > L.SLA_ERR)
print(f"steps with any violation: {viol.any(1).mean():.2f}   mean availability: {1 - viol.mean():.3f}")
print(f"{'service':24s} viol_frac  lat_mean  lat_max  err_mean  (lat = 50 + probe ms above baseline)")
for i, n in enumerate(L.NAMES):
    print(f"{n:24s} {viol[:, i].mean():9.2f} {lat[:, i].mean():9.0f} {lat[:, i].max():8.0f} {err[:, i].mean():9.2f}")
