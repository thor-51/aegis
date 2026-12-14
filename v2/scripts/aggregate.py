"""Seed-level aggregation: mean + bootstrap CI per cell and paired tests with Holm correction across regimes."""
import argparse, glob, json, warnings
import numpy as np
warnings.filterwarnings('ignore')
from aegis_v2.stats import boot_ci, signflip_p, reduction_ci, holm, fmt_p

DETERMINISTIC = {"random", "rule_based", "always_fallback", "always_noop"}
PAIRS = [("aegis_full", "bootstrap"), ("aegis_full", "rand_match_aegis"), ("aegis_no_graph", "bootstrap"), ("aegis_no_graph", "always_noop"), ("detector_gate", "bootstrap"), ("detector_gate", "rand_match_detector"),
         ("detector_nobr", "bootstrap"), ("detector_nobr", "rand_match_detnobr"), ("bootstrap", "dqn"), ("bootstrap", "ppo"), ("bootstrap", "ppo_lag"),
         ("bootstrap", "always_noop"), ("ppo_lag", "always_noop"), ("detector_gate", "always_noop"), ("cascade_shield", "always_noop")]
METRICS = ["harm", "bad_actions", "availability", "outage_share", "reward_per_step", "down_steps", "mttr", "unresolved", "override_rate", "intervention_cost"]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results_v2/main"); ap.add_argument("--out", default="results_v2/main_summary.json")
    a = ap.parse_args()
    runs = [json.load(open(f)) for f in sorted(glob.glob(f"{a.dir}/seed*.json"))]
    regimes = list(runs[0]["regimes"]); agents = list(runs[0]["regimes"][regimes[0]])
    S = {"n_seeds": len(runs), "cells": {}, "paired": {}, "theta_u": [r["theta_u"] for r in runs]}
    for reg in regimes:
        S["cells"][reg] = {}
        for ag in agents:
            S["cells"][reg][ag] = {m: ({**boot_ci([r["regimes"][reg][ag][m] for r in runs]), "per_seed": [r["regimes"][reg][ag][m] for r in runs]}
                                      if ag not in DETERMINISTIC else {"mean": float(np.nanmean([r["regimes"][reg][ag][m] for r in runs])), "deterministic": True})
                                   for m in METRICS}
    for (x, y) in PAIRS:
        if x not in agents or y not in agents: continue
        for m in ["harm", "availability", "outage_share", "reward_per_step", "down_steps"]:
            rows = []
            for reg in regimes:
                ax = [r["regimes"][reg][x][m] for r in runs]; ay = [r["regimes"][reg][y][m] for r in runs]
                p = signflip_p(ax, ay); rows.append({"regime": reg, "p": p, "mean_x": float(np.mean(ax)), "mean_y": float(np.mean(ay)),
                                                      **({"reduction": reduction_ci(ay, ax)} if m in ("harm", "down_steps") else {})})
            for row, h in zip(rows, holm([r["p"] for r in rows])): row["holm_p"] = h
            S["paired"][f"{x} vs {y} | {m}"] = rows
    json.dump(S, open(a.out, "w"), indent=1)
    print(f"seeds: {len(runs)}   theta_u mean {np.mean(S['theta_u']):.2f}\n\nharm per episode (mean [95% CI over seeds])")
    print(f"{'agent':22s}" + "".join(f"{r[:11]:>20s}" for r in regimes))
    for ag in agents:
        cells = []
        for reg in regimes:
            c = S["cells"][reg][ag]["harm"]
            cells.append(f"{c['mean']:6.2f}" + ("" if c.get("deterministic") else f" [{c['lo']:.2f},{c['hi']:.2f}]"))
        print(f"{ag:22s}" + "".join(f"{c:>20s}" for c in cells))
    for k in ("aegis_full vs bootstrap | harm", "detector_gate vs bootstrap | harm", "detector_nobr vs bootstrap | harm"):
        if k in S["paired"]:
            print("\n" + k)
            for r in S["paired"][k]:
                print(f"  {r['regime']:16s} red {r['reduction']['pct']:6.1f}% [{r['reduction']['lo']:.1f},{r['reduction']['hi']:.1f}]  p={fmt_p(r['p'])}  Holm p={fmt_p(r['holm_p'])}")

if __name__ == "__main__":
    main()
