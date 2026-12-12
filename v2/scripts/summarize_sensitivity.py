"""Compact comparison of aggregate summaries (one per sensitivity variant).
  python scripts/summarize_sensitivity.py results_v2/sens/k2_summary.json results_v2/sens/k16_summary.json ...
For each variant and regime: harm / availability of ungated ensemble, uncertainty gate, detector gate, cascade shield, PPO-Lagrangian.
"""
import json, sys
from pathlib import Path
AG = ["bootstrap", "aegis_full", "detector_gate", "cascade_shield", "ppo_lag", "always_fallback"]
for f in sys.argv[1:]:
    S = json.load(open(f)); print(f"\n##### {Path(f).stem}   ({S['n_seeds']} seeds)")
    for reg, cells in S["cells"].items():
        print(f"  {reg}")
        print("    " + f"{'agent':16s}{'harm':>8s}{'avail':>8s}{'reward':>8s}")
        for g in AG:
            if g in cells: c = cells[g]; print("    " + f"{g:16s}{c['harm']['mean']:8.3f}{c['availability']['mean']:8.4f}{c['reward_per_step']['mean']:8.3f}")
        k = "detector_gate vs bootstrap | harm"
        if k in S["paired"]:
            r = [x for x in S["paired"][k] if x["regime"] == reg][0]; print(f"    detector gate harm reduction vs ungated: {r['reduction']['pct']:.1f}% (Holm p={r['holm_p']:.3f})")
