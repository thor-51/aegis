"""Summarise results_live/live.json: mean +- std over episodes per agent (episodes are few; descriptive only)."""
import json, sys, collections, numpy as np
rows = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "results_live/live.json"))
by = collections.defaultdict(list)
for r in rows: by[r["agent"]].append(r)
print(f"{'agent':16s} n  avail            outage           bad_actions   harm          rm_actions  proposed_rm  override")
for k, v in by.items():
    f = lambda m: f"{np.mean([r[m] for r in v]):.3f}+-{np.std([r[m] for r in v]):.3f}"
    print(f"{k:16s} {len(v):2d} {f('availability'):16s} {f('outage_share'):16s} {np.mean([r['bad_actions'] for r in v]):6.1f}        {np.mean([r['harm'] for r in v]):6.2f}        {np.mean([r['rm_actions'] for r in v]):6.1f}     {np.mean([r.get('proposed_rm', 0) for r in v]):6.1f}      {np.mean([r['override_rate'] for r in v]):.3f}")
