"""Adds the do-nothing agent to existing per-seed result files (it is deterministic and needs no model), so the
30-seed main run does not have to be repeated.   PYTHONPATH=. python scripts/add_noop.py --dir results_v2/main"""
import argparse, glob, json
from aegis_v2.agents import NoopAgent
from aegis_v2.env import MicroserviceEnvV2
from aegis_v2.evalkit import EVAL_SEEDS
from aegis_v2.regimes import ALL_REGIMES
from aegis_v2.rollout import run_agent
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results_v2/main"); ap.add_argument("--n", type=int, default=8); a = ap.parse_args()
files = sorted(glob.glob(f"{a.dir}/seed*.json")); regs = list(json.load(open(files[0]))["regimes"])
res = {r: run_agent(MicroserviceEnvV2(a.n, 200, ALL_REGIMES[r]), lambda e: NoopAgent(), EVAL_SEEDS) for r in regs}
for f in files:
    d = json.load(open(f))
    for r in regs: d["regimes"][r]["always_noop"] = res[r]
    json.dump(d, open(f, "w"))
print("added always_noop to", len(files), "files;", {r: round(res[r]["availability"], 4) for r in regs})
