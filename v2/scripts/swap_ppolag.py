"""Evaluate the validation-chosen PPO-Lagrangian (e.g. tag _c16.0_e0.02) on all seeds and swap it in as `ppo_lag`.

Copies every results_v3/main/seed*.json to --out, keeps the old default configuration as `ppo_lag_default`, and stores the
tuned model's per-regime metrics as `ppo_lag`.  Then run scripts/aggregate.py on --out as usual.
  PYTHONPATH=. python scripts/swap_ppolag.py --src results_v3/main --out results_v3/main_tuned --models models_p --tag _c16.0_e0.02 --workers 6
"""
import argparse, glob, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from aegis_v2.env import MicroserviceEnvV2
from aegis_v2.evalkit import SB3Agent, load_sb3, EVAL_SEEDS
from aegis_v2.regimes import ALL_REGIMES
from aegis_v2.rollout import run_agent


def one(a):
    f, out, models, tag, n = a
    import torch; torch.set_num_threads(1)
    d = json.load(open(f)); seed = d["seed"]
    m = load_sb3("ppo_lag" + tag, seed, models)
    if m is None: raise FileNotFoundError(f"missing ppo_lag{tag}_seed{seed}.zip in {models}")
    for reg in d["regimes"]:
        d["regimes"][reg]["ppo_lag_default"] = d["regimes"][reg]["ppo_lag"]
        d["regimes"][reg]["ppo_lag"] = run_agent(MicroserviceEnvV2(n, 200, ALL_REGIMES[reg]), lambda e: SB3Agent(m), EVAL_SEEDS)
    p = Path(out) / Path(f).name; p.write_text(json.dumps(d)); return str(p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="results_v3/main"); ap.add_argument("--out", default="results_v3/main_tuned")
    ap.add_argument("--models", default="models_p"); ap.add_argument("--tag", default="_c16.0_e0.02")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(f"{a.src}/seed*.json"))
    with ProcessPoolExecutor(a.workers) as ex:
        for p in ex.map(one, [(f, a.out, a.models, a.tag, a.n) for f in files]): print("done", p, flush=True)
