"""Main evaluation: every agent x regime for each training seed, in parallel; one JSON per seed (resumable)."""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from aegis_v2.evalkit import evaluate_seed


def one(a):
    seed, kw, out = a
    import torch; torch.set_num_threads(1)
    p = Path(out) / f"seed{seed}.json"
    if p.exists(): return str(p)
    r = evaluate_seed(seed, **kw)
    p.write_text(json.dumps(r)); return str(p)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(30)))
    ap.add_argument("--models", default="models"); ap.add_argument("--out", default="results_v2/main")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regimes", nargs="+", default=None)
    ap.add_argument("--det-episodes", type=int, default=150)
    ap.add_argument("--tag", default="", help="model-name suffix used at training time (e.g. _k16)")
    ap.add_argument("--suite", default="legacy", choices=["legacy", "persistent"])
    ap.add_argument("--graph", default=None, choices=[None, "online_boutique", "sock_shop"])
    ap.add_argument("--criticality", default="ancestors", choices=["ancestors", "traffic_weighted", "pagerank"])
    a = ap.parse_args(); Path(a.out).mkdir(parents=True, exist_ok=True)
    kw = dict(n=a.n, models=a.models, regimes=a.regimes, det_episodes=a.det_episodes, tag=a.tag, graph_name=a.graph, criticality=a.criticality, suite=a.suite)
    with ProcessPoolExecutor(a.workers) as ex:
        for p in ex.map(one, [(s, kw, a.out) for s in a.seeds]): print("done", p, flush=True)
