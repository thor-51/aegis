"""Matched-override-rate study with validation-tuned gates.

For each training seed and each gate score (uncertainty u(s); detector p_bad) a threshold is set so that the gate
fires on a TARGET fraction of calibration steps (seeds 20-39, in_distribution). For every target rate the gate is
run next to a random gate that overrides at the gate's *measured* rate in that very regime/seed. Gate rates are
also chosen on VALIDATION episodes (seeds 30000+, disjoint from evaluation) by maximising mean reward per step
over the validation regimes (target rate 0 = ungated is a candidate), then the chosen rate is evaluated on the
evaluation episodes. Nothing is tuned on evaluation seeds.
  PYTHONPATH=. python scripts/matched_rate.py --seeds $(seq 0 29) --models models --workers 6 --regimes high_rate hub_targeted cm2
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from aegis_v2.agents import ConservativeFallback
from aegis_v2.ensemble import BootstrappedDQN, EnsembleAgent
from aegis_v2.env import MicroserviceEnvV2, ActionType
from aegis_v2.evalkit import get_detector, EVAL_SEEDS, CAL_SEEDS
from aegis_v2.gates import GatedAgent, ScoreTrigger, RandomTrigger
from aegis_v2.regimes import ALL_REGIMES, SUITES
from aegis_v2.rollout import run_agent
from aegis_v2.stats import boot_ci, signflip_p, holm

RATES = [0.02, 0.05, 0.10, 0.20]
VAL_SEEDS = [30_000 + i for i in range(10)]
RM = (ActionType.RESTART, ActionType.MIGRATE)

def calibration_scores(pol, det, n, seeds, calib):
    us, ps = [], []
    for s in seeds:
        env = MicroserviceEnvV2(n, 200, ALL_REGIMES[calib]); obs, _ = env.reset(seed=s)
        for _ in range(env.T):
            a, u, _, _ = pol.uncertainty(obs); v, t = divmod(a, 5)
            us.append(u); ps.append(det.proba(obs, v, t) if t in RM else 0.0)
            obs, _, te, tr, _ = env.step(a)
            if te or tr: break
    return np.array(us), np.array(ps)

def one(a):
    seed, models, n, regimes, suite = a
    su = SUITES[suite]
    import torch; torch.set_num_threads(1)
    pol = BootstrappedDQN.load(Path(models) / f"bootstrap_seed{seed}.pt"); pol.norm_mode = "range" if suite == "persistent" else "capped"
    det = get_detector(seed, n, models, pol, train_regime=su["train"])
    us, ps = calibration_scores(pol, det, n, CAL_SEEDS, su["calib"])
    score = {"uncertainty": lambda c: c["u"], "detector": lambda c: det.proba(c["obs"], c["v"], c["t"]) if c["t"] in RM else 0.0}
    thr = {"uncertainty": {r: float(np.quantile(us, 1 - r)) for r in RATES}, "detector": {r: float(np.quantile(ps, 1 - r)) for r in RATES}}
    out = {"seed": seed, "thresholds": thr, "regimes": {}, "val": {}}
    def run(env, seeds, gate, rate):
        fb = lambda e: ConservativeFallback(n, e.topology)
        if gate == "ungated": return run_agent(env, lambda e: EnsembleAgent(pol), seeds)
        trig = lambda e: ScoreTrigger(score[gate], thr[gate][rate])
        return run_agent(env, lambda e: GatedAgent(pol, e.topology, trig(e), fb(e)), seeds)
    # ---- validation: pick one rate per gate (maximise mean reward over the validation regimes)
    chosen = {}
    for gate in score:
        best = ("ungated", None, -1e9)
        cands = [("ungated", None)] + [(gate, r) for r in RATES]
        for g, r in cands:
            rew = []
            for reg in regimes:
                env = MicroserviceEnvV2(n, 200, ALL_REGIMES[reg]); rew.append(run(env, VAL_SEEDS, g, r)["reward_per_step"])
            m = float(np.mean(rew)); out["val"][f"{gate}|{r}"] = m
            if m > best[2] + 1e-12: best = (g, r, m)
        chosen[gate] = best[1]                                       # None means "keep the ungated policy"
    out["chosen_rate"] = chosen
    # ---- evaluation on disjoint seeds
    for reg in regimes:
        env = MicroserviceEnvV2(n, 200, ALL_REGIMES[reg]); R = {"ungated": run(env, EVAL_SEEDS, "ungated", None)}
        for gate in score:
            for r in RATES:
                res = run(env, EVAL_SEEDS, gate, r); R[f"{gate}@{r}"] = res
                p = res["override_rate"]
                R[f"random_matched_{gate}@{r}"] = run_agent(env, lambda e, p=p: GatedAgent(pol, e.topology, RandomTrigger(p, 0), ConservativeFallback(n, e.topology)), EVAL_SEEDS)
            r = chosen[gate]
            R[f"{gate}@tuned"] = R[f"{gate}@{r}"] if r is not None else R["ungated"]
        out["regimes"][reg] = R
    return seed, out

def summarise(res, regimes):
    S = {}
    for reg in regimes:
        S[reg] = {}
        keys = list(next(iter(res.values()))["regimes"][reg])
        for k in keys:
            S[reg][k] = {m: boot_ci([res[s]["regimes"][reg][k][m] for s in res]) for m in ("harm", "availability", "outage_share", "reward_per_step", "override_rate")}
        S[reg]["_paired"] = {}
        for gate in ("uncertainty", "detector"):
            rows = []
            for r in RATES:
                for m in ("harm", "availability"):
                    x = [res[s]["regimes"][reg][f"{gate}@{r}"][m] for s in res]; y = [res[s]["regimes"][reg][f"random_matched_{gate}@{r}"][m] for s in res]
                    z = [res[s]["regimes"][reg]["ungated"][m] for s in res]
                    rows.append({"gate": gate, "rate": r, "metric": m, "gate_mean": float(np.mean(x)), "random_mean": float(np.mean(y)), "ungated_mean": float(np.mean(z)),
                                 "p_vs_random": signflip_p(x, y), "p_vs_ungated": signflip_p(x, z)})
            for m in ("harm", "availability"):
                sub = [q for q in rows if q["metric"] == m]
                for q, h in zip(sub, holm([q["p_vs_random"] for q in sub])): q["holm_vs_random"] = h
                for q, h in zip(sub, holm([q["p_vs_ungated"] for q in sub])): q["holm_vs_ungated"] = h
            S[reg]["_paired"][gate] = rows
        for gate in ("uncertainty", "detector"):
            x = {m: [res[s]["regimes"][reg][f"{gate}@tuned"][m] for s in res] for m in ("harm", "availability", "reward_per_step")}
            z = {m: [res[s]["regimes"][reg]["ungated"][m] for s in res] for m in x}
            S[reg][f"{gate}@tuned_vs_ungated"] = {m: {"gate": float(np.mean(x[m])), "ungated": float(np.mean(z[m])), "p": signflip_p(x[m], z[m])} for m in x}
    S["chosen_rate_counts"] = {g: {str(r): sum(1 for s in res if res[s]["chosen_rate"][g] == r) for r in [None] + RATES} for g in ("uncertainty", "detector")}
    return S

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(30))); ap.add_argument("--models", default="models")
    ap.add_argument("--n", type=int, default=8); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--regimes", nargs="+", default=["high_rate", "hub_targeted"]); ap.add_argument("--out", default="results_v2/matched_rate.json"); ap.add_argument("--suite", default="legacy", choices=["legacy", "persistent"])
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex: res = dict(ex.map(one, [(s, a.models, a.n, a.regimes, a.suite) for s in a.seeds]))
    S = summarise(res, a.regimes)
    for reg in a.regimes:
        print(f"\n=== {reg}  ({len(res)} seeds) ===  harm / availability (mean)")
        print(f"{'':32s}{'harm':>8s}{'avail':>8s}{'reward':>8s}{'override':>10s}")
        for k, c in S[reg].items():
            if k.startswith("_") or "tuned_vs" in k: continue
            print(f"{k:32s}{c['harm']['mean']:8.3f}{c['availability']['mean']:8.4f}{c['reward_per_step']['mean']:8.3f}{c['override_rate']['mean']:10.3f}")
        for gate in ("uncertainty", "detector"):
            t = S[reg][f"{gate}@tuned_vs_ungated"]
            print(f"  {gate} gate at validation-chosen rate vs ungated: harm {t['harm']['gate']:.3f} vs {t['harm']['ungated']:.3f} (p={t['harm']['p']:.4f}), availability {t['availability']['gate']:.4f} vs {t['availability']['ungated']:.4f} (p={t['availability']['p']:.4f})")
    print("\nvalidation-chosen rates (counts over seeds):", json.dumps(S["chosen_rate_counts"]))
    json.dump({"summary": S, "per_seed": res}, open(a.out, "w"), indent=1)
