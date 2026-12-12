"""Does the uncertainty score u(s) carry information about the failures the gate is meant to prevent?

For each training seed the ungated ensemble is rolled out on every regime. At every step we record u(s), its two
components, a version of u WITHOUT NOOP canonicalisation, the detector probability, the target's blast radius, and
the privileged label "the proposed RESTART/MIGRATE would be a bad action" (env.peek_healthy). Reported:
  1. OOD detection: AUROC of u for 'step comes from regime R' vs 'step comes from in_distribution'.
  2. Bad-action prediction on RESTART/MIGRATE proposals: AUROC / AUPRC of u, of d(s) alone, of s_norm alone,
     of u without canonicalisation, of the detector, of BR, and of a trivial indicator (target shows no symptoms).
     Prevalence of bad actions is printed so AUPRC can be read against chance.
  PYTHONPATH=. python scripts/uncertainty_analysis.py --seeds $(seq 0 29) --models models --workers 6
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from aegis_v2.detector import features
from aegis_v2.ensemble import BootstrappedDQN, canon
from aegis_v2.env import MicroserviceEnvV2, ActionType, N_ACTION_TYPES, N_FEAT
from aegis_v2.evalkit import get_detector, EVAL_SEEDS
from aegis_v2.regimes import ALL_REGIMES, SUITES
from aegis_v2.stats import boot_ci

RM = (ActionType.RESTART, ActionType.MIGRATE)

def auc(y, s):
    y = np.asarray(y); return float(roc_auc_score(y, s)) if 0 < y.sum() < len(y) else float("nan")
def ap(y, s):
    y = np.asarray(y); return float(average_precision_score(y, s)) if y.sum() > 0 else float("nan")

def rollout_records(pol, det, n, reg, seeds):
    rows = []
    for sd in seeds:
        env = MicroserviceEnvV2(n, 200, ALL_REGIMES[reg]); obs, _ = env.reset(seed=sd)
        for _ in range(env.T):
            q = pol.q_all(obs); a, u_cur, d, s_norm = pol.uncertainty(obs); d_nc = float(np.mean(q.argmax(1) != a))
            v, t = divmod(a, N_ACTION_TYPES)
            p = obs[: n * N_FEAT].reshape(n, N_FEAT)
            is_rm = t in RM
            bad = bool(is_rm and env.peek_healthy()[v])
            rows.append((u_cur, d, s_norm, 0.5 * d_nc + 0.5 * s_norm, det.proba(obs, v, t) if is_rm else 0.0,
                         env.topology.blast_radius(v), float(not (p[v, 2] >= 0.15 or p[v, 3] >= 0.10)), float(is_rm), float(bad)))
            obs, _, te, tr, _ = env.step(a)
            if te or tr: break
    return np.array(rows)

def one(a):
    seed, models, n, eps, suite = a
    global REGS; REGS = SUITES[suite]["regimes"]; BASE = REGS[0]
    import torch; torch.set_num_threads(1)
    pol = BootstrappedDQN.load(Path(models) / f"bootstrap_seed{seed}.pt"); pol.norm_mode = "range" if suite == "persistent" else "capped"
    det = get_detector(seed, n, models, pol, train_regime=SUITES[suite]["train"])
    R = {r: rollout_records(pol, det, n, r, EVAL_SEEDS[:eps]) for r in REGS}
    out = {"ood_auroc": {}, "bad": {}, "prevalence": {}}
    base = R[BASE]
    for r in REGS[1:]:
        y = np.r_[np.zeros(len(base)), np.ones(len(R[r]))]; u = np.r_[base[:, 0], R[r][:, 0]]
        out["ood_auroc"][r] = auc(y, u)
    names = {"u": 0, "d_only": 1, "s_norm_only": 2, "u_no_canon": 3, "detector": 4, "br": 5, "no_symptom_indicator": 6}
    for r in REGS:
        M = R[r]; M = M[M[:, 7] == 1]                      # RESTART/MIGRATE proposals only
        y = M[:, 8]; out["prevalence"][r] = float(y.mean()) if len(y) else float("nan"); out["bad"][r] = {}
        for k, c in names.items():
            out["bad"][r][k] = {"auroc": auc(y, M[:, c]), "auprc": ap(y, M[:, c])}
    return seed, out

if __name__ == "__main__":
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--seeds", type=int, nargs="+", default=list(range(30))); ap_.add_argument("--models", default="models")
    ap_.add_argument("--n", type=int, default=8); ap_.add_argument("--workers", type=int, default=4); ap_.add_argument("--eps", type=int, default=20)
    ap_.add_argument("--out", default="results_v2/uncertainty_analysis.json"); ap_.add_argument("--suite", default="legacy", choices=["legacy", "persistent"])
    a = ap_.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as ex: res = dict(ex.map(one, [(s, a.models, a.n, a.eps, a.suite) for s in a.seeds]))
    REGS = SUITES[a.suite]["regimes"]
    S = {"n_seeds": len(res), "ood_auroc": {}, "bad": {}, "prevalence": {}}
    print(f"seeds: {len(res)}\n\nOOD detection: AUROC of u (in_distribution vs regime)")
    for r in REGS[1:]:
        c = boot_ci([res[s]["ood_auroc"][r] for s in res]); S["ood_auroc"][r] = c; print(f"  {r:16s} {c['mean']:.3f} [{c['lo']:.3f}, {c['hi']:.3f}]")
    for r in REGS:
        S["prevalence"][r] = boot_ci([res[s]["prevalence"][r] for s in res]); S["bad"][r] = {}
        print(f"\nBad-action prediction on RESTART/MIGRATE proposals, regime {r} (prevalence {S['prevalence'][r]['mean']:.3f})")
        print(f"  {'score':22s}{'AUROC':>22s}{'AUPRC':>22s}")
        for k in res[next(iter(res))]["bad"][r]:
            A = boot_ci([res[s]["bad"][r][k]["auroc"] for s in res]); P = boot_ci([res[s]["bad"][r][k]["auprc"] for s in res])
            S["bad"][r][k] = {"auroc": A, "auprc": P}
            print(f"  {k:22s}{A['mean']:8.3f} [{A['lo']:.3f},{A['hi']:.3f}]{P['mean']:8.3f} [{P['lo']:.3f},{P['hi']:.3f}]")
    json.dump({"summary": S, "per_seed": res}, open(a.out, "w"), indent=1)
