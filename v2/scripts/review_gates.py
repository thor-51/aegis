"""Fair test of the uncertainty gate and restart/migrate-only random controls for the rate-tuned gates.

Everything here uses the persistent suite and the models already trained in models_p (nothing is retrained).
Per seed and regime it evaluates, on the usual evaluation episodes (seeds 10000-10019):

  ungated                  the ensemble as is
  unc_br                   uncertainty gate, u > theta_u(85th pct) AND BR > 0.5  (the paper's current variant), any step
  unc_nobr                 uncertainty gate WITHOUT the BR condition, any step
  unc_nobr_rm              the same gate restricted to RESTART/MIGRATE proposals
  unc_tuned                uncertainty score at the validation-chosen rate (from matched_rate.json), any step
  unc_tuned_rm             the same threshold, restricted to RESTART/MIGRATE proposals
  det_tuned                detector score at the validation-chosen rate (fires only on RESTART/MIGRATE by construction)
and for every gate g a control  rr_<g>:  a random gate that fires ONLY on RESTART/MIGRATE proposals, with probability q
chosen so that the share of RESTART/MIGRATE proposals it overrides equals the gate's (re-scaled once), same fallback.
`override_rate` in this file is that share. Gates that also act on non-restart steps (unc_br, unc_nobr, unc_tuned) can
change SCALE/NOOP steps, which no restart-only control reproduces; compare them with their *_rm versions to see how much
of an effect comes from those other steps.

  PYTHONPATH=. python scripts/review_gates.py --models models_p --matched results_v3/matched_rate.json --workers 6 \
      --out results_v3/review_gates.json
"""
import argparse, json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from aegis_v2.agents import ConservativeFallback
from aegis_v2.ensemble import BootstrappedDQN, EnsembleAgent
from aegis_v2.env import MicroserviceEnvV2, ActionType, N_ACTION_TYPES
from aegis_v2.evalkit import get_detector, EVAL_SEEDS, CAL_SEEDS
from aegis_v2.gates import GatedAgent, UncertaintyTrigger, ScoreTrigger, calibrate_theta_u
from aegis_v2.regimes import ALL_REGIMES, SUITES
from aegis_v2.rollout import run_agent
from aegis_v2.stats import boot_ci

RM = (ActionType.RESTART, ActionType.MIGRATE)
KEYS = ["harm", "availability", "outage_share", "reward_per_step", "override_rate"]


class CGA(GatedAgent):
    """GatedAgent whose reported override_rate is the share of RESTART/MIGRATE proposals that it overrides."""
    def __init__(self, *a, **k): super().__init__(*a, **k); self.rm_p = self.rm_o = 0
    def act(self, obs):
        a, u, _, _ = self.policy.uncertainty(obs); v, t = divmod(a, N_ACTION_TYPES)
        ctx = {"obs": obs, "a": a, "u": u, "v": v, "t": t, "br": self.top.blast_radius(v)}
        isrm = t in RM; self.n_calls += 1; self.rm_p += int(isrm)
        if self.trigger(ctx):
            self.n_overrides += 1; self.rm_o += int(isrm); return int(self.fallback.act(obs))
        return a
    @property
    def override_rate(self): return self.rm_o / self.rm_p if self.rm_p else 0.0


class RMOnly:
    def __init__(self, inner): self.inner = inner
    def __call__(self, c): return c["t"] in RM and self.inner(c)


class RMRandom:
    def __init__(self, q, seed=0): self.q, self.rng = q, np.random.default_rng(seed)
    def __call__(self, c): return c["t"] in RM and bool(self.rng.random() < self.q)


def one(a):
    seed, models, n, regimes, matched = a
    import torch; torch.set_num_threads(1)
    su = SUITES["persistent"]
    pol = BootstrappedDQN.load(Path(models) / f"bootstrap_seed{seed}.pt"); pol.norm_mode = "range"
    det = get_detector(seed, n, models, pol, train_regime=su["train"])
    mk = lambda r=su["calib"]: MicroserviceEnvV2(n, 200, ALL_REGIMES[r])
    theta_u = calibrate_theta_u(pol, mk, CAL_SEEDS, 85.0)
    m = matched[str(seed)]; chosen = m["chosen_rate"]; thr = m["thresholds"]
    dscore = lambda c: det.proba(c["obs"], c["v"], c["t"]) if c["t"] in RM else 0.0
    gates = {"unc_br": UncertaintyTrigger(theta_u, 0.5), "unc_nobr": UncertaintyTrigger(theta_u, None),
             "unc_nobr_rm": RMOnly(UncertaintyTrigger(theta_u, None))}
    ru, rd = chosen.get("uncertainty"), chosen.get("detector")
    if ru is not None:
        t = ScoreTrigger(lambda c: c["u"], thr["uncertainty"][str(ru)]); gates["unc_tuned"] = t; gates["unc_tuned_rm"] = RMOnly(t)
    if rd is not None: gates["det_tuned"] = ScoreTrigger(dscore, thr["detector"][str(rd)])
    out = {"_chosen": chosen, "_theta_u": theta_u}
    for reg in regimes:
        env = MicroserviceEnvV2(n, 200, ALL_REGIMES[reg]); fb = lambda e: ConservativeFallback(n, e.topology)
        R = {"ungated": run_agent(env, lambda e: EnsembleAgent(pol), EVAL_SEEDS)}
        for g, trig in gates.items():
            r = run_agent(env, lambda e, trig=trig: CGA(pol, e.topology, trig, fb(e)), EVAL_SEEDS); R[g] = r
            share = r["override_rate"]
            mkr = lambda q: run_agent(env, lambda e: CGA(pol, e.topology, RMRandom(q, 0), fb(e)), EVAL_SEEDS)
            q = min(1.0, share); rr = mkr(q)
            if share > 1e-9 and rr["override_rate"] > 1e-9 and abs(rr["override_rate"] - share) / share > 0.03:
                q = min(1.0, q * share / rr["override_rate"]); rr = mkr(q)
            rr["q"] = q; R["rr_" + g] = rr
        for g in ("unc_tuned", "unc_tuned_rm", "det_tuned"):          # chosen rate "none" means the ungated policy
            if g not in R: R[g] = R["ungated"]; R["rr_" + g] = R["ungated"]
        out[reg] = R
    return seed, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(30))); ap.add_argument("--models", default="models_p")
    ap.add_argument("--matched", default="results_v3/matched_rate.json"); ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4); ap.add_argument("--regimes", nargs="+", default=None)
    ap.add_argument("--out", default="results_v3/review_gates.json")
    a = ap.parse_args(); Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    regimes = a.regimes or SUITES["persistent"]["regimes"]
    matched = json.load(open(a.matched))["per_seed"]
    with ProcessPoolExecutor(a.workers) as ex: res = dict(ex.map(one, [(s, a.models, a.n, regimes, matched) for s in a.seeds]))
    names = ["ungated", "unc_br", "unc_nobr", "unc_nobr_rm", "unc_tuned", "unc_tuned_rm", "det_tuned"]
    for reg in regimes:
        print(f"\n=== {reg} ({len(res)} seeds)   [override = share of RESTART/MIGRATE proposals overridden]")
        print(f"  {'agent':18s}{'harm':>8s}{'avail':>9s}{'reward':>9s}{'override':>10s}")
        for g in names:
            for h in ([g] if g == "ungated" else [g, "rr_" + g]):
                c = {k: boot_ci([res[s][reg][h][k] for s in res])["mean"] for k in KEYS}
                print(f"  {h:18s}{c['harm']:8.3f}{c['availability']:9.4f}{c['reward_per_step']:9.3f}{c['override_rate']:10.3f}")
    json.dump({"per_seed": res}, open(a.out, "w"))
    print("wrote", a.out)
