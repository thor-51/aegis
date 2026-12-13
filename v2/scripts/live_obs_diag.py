"""Compare what the policy sees on the cluster with what it saw in training.
  python scripts/live_obs_diag.py --backend kube --models models_p --tag _obl --steps 25 --fault-svc 6 --fault latency_spike
Prints, per step, the observation row of the faulty service and of one healthy service, and the action the (ungated) policy picks;
then the same quantities from the live-matched simulator, so the two can be compared by eye."""
import argparse, sys, time
import numpy as np
sys.path.insert(0, "."); sys.path.insert(0, "scripts")
from dataclasses import replace
from live_run import *
from aegis_v2.regimes import LIVE_TRAIN
from aegis_v2.env import MicroserviceEnvV2

ap = argparse.ArgumentParser(); ap.add_argument("--backend", default="kube"); ap.add_argument("--models", default="models_p"); ap.add_argument("--tag", default="_obl")
ap.add_argument("--steps", type=int, default=25); ap.add_argument("--fault-svc", type=int, default=6); ap.add_argument("--fault", default="latency_spike")
ap.add_argument("--step-seconds", type=float, default=4.0); ap.add_argument("--tau", type=int, nargs=2, default=[1, 13])
a = ap.parse_args()
pol = BootstrappedDQN.load(Path(a.models) / f"bootstrap{a.tag}_seed0.pt"); pol.norm_mode = "range"; ag = EnsembleAgent(pol)
fmt = lambda o, i: " ".join(f"{x:5.2f}" for x in o[i * N_FEAT:(i + 1) * N_FEAT])
names = ["NOOP", "UP", "DOWN", "RESTART", "MIGRATE"]
be = FakeBackend(0) if a.backend == "fake" else KubeBackend(); be.baseline(); f = a.fault_svc; h = (f + 3) % N
print(f"features: cpu mem lat err rep.  faulty={NAMES[f]}  healthy={NAMES[h]}")
obs_t = be.observe(); tsf = 50
try:
    for t in range(a.steps):
        if t == 3: be.inject(f, a.fault); tsf = 0
        t0 = time.time(); obs = to_obs(*obs_t, tsf); tsf += 1
        act = int(ag.act(obs)); v, ty = divmod(act, N_ACTION_TYPES)
        print(f"t={t:2d} faulty[{fmt(obs, f)}] healthy[{fmt(obs, h)}] tsf={obs[-1]:.2f} -> {NAMES[ty]} {NAMES[v] if v < N else v}", flush=True)
        time.sleep(max(0.0, (a.step_seconds if a.backend == 'kube' else 0) - (time.time() - t0))); obs_t = be.observe()
finally:
    be.cleanup()
n, g = get_graph("online_boutique"); env = MicroserviceEnvV2(n, 200, replace(LIVE_TRAIN, tau_lo=a.tau[0], tau_hi=a.tau[1]), fixed_graph=g)
o, _ = env.reset(seed=5); env.tsf = 50; print("--- live-matched simulator, same fault at t=3, same policy")
for t in range(min(a.steps, 12)):
    if t == 3: env.fault[f] = a.fault; env.fault_ttl[f] = 10 ** 6; env.tsf = 0
    act = int(ag.act(o)); v, ty = divmod(act, N_ACTION_TYPES)
    print(f"t={t:2d} faulty[{fmt(o, f)}] healthy[{fmt(o, h)}] tsf={o[-1]:.2f} -> {names[ty]} {NAMES[v]}")
    o, *_ = env.step(act)
