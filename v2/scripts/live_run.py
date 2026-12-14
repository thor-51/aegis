"""Live-cluster experiment harness (Online Boutique on kind + Chaos Mesh).  See live/README.md.

Agents trained in the simulator on the Online Boutique graph are run against a cluster, with identical pre-generated
fault schedules per (episode seed), and compared on availability, outage share, bad actions and blast-weighted harm.
Backends: 'fake' (in-memory, for testing the harness; NOT a result) and 'kube' (kubectl + Chaos Mesh; untested until you run it).
"""
import argparse, json, subprocess, time, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from aegis_v2.graphs import ONLINE_BOUTIQUE, get_graph
from aegis_v2.topology import ServiceTopology
from aegis_v2.env import N_ACTION_TYPES, N_FEAT, ActionType
from aegis_v2.agents import ConservativeFallback, CascadeShield, NoopAgent
from aegis_v2.ensemble import BootstrappedDQN, EnsembleAgent
from aegis_v2.gates import GatedAgent, DetectorTrigger

NAMES = sorted(set(ONLINE_BOUTIQUE) | {c for v in ONLINE_BOUTIQUE.values() for c in v})   # same order as get_graph
N = len(NAMES); IDX = {s: i for i, s in enumerate(NAMES)}
FAULTS = ("cpu_spike", "latency_spike", "crash_loop")
LAT_BASE_MS, SLA_LAT_MS, SLA_ERR = 50.0, 200.0, 0.2
GRPC_SERVICES = [x for x in NAMES if x not in ("frontend", "redis-cart")]   # probed from the aegis-probe pod (see live/install_probe.sh)


def schedule(seed, T, p):
    """Fault schedule shared by all agents: list of (step, service index, fault type). Persistent until the target is restarted."""
    rng = np.random.default_rng(900_000 + seed); out = []
    for t in range(T):
        if rng.random() < p: out.append((t, int(rng.integers(N)), FAULTS[int(rng.integers(len(FAULTS)))]))
    return out


class FakeBackend:
    """In-memory stand-in with the same interface; for testing the harness only."""
    def __init__(self, seed): self.rng = np.random.default_rng(seed); self.faults = {}; self.down = {}; self.rep = np.ones(N)
    def baseline(self): pass
    def inject(self, v, f): self.faults[v] = f
    def clear(self, v): self.faults.pop(v, None)
    def restart(self, v): self.clear(v); self.down[v] = 2
    def scale(self, v, d): self.rep[v] = float(np.clip(self.rep[v] + d, 1, 3))
    def observe(self):
        cpu = np.full(N, 0.3); lat = np.full(N, LAT_BASE_MS); err = np.zeros(N)
        for v, f in self.faults.items():
            if f == "cpu_spike": cpu[v] = 0.95; lat[v] += 120
            if f == "latency_spike": lat[v] += 400
            if f == "crash_loop": err[v] = 1.0
        for v in list(self.down):
            lat[v] = 2000; err[v] = 1.0; self.down[v] -= 1
            if self.down[v] <= 0: del self.down[v]
        return cpu, np.full(N, 0.3), lat, err, self.rep.copy()
    def cleanup(self): pass


def sh(cmd, timeout=30, check=False):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check)


class KubeBackend:
    def __init__(self, ns="default", chaos_dir="live/chaos", seed=0):
        self.ns, self.cd = ns, Path(chaos_dir); self.base = np.zeros(N); self.window = [np.zeros(N)] * 3
        self.rep = np.ones(N); self.ports = self._ports(); self.calibrate = True; self.cpu0 = np.zeros(N); self.mem0 = np.zeros(N)
    def _ports(self):
        out = {}
        for n_ in GRPC_SERVICES:
            r = sh(["kubectl", "-n", self.ns, "get", "svc", n_, "-o", "jsonpath={.spec.ports[0].port}"], 15)
            out[n_] = r.stdout.strip()
        return out
    def _probe_all(self):
        """One kubectl exec per step: timings are taken inside the aegis-probe pod, so the laptop's kubectl overhead stays out of them."""
        args = [f"{n_}:{self.ports.get(n_, '')}" for n_ in NAMES]
        try:
            r = sh(["kubectl", "-n", self.ns, "exec", "aegis-probe", "--", "sh", "/tmp/probe.sh", *args], 20)
            out = parse_probe(r.stdout)
        except Exception:
            out = {}
        ms = np.array([out.get(n_, (6000.0, 1))[0] for n_ in NAMES], dtype=float)
        fail = np.array([float(out.get(n_, (6000.0, 1))[1] != 0) for n_ in NAMES])
        return ms, fail
    def _top(self):
        cpu = np.zeros(N); mem = np.zeros(N)
        r = sh(["kubectl", "-n", self.ns, "top", "pods", "--no-headers"], 20)
        for line in r.stdout.splitlines():
            p = line.split()
            if len(p) < 3: continue
            for i, s_ in enumerate(NAMES):
                if p[0].startswith(s_ + "-"):
                    cpu[i] = max(cpu[i], min(1.0, float(p[1].rstrip("m")) / 200.0)); mem[i] = max(mem[i], min(1.0, float(p[2].rstrip("Mi")) / 256.0))
        return cpu, mem
    def baseline(self):
        healed = False; t_w = time.time()   # after the previous episode's faults and restarts, pods can take a few minutes to recover (a JVM service ~1 min): wait for them
        while True:
            ms0, fail0 = self._probe_all()
            if not fail0.any() or time.time() - t_w > 300: break
            if not healed and time.time() - t_w > 120:   # a pod stuck in CrashLoopBackOff backs off for minutes: recreate it once
                for i in np.where(fail0 > 0)[0]: sh(["kubectl", "-n", self.ns, "delete", "pod", "-l", f"app={NAMES[i]}", "--wait=false"], 30)
                print("preflight: recreated failing pods:", [NAMES[i] for i in np.where(fail0 > 0)[0]], flush=True); healed = True
            time.sleep(5)
        if fail0.any():   # refuse to run against a cluster whose probes already fail (wrong context, missing probe pod, pods not ready)
            raise RuntimeError("probes failing before the run: " + ", ".join(NAMES[i] for i in np.where(fail0 > 0)[0]) + ". Check `kubectl config current-context`, `kubectl get pods`, and live/install_probe.sh.")
        runs = [self._probe_all()[0] for _ in range(8)]; self.base = np.median(np.stack(runs), 0)
        tops = [self._top() for _ in range(3)]; self.cpu0 = np.median(np.stack([t[0] for t in tops]), 0); self.mem0 = np.median(np.stack([t[1] for t in tops]), 0)
    def inject(self, v, f):
        tpl = {"cpu_spike": "stress_cpu", "latency_spike": "network_delay", "crash_loop": "pod_failure"}[f]
        y = (self.cd / f"{tpl}.yaml.tmpl").read_text().replace("{{SVC}}", NAMES[v]).replace("{{NS}}", self.ns)
        subprocess.run(["kubectl", "apply", "-f", "-"], input=y, text=True, capture_output=True, timeout=30)
    def clear(self, v):
        sh(["kubectl", "-n", self.ns, "delete", "stresschaos,networkchaos,podchaos", "-l", f"aegis-svc={NAMES[v]}", "--ignore-not-found"], 60)
    def restart(self, v):
        self.clear(v)   # RESTART = kill the pod and let the deployment recreate it (a 1-replica service is down until the new pod is ready).
        # `rollout restart` is NOT used: its surge pod keeps the service up, so a restart would cost nothing on this cluster.
        sh(["kubectl", "-n", self.ns, "delete", "pod", "-l", f"app={NAMES[v]}", "--wait=false"], 30)
    def scale(self, v, d):
        self.rep[v] = float(np.clip(self.rep[v] + d, 1, 3))
        sh(["kubectl", "-n", self.ns, "scale", f"deployment/{NAMES[v]}", f"--replicas={int(self.rep[v])}"], 30)
    def observe(self):
        ms, fail = self._probe_all(); self.window = self.window[1:] + [fail]
        lat = LAT_BASE_MS + np.maximum(0.0, ms - self.base); err = np.mean(self.window, 0)
        cpu, mem = self._top(); rep = self.rep.copy()
        if self.calibrate:   # map the idle cluster onto the simulator's healthy ranges (cpu, mem ~0.35; 2 replicas) and keep the spike direction
            cpu = np.clip(0.35 + 0.65 * (cpu - self.cpu0) / np.maximum(1.0 - self.cpu0, 1e-6), 0.05, 1.0)
            mem = np.clip(0.35 + (mem - self.mem0), 0.05, 1.0); pass   # replicas are reported as they are (the live-matched simulator starts at 1 replica)
        return cpu, mem, lat, err, rep
    def cleanup(self):
        sh(["kubectl", "-n", self.ns, "delete", "stresschaos,networkchaos,podchaos", "-l", "aegis-svc", "--ignore-not-found"], 120)
        for s_ in NAMES: sh(["kubectl", "-n", self.ns, "scale", f"deployment/{s_}", "--replicas=1"], 30)


def parse_probe(text):
    out = {}
    for line in text.splitlines():
        p = line.split()
        if len(p) == 3:
            try: out[p[0]] = (float(p[1]), int(p[2]))
            except ValueError: pass
    return out


def to_obs(cpu, mem, lat, err, rep, tsf):
    f = np.stack([cpu, mem, np.minimum(1.0, lat / 1000.0), err, rep / 10.0], 1)
    return np.concatenate([f.reshape(-1), [min(1.0, tsf / 50.0)]]).astype(np.float32)


def run_episode(agent, top, backend, sched, T, step_s):
    faulty = {}; log = dict(avail=[], outage=[], bad=[], harm=[], rm=[], overrides=0, calls=0, proposed=[], final=[], types=[0] * N_ACTION_TYPES)
    obs_t = backend.observe(); tsf = 0
    for t in range(T):
        for (st, v, f) in sched:
            if st == t: backend.inject(v, f); faulty[v] = f; tsf = 0
        t0 = time.time(); cpu, mem, lat, err, rep = obs_t
        obs = to_obs(cpu, mem, lat, err, rep, tsf); tsf += 1
        a = int(agent.act(obs)); v, ty = divmod(a, N_ACTION_TYPES)
        pol = getattr(agent, "policy", None)
        if pol is not None:
            pa = int(pol.act(obs)); pv, pt = divmod(pa, N_ACTION_TYPES)
            log["proposed"].append((t, pv, int(pt))); log["final"].append((t, v, int(ty)))
        log["types"][int(ty)] += 1
        sym = lambda i: lat[i] >= 150.0 or err[i] >= 0.10
        if ty in (ActionType.RESTART, ActionType.MIGRATE):
            bad = (v not in faulty) and ((not sym(v)) or any(d in faulty for d in top.dependencies(v)))
            log["rm"].append(1); log["bad"].append(int(bad)); log["harm"].append(top.blast_radius(v) * bad)
            backend.restart(v); faulty.pop(v, None)
        else:
            log["rm"].append(0); log["bad"].append(0); log["harm"].append(0.0)
            if ty == ActionType.SCALE_UP: backend.scale(v, +1)
            elif ty == ActionType.SCALE_DOWN: backend.scale(v, -1)
        viol = (lat > SLA_LAT_MS) | (err > SLA_ERR)
        log["avail"].append(1.0 - viol.mean()); log["outage"].append(float(viol.any()))
        time.sleep(max(0.0, step_s - (time.time() - t0)))
        obs_t = backend.observe()
    log["overrides"] = getattr(agent, "n_overrides", 0); log["calls"] = getattr(agent, "n_calls", 0)
    return {"availability": float(np.mean(log["avail"])), "outage_share": float(np.mean(log["outage"])), "bad_actions": float(sum(log["bad"])),
            "harm": float(sum(log["harm"])), "rm_actions": float(sum(log["rm"])),
            "override_rate": log["overrides"] / log["calls"] if log["calls"] else 0.0,
            "action_counts": dict(zip(["NOOP", "SCALE_UP", "SCALE_DOWN", "RESTART", "MIGRATE"], log["types"])),
            "proposed_rm": sum(1 for (_, _, pt) in log["proposed"] if pt in (3, 4)), "faults": [(st, v, f) for (st, v, f) in sched]}


def build_agents(models, seed, top, tag, det_episodes, live_det=True, tau=None):
    pol = BootstrappedDQN.load(Path(models) / f"bootstrap{tag}_seed{seed}.pt"); pol.norm_mode = "range"
    from aegis_v2.evalkit import get_detector
    from aegis_v2.regimes import SUITES
    n, graph = get_graph("online_boutique")
    reg = SUITES["live"]["train"] if live_det else SUITES["persistent"]["train"]
    if tau:
        from dataclasses import replace
        reg = replace(reg, tau_lo=tau[0], tau_hi=tau[1])
    det = get_detector(seed, n, models, pol, det_episodes, tag, graph, reg)
    fb = lambda: ConservativeFallback(N, top)
    return {"do_nothing": lambda: NoopAgent(), "always_fallback": fb,
            "ungated": lambda: EnsembleAgent(pol),
            "detector_nobr": lambda: GatedAgent(pol, top, DetectorTrigger(det, 0.5, None)),
            "cascade_shield": lambda: CascadeShield(EnsembleAgent(pol), N, top, fb())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["fake", "kube"], default="fake")
    ap.add_argument("--models", default="models_p"); ap.add_argument("--tag", default="_ob")
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0]); ap.add_argument("--episodes", type=int, default=2)
    ap.add_argument("--steps", type=int, default=120); ap.add_argument("--step-seconds", type=float, default=4.0)
    ap.add_argument("--fault-p", type=float, default=0.05); ap.add_argument("--out", default="results_live/live.json")
    ap.add_argument("--agents", nargs="*"); ap.add_argument("--tau", type=int, nargs=2, default=None); ap.add_argument("--eps", type=int, nargs="*", default=None, help="run only these episode indices (default 0..episodes-1)"); ap.add_argument("--merge", action="store_true", help="append to the existing --out file instead of starting a new one"); ap.add_argument("--no-calibrate", action="store_true"); ap.add_argument("--det-episodes", type=int, default=150)
    a = ap.parse_args()
    n, g = get_graph("online_boutique"); top = ServiceTopology(n, np.random.default_rng(0), graph=g)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    res = json.load(open(a.out)) if (a.merge and Path(a.out).exists()) else []
    for ts in a.train_seeds:
        agents = build_agents(a.models, ts, top, a.tag, a.det_episodes, True, a.tau)
        for name in (a.agents or list(agents)):
            for ep in (a.eps if a.eps is not None else range(a.episodes)):
                be = FakeBackend(ep) if a.backend == "fake" else KubeBackend()
                if hasattr(be, "calibrate"): be.calibrate = not a.no_calibrate
                try:
                    be.baseline(); m = run_episode(agents[name](), top, be, schedule(ep, a.steps, a.fault_p), a.steps, a.step_seconds if a.backend == "kube" else 0.0)
                except Exception as e:   # an overnight run must survive a transient kubectl failure: log it and move on (the episode is simply missing)
                    print(f"EPISODE FAILED agent={name} seed={ts} ep={ep}: {e!r}", flush=True); be.cleanup(); time.sleep(30); continue
                finally: be.cleanup()
                m.update(agent=name, train_seed=ts, episode=ep); res.append(m); print(json.dumps(m)); sys.stdout.flush()
                json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)

if __name__ == "__main__": main()
