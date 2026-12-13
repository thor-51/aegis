# Live-cluster experiment (Online Boutique on kind + Chaos Mesh)

**Status: the harness is written and its plumbing is tested against an in-memory fake backend only.
The Kubernetes backend, the Chaos Mesh manifests and the probes have not been run.** Expect to debug them.
No live-cluster result exists yet, and the paper must not claim one until you have produced it.

## What is compared
Policies trained in the simulator on the Online Boutique call graph (11 services), run against a real cluster under the same
pre-generated fault schedule for every agent: `do_nothing`, `always_fallback`, `ungated` ensemble, `detector_nobr` gate,
`cascade_shield`. Faults: CPU stress, 300 ms network delay, pod failure (Chaos Mesh), each persistent until the harness restarts the
target. Metrics per episode: availability, outage share, bad actions, blast-weighted harm, restart/migrate count, override rate.
Bad action / harm use the same predicate as the simulator, with ground truth from the harness's own fault ledger.

## Steps
1. Prerequisites: Docker (Docker Desktop memory >= 8 GB), `kind`, `kubectl`, `helm` (`brew install kind kubectl helm`).
2. From the repo's `v2/` folder with the venv active: `./live/setup_cluster.sh`  (about 10 minutes; ends with all deployments available).
3. Install the gRPC probe client into the probe pod: `./live/install_probe.sh` (the service images have no health-check binary). Then check the probes by hand (this decides whether the telemetry is usable):
   ```
   kubectl exec aegis-probe -- /tmp/grpc_health_probe -addr=cartservice:7070
   kubectl exec deploy/redis-cart -- redis-cli ping
   kubectl exec aegis-probe -- curl -s -o /dev/null -w '%{http_code}\n' http://frontend/_healthz
   kubectl top pods
   ```
   Service ports are discovered automatically with `kubectl get svc`.
4. Train simulator policies on the same graph (500k steps per seed; time it on one seed first):
   `python -m aegis_v2.train --algos bootstrap --seeds 0 1 2 --steps 500000 --workers 3 --models models_p --suite persistent --graph online_boutique --tag _ob`
5. Pilot (about 3 minutes): `python scripts/live_run.py --backend kube --agents do_nothing --train-seeds 0 --episodes 1 --steps 30`
   then `python scripts/live_aggregate.py`. Check in another terminal that `kubectl get stresschaos,networkchaos,podchaos` shows the injected faults and
   that a restart removes them.
6. Main run (about 8 hours for 3 seeds x 5 agents x 4 episodes x 120 steps x 4 s; run it overnight, laptop on power):
   `python scripts/live_run.py --backend kube --train-seeds 0 1 2 --episodes 4 --steps 120 --step-seconds 4 --out results_live/live.json`
7. `python scripts/live_aggregate.py results_live/live.json`, then send me `results_live/live.json` and the console output.

## Known limitations (state them in the paper if you report this)
- Policies are trained in the simulator and transferred; telemetry (probe latency, rolling probe failure rate, `kubectl top` CPU) is a coarse
  stand-in for the simulator's features, and `LAT_BASE_MS` / the 200 ms SLA are calibrated to a per-service baseline measured at start.
- A real restart takes tens of seconds, far longer than the simulator's 2-3 steps, so acting costs more than in simulation.
- MIGRATE is implemented as a restart (a one-node kind cluster cannot migrate); the novel partition fault is not used.
- Few episodes: report means with ranges, no significance tests.  The fault schedule is shared across agents within an episode.
- Blast radii on this graph are at most 0.3, so any gate with a BR condition would never fire; only the no-BR detector gate is run.

## Live-matched run (second attempt)

The first pilot showed that a policy trained on the default simulator never proposes restart/migrate on the cluster. This variant trains in
`--suite live`: faults as the chaos harness produces them (latency fault = ~1 s probe at once, crash = error ramp, CPU fault = CPU only),
health-probe-only SLA (no caller cascade), 1 replica at start, MIGRATE = rollout restart, restart downtime U{LO..HI-1} steps.

1. Measure restart downtime:  `python scripts/live_measure_restart.py --reps 3`  -> prints `--tau LO HI`
2. Train (about 4-5 min):  `python -m aegis_v2.train --algos bootstrap --seeds 0 1 2 --steps 500000 --workers 3 --models models_p --suite live --graph online_boutique --tag _obl --tau LO HI`
3. Cheap check (ungated + detector, 3 episodes):  `python scripts/live_run.py --backend kube --models models_p --tag _obl --tau LO HI --train-seeds 0 --episodes 3 --steps 60 --agents ungated detector_nobr --out results_live/check_obl.json` and confirm `proposed_rm > 0`.
4. Full run only if step 3 shows proposals.
