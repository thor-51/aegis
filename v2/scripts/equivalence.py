"""Confidence intervals and equivalence tests for 'gate minus random control' (and other paired comparisons).

For every regime and metric the per-seed paired difference d = x - y is summarised by its mean, a 95% percentile-bootstrap
interval over seeds, and a two one-sided tests (TOST) p-value against a stated equivalence margin delta (paired t,
n-1 df; Holm-adjusted over regimes). Reading, per cell:
  equivalent       90% CI inside (-delta, +delta)  (TOST p<0.05)  -> the two are the same up to the margin
  different        95% CI excludes 0 and equivalence is not shown
  no detectable difference   neither: the data neither show a difference nor show equivalence within delta
`delta*` is the smallest margin at which equivalence would be declared (largest |bound| of the 90% CI).
Margins are arguments (defaults below) and must be justified by the authors; default rationale: availability 0.005 and
reward 0.02 are about half of the median gain of the no-BR detector gate over the ungated ensemble (0.008 and 0.04);
harm 0.25 is about half of one bad restart of an average-blast-radius service per episode.

  PYTHONPATH=. python scripts/equivalence.py --file results_v3/control_rm_gate.json \
      --pair detector_nobr rm_random_fallback --pair detector_noop rm_random_noop --out results_v3/equivalence_control.json
  PYTHONPATH=. python scripts/equivalence.py --file results_v3/review_gates.json --pair unc_nobr_rm rr_unc_nobr_rm ...
"""
import argparse, json
import numpy as np
from scipy import stats as st
from aegis_v2.stats import holm

MARG = {"harm": 0.25, "availability": 0.005, "reward_per_step": 0.02}


def analyse(res, x, y, regimes, margins, n_boot=10_000, seed=0):
    rows = {}
    for m, delta in margins.items():
        cells = []
        for reg in regimes:
            d = np.array([res[s][reg][x][m] - res[s][reg][y][m] for s in res], float); n = len(d)
            mean = d.mean(); se = d.std(ddof=1) / np.sqrt(n) if n > 1 else float("nan")
            rng = np.random.default_rng(seed); bm = d[rng.integers(0, n, size=(n_boot, n))].mean(1)
            lo95, hi95 = np.percentile(bm, [2.5, 97.5]); lo90, hi90 = np.percentile(bm, [5, 95])
            if se > 0:
                p = max(1 - st.t.cdf((mean + delta) / se, n - 1), st.t.cdf((mean - delta) / se, n - 1))
            else: p = 0.0 if abs(mean) < delta else 1.0
            cells.append({"regime": reg, "mean": float(mean), "lo95": float(lo95), "hi95": float(hi95), "lo90": float(lo90), "hi90": float(hi90),
                          "tost_p": float(p), "delta": delta, "delta_star": float(max(abs(lo90), abs(hi90)))})
        for c, h in zip(cells, holm([c["tost_p"] for c in cells])): c["tost_holm"] = h
        for c in cells:
            eq = c["tost_holm"] < 0.05 and c["lo90"] > -c["delta"] and c["hi90"] < c["delta"]
            diff = c["lo95"] > 0 or c["hi95"] < 0
            c["verdict"] = "equivalent" if eq else ("different" if diff else "no detectable difference")
        rows[m] = cells
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", required=True); ap.add_argument("--pair", nargs=2, action="append", required=True, metavar=("X", "Y"))
    ap.add_argument("--regimes", nargs="+", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--d-harm", type=float, default=MARG["harm"]); ap.add_argument("--d-avail", type=float, default=MARG["availability"])
    ap.add_argument("--d-reward", type=float, default=MARG["reward_per_step"])
    a = ap.parse_args(); res = json.load(open(a.file))["per_seed"]
    first = next(iter(res.values())); regimes = a.regimes or [k for k in first if not k.startswith("_")]
    margins = {"harm": a.d_harm, "availability": a.d_avail, "reward_per_step": a.d_reward}
    out = {}
    for x, y in a.pair:
        r = analyse(res, x, y, regimes, margins); out[f"{x} - {y}"] = r
        print(f"\n### {x} minus {y}   (n={len(res)} seeds; margins {margins})")
        for m, cells in r.items():
            print(f"  {m}")
            for c in cells:
                print(f"    {c['regime']:26s} {c['mean']:+8.4f}  95% CI [{c['lo95']:+.4f}, {c['hi95']:+.4f}]  delta*={c['delta_star']:.4f}  TOST Holm p={c['tost_holm']:.3f}  -> {c['verdict']}")
    if a.out: json.dump(out, open(a.out, "w"), indent=1)
