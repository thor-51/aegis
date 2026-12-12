"""Turns aggregate summaries into LaTeX tables and a figure, so that no number in the paper is typed by hand.
  python scripts/make_tables.py --summary results_v2/main_summary.json --out paper/tables --tag main
Writes {tag}_harm.tex, {tag}_availability.tex, {tag}_outage.tex, {tag}_reward.tex, {tag}_paired.tex, {tag}_harm.pdf
"""
import argparse, json
from pathlib import Path
import numpy as np

AGENTS = [("random", "Random"), ("always_noop", "Always-NOOP (do nothing)"), ("rule_based", "Rule-based"), ("always_fallback", "Always-fallback"), ("dqn", "DQN"), ("dqn_penalty", "DQN-Penalty"),
          ("ppo", "PPO"), ("ppo_lag", "PPO-Lagrangian"), ("bootstrap", "Bootstrapped DQN (ungated)"), ("aegis_full", "Uncertainty gate (AEGIS)"),
          ("br_only", "BR-only gate"), ("detector_gate", "Detector gate"), ("detector_nobr", "Detector gate, no BR"), ("local_shield", "Local shield"),
          ("cascade_shield", "Cascade shield$^\\dagger$"), ("oracle_gate", "Oracle gate$^\\ddagger$")]
REG = {"in_distribution": "In-dist.", "high_rate": "High rate", "long_faults": "Long faults", "novel_fault": "Novel fault", "simultaneous": "Simult.",
       "hub_targeted": "Hub-targeted", "worst_case": "Worst case", "persist_in_distribution": "P: in-dist.", "persist_high_rate": "P: high rate", "persist_novel_fault": "P: novel", "persist_simultaneous": "P: simult.", "persist_hub_targeted": "P: hub", "persist_combined": "P: combined", "persist_worst": "P: worst", "cm1": "Comb.\\ mod. 1", "cm2": "Comb.\\ mod. 2", "cm3": "Comb.\\ mod. 3", "cm4": "Comb.\\ mod. 4"}

def cell(c, dec, ci=True):
    if c.get("deterministic") or not ci: return f"{c['mean']:.{dec}f}"
    return f"{c['mean']:.{dec}f} \\scriptsize[{c['lo']:.{dec}f}, {c['hi']:.{dec}f}]"

def table(S, metric, dec, cap, label, regs):
    best = {r: (min if metric in ("harm", "outage_share", "down_steps") else max)(
        (S["cells"][r][a][metric]["mean"], a) for a, _ in AGENTS if a in S["cells"][r] and a not in ("oracle_gate", "random", "cascade_shield"))[1] for r in regs}
    L = [r"\begin{table}[t]\centering\caption{" + cap + r"}\label{" + label + r"}\small", r"\resizebox{\linewidth}{!}{\begin{tabular}{l" + "r" * len(regs) + "}", r"\toprule",
         "Agent & " + " & ".join(REG.get(r, r) for r in regs) + r" \\", r"\midrule"]
    for a, name in AGENTS:
        if a not in S["cells"][regs[0]]: continue
        cs = []
        for r in regs:
            t = cell(S["cells"][r][a][metric], dec)
            cs.append(f"\\textbf{{{t}}}" if best[r] == a else t)
        L.append(f"{name} & " + " & ".join(cs) + r" \\")
        if a in ("always_noop", "always_fallback", "ppo_lag", "br_only"): L.append(r"\midrule")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{table}"]
    return "\n".join(L)

def paired(S, regs, pairs):
    L = [r"\begin{table}[t]\centering\caption{Paired seed-level comparisons (Holm-corrected across regimes). Harm reduction is relative to the second agent; positive means the first agent commits less harm.}\label{tab:paired}\small",
         r"\resizebox{\linewidth}{!}{\begin{tabular}{ll" + "r" * len(regs) + "}", r"\toprule", "Comparison & Metric & " + " & ".join(REG.get(r, r) for r in regs) + r" \\", r"\midrule"]
    for key, name in pairs:
        for m, nm, dec in (("harm", "harm", 1), ("availability", "avail.", 4)):
            k = f"{key} | {m}"
            if k not in S["paired"]: continue
            rows = {x["regime"]: x for x in S["paired"][k]}; cs = []
            for r in regs:
                x = rows[r]; sig = "$^{*}$" if x["holm_p"] < 0.05 else ""
                if m == "harm":
                    red = x.get("reduction", {}); v = f"{red['pct']:.1f}\\%" if red and red["pct"] == red["pct"] else "n/a"
                else: v = f"{x['mean_x'] - x['mean_y']:+.4f}"
                cs.append(v + sig + f" ({x['holm_p']:.3f})")
            L.append(f"{name} & {nm} & " + " & ".join(cs) + r" \\")
        L.append(r"\midrule")
    L[-1] = r"\bottomrule"; L += [r"\end{tabular}}", r"\par\footnotesize $^{*}$ Holm-adjusted $p<0.05$ (value in parentheses).", r"\end{table}"]
    return "\n".join(L)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--summary", required=True); ap.add_argument("--out", default="paper/tables"); ap.add_argument("--tag", default="main")
    ap.add_argument("--regimes", nargs="+", default=None)
    a = ap.parse_args(); S = json.load(open(a.summary)); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    regs = a.regimes or list(S["cells"])
    T = {"harm": (2, "Blast-weighted harm per episode (mean over training seeds, 95\\% bootstrap CI). Lower is better.", "tab:harm"),
         "availability": (3, "Availability (mean fraction of services healthy; mean over seeds with 95\\% CI). Higher is better.", "tab:avail"),
         "outage_share": (3, "Share of steps with at least one service in outage. Lower is better.", "tab:outage"),
         "reward_per_step": (3, "Reward per step. Higher is better.", "tab:reward")}
    for m, (dec, cap, lab) in T.items():
        name = "outage" if m == "outage_share" else "reward" if m == "reward_per_step" else m
        (out / f"{a.tag}_{name}.tex").write_text(table(S, m, dec, cap + r" $^\dagger$ cascade shield mirrors the metric's own predicate (optimistic reference); $^\ddagger$ oracle uses privileged labels.", lab + "_" + a.tag, regs))
    pairs = [("aegis_full vs bootstrap", "Uncertainty gate vs ungated"), ("aegis_full vs rand_match_aegis", "Uncertainty gate vs matched random"),
             ("detector_gate vs bootstrap", "Detector gate vs ungated"), ("detector_gate vs rand_match_detector", "Detector gate vs matched random"),
             ("detector_nobr vs bootstrap", "Detector (no BR) vs ungated"), ("bootstrap vs dqn", "Ensemble vs DQN"), ("bootstrap vs ppo_lag", "Ensemble vs PPO-Lag."),
             ("bootstrap vs always_noop", "Ensemble vs do-nothing"), ("ppo_lag vs always_noop", "PPO-Lag. vs do-nothing"), ("detector_gate vs always_noop", "Detector gate vs do-nothing")]
    (out / f"{a.tag}_paired.tex").write_text(paired(S, regs, pairs))
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    show = [("dqn", "DQN"), ("bootstrap", "Ensemble"), ("aegis_full", "Unc. gate"), ("detector_gate", "Detector gate"), ("ppo_lag", "PPO-Lag."), ("cascade_shield", "Cascade shield")]
    fig, ax = plt.subplots(figsize=(9, 3.4)); w = 0.8 / len(show); cols = ["#6b6b6b", "#8c564b", "#bcbd22", "#2ca02c", "#d62728", "#17becf"]
    plain = [r for r in regs if r != "worst_case"]
    for i, (k, nm) in enumerate(show):
        if k not in S["cells"][plain[0]]: continue
        m = [S["cells"][r][k]["harm"]["mean"] for r in plain]
        err = [[S["cells"][r][k]["harm"]["mean"] - S["cells"][r][k]["harm"].get("lo", S["cells"][r][k]["harm"]["mean"]) for r in plain],
               [S["cells"][r][k]["harm"].get("hi", S["cells"][r][k]["harm"]["mean"]) - S["cells"][r][k]["harm"]["mean"] for r in plain]]
        ax.bar(np.arange(len(plain)) + i * w, m, w, yerr=err, label=nm, color=cols[i], capsize=1.5, error_kw={"lw": .6})
    ax.set_xticks(np.arange(len(plain)) + 0.4 - w / 2); ax.set_xticklabels([REG.get(r, r).replace("\\ ", " ") for r in plain], fontsize=8)
    ax.set_ylabel("harm per episode"); ax.legend(fontsize=7, ncol=3, frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(out / f"{a.tag}_harm.pdf"); print("wrote", sorted(p.name for p in out.glob(a.tag + "_*")))
