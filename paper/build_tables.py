"""Builds every table and the figure of the manuscript from the JSON result files (nothing typed by hand).
python3 build_tables.py <results_v3 dir> <legacy_summary.json> <ladder_console.txt> <out dir>"""
import json, sys, re, glob
from pathlib import Path
import numpy as np
R3, LEG, LAD, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4]); OUT.mkdir(parents=True, exist_ok=True)
S = json.load(open(R3 / "main_summary_tuned.json")); U = json.load(open(R3 / "uncertainty_analysis.json"))["summary"]
C = json.load(open(R3 / "control_rm_gate.json"))["summary"]; M = json.load(open(R3 / "matched_rate.json"))["summary"]
P = json.load(open(R3 / "ppo_lag_tuning.json")); L = json.load(open(LEG))
RG = json.load(open(R3 / "review_gates.json"))["per_seed"]; EQR = json.load(open(R3 / "review" / "equivalence_review.json")); EQC = json.load(open(R3 / "review" / "equivalence_control.json"))
REG = {"persist_in_distribution": "In-dist.", "persist_high_rate": "High rate", "persist_novel_fault": "Novel", "persist_simultaneous": "Simult.",
       "persist_hub_targeted": "Hub", "persist_combined": "Combined", "persist_worst": "Worst"}
LREG = {"in_distribution": "In-dist.", "high_rate": "High rate", "long_faults": "Long", "novel_fault": "Novel", "simultaneous": "Simult.", "hub_targeted": "Hub", "worst_case": "Worst"}
NAME = {"always_noop": "Do-nothing", "always_fallback": "Always-fallback", "dqn": "DQN", "dqn_penalty": "DQN-Penalty", "ppo": "PPO", "ppo_lag": "PPO-Lagrangian",
        "bootstrap": "Ensemble (ungated)", "aegis_full": "Uncertainty gate (with BR)", "aegis_no_graph": "Uncertainty gate (no BR)", "detector_gate": "Detector gate (with BR)", "detector_nobr": "Detector gate (no BR)",
        "cascade_shield": "Cascade shield$^{\\dagger}$", "oracle_gate": "Oracle gate$^{\\ddagger}$", "br_only": "BR-only gate"}
REFS = {"cascade_shield", "oracle_gate"}
def wr(name, txt): (OUT / name).write_text(txt)
def tab(cap, label, head, rows, cols, size="\\footnotesize", note=None):
    L_ = ["\\begin{table}[t]\\centering", f"\\caption{{{cap}}}\\label{{{label}}}", size, "\\resizebox{\\linewidth}{!}{%", "\\begin{tabular}{l" + "r" * cols + "}", "\\toprule", head + " \\\\", "\\midrule"]
    L_ += rows + ["\\bottomrule", "\\end{tabular}}"]
    if note: L_.append("\\par\\smallskip{\\footnotesize " + note + "}")
    L_.append("\\end{table}"); return "\n".join(L_)
def cell(c, dec, ci=False):
    if ci and "lo" in c and c["hi"] - c["lo"] > 1e-12: return f"{c['mean']:.{dec}f}\\,{{\\scriptsize[{c['lo']:.{dec}f}, {c['hi']:.{dec}f}]}}"
    return f"{c['mean']:.{dec}f}"
AG = ["always_noop", "always_fallback", "dqn", "dqn_penalty", "ppo", "ppo_lag", "bootstrap", "aegis_full", "aegis_no_graph", "detector_gate", "detector_nobr", "cascade_shield", "oracle_gate"]
regs = list(REG); hdr = "Agent & " + " & ".join(REG[r] for r in regs)
def metric_table(m, dec, cap, label, ci, lower):
    rows = []
    best = {r: (min if lower else max)((S["cells"][r][a][m]["mean"], a) for a in AG if a not in REFS)[1] for r in regs}
    for a in AG:
        cs = []
        for r in regs:
            t = cell(S["cells"][r][a][m], dec, ci); cs.append(f"\\textbf{{{t}}}" if best[r] == a else t)
        rows.append(f"{NAME[a]} & " + " & ".join(cs) + " \\\\")
        if a in ("always_fallback", "ppo_lag", "aegis_full" if False else "bootstrap", "detector_nobr"): rows.append("\\midrule")
    return tab(cap, label, hdr, rows, len(regs), note="Mean over 30 training seeds; best non-reference entry in bold. $^{\\dagger}$ mirrors the harm metric's own predicate (optimistic reference). $^{\\ddagger}$ uses privileged labels.")
wr("harm.tex", metric_table("harm", 2, "Blast-weighted harm per episode (mean over 30 seeds, 95\\% bootstrap interval over seeds; lower is better).", "tab:harm", True, True))
wr("avail.tex", metric_table("availability", 3, "Availability (mean fraction of services healthy; higher is better).", "tab:avail", False, False))
wr("reward.tex", metric_table("reward_per_step", 3, "Environment reward per step (higher is better).", "tab:reward", False, False))
# ---- paired tests
def sig(h): return "$^{*}$" if h < 0.05 else ""
def pr(key, kind):
    rows = {x["regime"]: x for x in S["paired"][key]}; out = []
    for r in regs:
        x = rows[r]
        if kind == "red":
            red = x.get("reduction"); v = (f"{red['pct']:.0f}\\%" if red and red["pct"] == red["pct"] else "n/a")
        else: v = f"{x['mean_x'] - x['mean_y']:+.3f}"
        out.append(f"{v}{sig(x['holm_p'])}\\,({x['holm_p']:.3f})".replace("(0.000)", "($<$.001)"))
    return out
PAIRS = [("bootstrap vs always_noop", "Ensemble vs do-nothing"), ("ppo vs always_noop", None), ("aegis_full vs bootstrap", "Uncertainty gate (with BR) vs ungated"), ("aegis_no_graph vs bootstrap", "Uncertainty gate (no BR) vs ungated"),
         ("detector_gate vs bootstrap", "Detector gate (with BR) vs ungated"), ("detector_nobr vs bootstrap", "Detector gate (no BR) vs ungated"), ("bootstrap vs dqn", "Ensemble vs DQN")]
rows = []
for key, nm in PAIRS:
    if nm is None or f"{key} | availability" not in S["paired"]: continue
    rows.append(f"\\multicolumn{{{len(regs)+1}}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    rows.append("\\quad $\\Delta$ availability & " + " & ".join(pr(f"{key} | availability", "d")) + " \\\\")
    rows.append("\\quad $\\Delta$ reward/step & " + " & ".join(pr(f"{key} | reward_per_step", "d")) + " \\\\")
    if "do-nothing" not in nm: rows.append("\\quad Harm reduction & " + " & ".join(pr(f"{key} | harm", "red")) + " \\\\")
    rows.append("\\addlinespace")
wr("paired.tex", tab("Paired comparisons over 30 seeds. $\\Delta$ is the first agent minus the second; harm reduction is relative to the second agent. Parentheses give the Holm-adjusted $p$ over the seven regimes of a seed-level paired sign-flip test; $^{*}$ marks $p<0.05$.", "tab:paired", "Comparison & " + " & ".join(REG[r] for r in regs), rows, len(regs), "\\scriptsize"))
# ---- uncertainty analysis
SC = [("u", "Uncertainty $u(s)$"), ("d_only", "Head disagreement only"), ("s_norm_only", "Q-spread only"), ("detector", "Supervised detector"), ("br", "Blast radius"), ("no_symptom_indicator", "``No symptoms'' indicator")]
ur = [f"{nm} & " + " & ".join(f"{U['bad'][r][k]['auroc']['mean']:.2f}" for r in regs) + " \\\\" for k, nm in SC]
ur.append("\\midrule Prevalence of bad proposals & " + " & ".join(f"{U['prevalence'][r]['mean']:.2f}" for r in regs) + " \\\\")
wr("uncert.tex", tab("AUROC for predicting that a proposed RESTART/MIGRATE is a bad action (ensemble's own proposals, mean over 30 seeds; 0.5 is chance).", "tab:uncert", hdr, ur, len(regs), note="Without NOOP canonicalisation the score is unchanged to three decimals in every regime."))
oreg = [r for r in regs if r != "persist_in_distribution"]
wr("ood.tex", tab("AUROC of $u(s)$ for separating states of a shifted regime from in-distribution states (30 seeds, 95\\% interval over seeds).", "tab:ood", "Regime & " + " & ".join(REG[r] for r in oreg),
   ["AUROC & " + " & ".join(f"{U['ood_auroc'][r]['mean']:.3f}\\,{{\\scriptsize[{U['ood_auroc'][r]['lo']:.3f}, {U['ood_auroc'][r]['hi']:.3f}]}}" for r in oreg) + " \\\\"], len(oreg)))
# ---- control
AGC = [("ungated", "Ensemble (ungated)"), ("detector_nobr", "Detector gate $\\to$ fallback"), ("rm_random_fallback", "RM-only random $\\to$ fallback"), ("detector_noop", "Detector gate $\\to$ NOOP"), ("rm_random_noop", "RM-only random $\\to$ NOOP")]
rows = []
for m, nm, dec in (("harm", "Harm", 2), ("availability", "Availability", 3), ("reward_per_step", "Reward per step", 3)):
    rows.append(f"\\multicolumn{{{len(regs)+1}}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for a, an in AGC: rows.append(f"\\quad {an} & " + " & ".join(f"{C['cells'][r][a][m]['mean']:.{dec}f}" for r in regs) + " \\\\")
    rows.append("\\addlinespace")
wr("control.tex", tab("Detector gate versus random gates that fire only on RESTART/MIGRATE proposals at the same realised override rate (30 seeds).", "tab:control", hdr, rows, len(regs), "\\scriptsize"))
rows = []
for key, nm in (("detector_noop vs rm_random_noop", "Detector $\\to$ NOOP vs random $\\to$ NOOP"), ("detector_nobr vs rm_random_fallback", "Detector $\\to$ fallback vs random $\\to$ fallback"), ("detector_noop vs ungated", "Detector $\\to$ NOOP vs ungated")):
    rows.append(f"\\multicolumn{{{len(regs)+1}}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for m, mn, dec in (("harm", "$\\Delta$ harm", 2), ("availability", "$\\Delta$ availability", 4), ("reward_per_step", "$\\Delta$ reward/step", 3)):
        rr = {x["regime"]: x for x in C["paired"][f"{key} | {m}"]}
        rows.append(f"\\quad {mn} & " + " & ".join((f"{rr[r]['mean_x']-rr[r]['mean_y']:+.{dec}f}{sig(rr[r]['holm_p'])}\\,({rr[r]['holm_p']:.3f})").replace("(0.000)", "($<$.001)") for r in regs) + " \\\\")
    rows.append("\\addlinespace")
wr("control_p.tex", tab("Paired differences for the controlled comparison (first minus second agent; Holm-adjusted $p$ in parentheses over seven regimes; $^{*}$: $p<0.05$).", "tab:controlp", "Comparison & " + " & ".join(REG[r] for r in regs), rows, len(regs), "\\scriptsize"))
# ---- tuned rate study, with restart/migrate-only random controls (review_gates.json)
def rgm(reg, g, m): return float(np.mean([RG[sd][reg][g][m] for sd in RG]))
rows = []
for r in regs:
    for g, gn in (("unc_tuned", "Unc. score"), ("unc_tuned_rm", "Unc. score, RM only"), ("det_tuned", "Detector score")):
        cs = []
        for m, dec in (("harm", 2), ("availability", 3), ("reward_per_step", 3)):
            cs += [f"{rgm(r, 'ungated', m):.{dec}f}", f"{rgm(r, g, m):.{dec}f}", f"{rgm(r, 'rr_' + g, m):.{dec}f}"]
        rows.append(f"{REG[r] if g == 'unc_tuned' else ''} & {gn} & " + " & ".join(cs) + " \\\\")
    rows.append("\\addlinespace")
cnt = M["chosen_rate_counts"]
wr("tuned.tex", tab("Gates whose override rate is chosen on validation seeds, against the ungated ensemble and a random gate that fires only on RESTART/MIGRATE proposals at the same share of them (30 seeds). For each metric: ungated / gate / random control. The uncertainty score is also shown restricted to RESTART/MIGRATE proposals.", "tab:tuned",
   "Regime & Gate & \\multicolumn{3}{c}{Harm} & \\multicolumn{3}{c}{Availability} & \\multicolumn{3}{c}{Reward}", rows, 10, "\\scriptsize", note="Rate chosen per seed from $\\{0, 2, 5, 10, 20\\}\\%$ of calibration steps by validation reward; counts over seeds (none/2/5/10/20\\%): uncertainty " + "/".join(str(cnt['uncertainty'][k]) for k in ("None", "0.02", "0.05", "0.1", "0.2")) + "; detector " + "/".join(str(cnt['detector'][k]) for k in ("None", "0.02", "0.05", "0.1", "0.2")) + ". The uncertainty score fires on any step (replacing the action by the fallback); the control cannot reproduce changes on non-restart steps."))
# ---- confidence intervals and equivalence
def eqrow(E, key, regime_keys):
    out = []
    for r in regime_keys:
        cs = []
        for m, dec in (("harm", 2), ("availability", 3), ("reward_per_step", 3)):
            c = [x for x in E[key][m] if x["regime"] == r][0]
            mark = "$\\equiv$" if c["verdict"] == "equivalent" else ("$^{*}$" if c["verdict"] == "different" else "")
            cs.append(f"{c['mean']:+.{dec}f}\\,{{\\tiny[{c['lo95']:+.{dec}f}, {c['hi95']:+.{dec}f}]}}{mark}")
        out.append(f"{REG[r]} & " + " & ".join(cs) + " \\\\")
    return out
def eqtab(E, items, cap, lab):
    rows = []
    for key, nm in items:
        rows.append("\\multicolumn{4}{l}{\\emph{" + nm + "}} \\\\"); rows += eqrow(E, key, regs); rows.append("\\addlinespace")
    return tab(cap, lab, "Regime & $\\Delta$ harm & $\\Delta$ availability & $\\Delta$ reward/step", rows, 3, "\\scriptsize",
        note="Mean paired difference over 30 seeds (first minus second) with 95\\% bootstrap interval over seeds; intervals are not adjusted for multiplicity. $^{*}$: the interval excludes 0. $\\equiv$: equivalent within the margin ($\\pm0.25$ harm, $\\pm0.005$ availability, $\\pm0.02$ reward; two one-sided tests, Holm-adjusted over regimes, $p<0.05$). No mark: no detectable difference, and equivalence within the margin not shown.")
wr("equiv_control.tex", eqtab(EQC, [("detector_nobr - rm_random_fallback", "Detector $\\to$ fallback minus random $\\to$ fallback"), ("detector_noop - rm_random_noop", "Detector $\\to$ NOOP minus random $\\to$ NOOP")],
   "Detector gate minus a random gate that fires only on RESTART/MIGRATE proposals at the same override rate: paired differences with confidence intervals and equivalence verdicts.", "tab:equivc"))
wr("equiv_unc.tex", eqtab(EQR, [("det_tuned - rr_det_tuned", "Detector at tuned rate minus matched RM-only random"), ("unc_nobr_rm - rr_unc_nobr_rm", "Uncertainty gate (no BR, RM only) minus matched RM-only random"),
   ("unc_tuned_rm - rr_unc_tuned_rm", "Uncertainty score at tuned rate (RM only) minus matched RM-only random")],
   "Tuned-rate detector gate and uncertainty gates minus matched restart/migrate-only random gates (same fallback): paired differences, confidence intervals and equivalence verdicts.", "tab:equivu"))
# ---- PPO-Lag tuning
def cfg(t):
    if t.startswith("(default"): return "1 / 0.05 (default)"
    m = re.match(r"_c([\d.]+)_e([\d.]+)", t); return f"{float(m.group(1)):g} / {m.group(2)}"
rows = [f"{cfg(r[0])} & {r[2]:.3f} & {r[3]:.3f} & {r[4]:.2f} & {r[5]:.3f} \\\\" for r in P["rows"]]
wr("ppolag.tex", tab("PPO-Lagrangian tuning (10 seeds, average over four regimes). The configuration is selected on validation reward only.", "tab:ppolag", "Cost limit / step size & Val. reward & Test reward & Test harm & Test avail.", rows, 4, note="Selected on validation: " + cfg(P["chosen"]) + "."))
rows = []
for m, nm, dec in (("availability", "Availability", 3), ("reward_per_step", "Reward per step", 3), ("harm", "Harm per episode", 2)):
    rows.append(f"\\multicolumn{{{len(regs)+1}}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for a_, an in (("always_noop", "Do-nothing"), ("ppo_lag_default", "PPO-Lag., default (1 / 0.05)"), ("ppo_lag", "PPO-Lag., tuned (16 / 0.02)")): rows.append(f"\\quad {an} & " + " & ".join(f"{S['cells'][r][a_][m]['mean']:.{dec}f}" for r in regs) + " \\\\")
    rows.append("\\addlinespace")
wr("ppolag30.tex", tab("PPO-Lagrangian on all 30 seeds: default configuration against the configuration chosen on validation episodes (cost limit 16, step size 0.02).", "tab:ppolag30", hdr, rows, len(regs), "\\scriptsize"))
# ---- sensitivity
SV = [("k2", "$K{=}2$ heads"), ("k4", "$K{=}4$ heads"), ("k16", "$K{=}16$ heads"), ("indep_trunk", "Independent trunks"), ("steps250k", "250k training steps"), ("n20", "$N{=}20$ services"), ("n50", "$N{=}50$ services"),
      ("crit_traffic_weighted", "Traffic-weighted criticality"), ("crit_pagerank", "PageRank criticality"), ("online_boutique", "Online Boutique graph"), ("sock_shop", "Sock Shop graph")]
SR = ["persist_in_distribution", "persist_high_rate", "persist_combined"]; rows = []
for v, vn in SV:
    s = json.load(open(R3 / "sens" / f"{v}_summary.json")); first = True
    for r in SR:
        c = s["cells"][r]; b, g, n = c["bootstrap"], c["detector_nobr"], c["always_noop"]
        red = 100 * (b["harm"]["mean"] - g["harm"]["mean"]) / b["harm"]["mean"] if b["harm"]["mean"] > 1e-9 else float("nan")
        rows.append(f"{vn if first else ''} & {REG[r]} & {b['harm']['mean']:.2f} & {g['harm']['mean']:.2f} & {red:+.0f}\\% & {b['availability']['mean']-n['availability']['mean']:+.3f} & {g['availability']['mean']-b['availability']['mean']:+.4f} & {g['reward_per_step']['mean']-b['reward_per_step']['mean']:+.3f} \\\\"); first = False
    rows.append("\\addlinespace")
wr("sens.tex", tab("Sensitivity of the detector-gate (no BR) effect (5 seeds per variant, descriptive only: no inference is drawn from 5 seeds). Availability gaps are ensemble minus do-nothing and gated minus ungated.", "tab:sens",
   "Variant & Regime & Harm ens. & Harm gate & Reduction & Avail. ens.$-$noop & Avail. gate$-$ens. & Reward gate$-$ens.", rows, 7, "\\scriptsize"))
# ---- legacy
LA = ["always_noop", "dqn", "ppo", "ppo_lag", "bootstrap", "aegis_full", "detector_nobr", "oracle_gate"]; lr = list(LREG); rows = []
for m, nm, dec in (("availability", "Availability", 3), ("reward_per_step", "Reward per step", 3)):
    rows.append(f"\\multicolumn{{{len(lr)+1}}}{{l}}{{\\emph{{{nm}}}}} \\\\")
    for a in LA: rows.append(f"\\quad {NAME.get(a, a)} & " + " & ".join(f"{L['cells'][r][a][m]['mean']:.{dec}f}" for r in lr) + " \\\\")
    rows.append("\\addlinespace")
wr("legacy.tex", tab("Self-expiring faults (legacy suite, 30 seeds): a do-nothing agent matches or beats every learned agent.", "tab:legacy", "Agent & " + " & ".join(LREG[r] for r in lr), rows, len(lr), "\\scriptsize"))
# ladder from console text
txt = open(LAD).read(); lad = {}
for blk in re.finditer(r"^(cm\d)\s+\((.*?)\)\n  agent.*?\n((?:  \w+.*\n)+)", txt, re.M):
    rr = {}
    for ln in blk.group(3).splitlines():
        p = ln.split(); rr[p[0]] = [float(x) for x in p[1:]]
    lad[blk.group(1)] = (blk.group(2), rr)
rows = []
for k, (par, rr) in lad.items():
    best = max((v[3], a) for a, v in rr.items() if a not in ("always_noop", "cascade_shield", "always_fallback")); n = rr["always_noop"]
    rows.append(f"{k} & {par.replace('_','\\_').replace('=',' = ')} & {n[1]:.3f} & {n[3]:.3f} & {NAME.get(best[1], best[1])} & {rr[best[1]][1]:.3f} & {best[0]:.3f} \\\\")
wr("ladder.tex", tab("Stress ladder on the legacy simulator (10 training seeds): at no rung does any learned agent beat do-nothing on reward. Best learned is the learned agent (DQN, PPO, PPO-Lagrangian or ungated ensemble) with the highest reward; the cascade shield and the always-fallback agent are not learned agents and are excluded.", "tab:ladder", "Rung & Fault parameters & Noop avail. & Noop reward & Best learned & Avail. & Reward", rows, 6, "\\scriptsize"))
json.dump({k: v[1] for k, v in lad.items()}, open(OUT / "ladder.json", "w"))
# ---- figure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "font.family": "serif"})
fig, ax = plt.subplots(1, 2, figsize=(9.2, 3.1)); show = [("bootstrap", "Ensemble", "#6b6b6b"), ("aegis_full", "Uncertainty gate", "#b8860b"), ("detector_nobr", "Detector gate (no BR)", "#2a7f4f"), ("ppo", "PPO", "#8c564b"), ("ppo_lag", "PPO-Lagrangian", "#b22222")]
w = 0.8 / len(show); x = np.arange(len(regs))
for i, (k, nm, col) in enumerate(show):
    h = [S["cells"][r][k]["harm"] for r in regs]
    ax[0].bar(x + i * w, [c["mean"] for c in h], w, yerr=[[c["mean"] - c["lo"] for c in h], [c["hi"] - c["mean"] for c in h]], color=col, label=nm, capsize=1.2, error_kw={"lw": 0.6})
    d = [S["cells"][r][k]["availability"]["mean"] - S["cells"][r]["always_noop"]["availability"]["mean"] for r in regs]
    ax[1].bar(x + i * w, d, w, color=col)
for a_, t in zip(ax, ("Harm per episode (lower is better)", "Availability minus do-nothing (higher is better)")):
    a_.set_xticks(x + 0.4 - w / 2); a_.set_xticklabels([REG[r] for r in regs], rotation=20); a_.set_title(t, fontsize=8.5); a_.spines[["top", "right"]].set_visible(False)
ax[1].axhline(0, color="k", lw=0.6); ax[0].legend(fontsize=6.5, frameon=False, ncol=1)
fig.tight_layout(); fig.savefig(OUT / "fig_main.pdf"); fig.savefig(OUT / "fig_main.png", dpi=170); print("ok", sorted(p.name for p in OUT.iterdir()))
