import json,sys
src,out=sys.argv[1],sys.argv[2]
regs=[('persist_in_distribution','In-dist.'),('persist_high_rate','High rate'),('persist_combined','Combined')]
ags=[('always_noop','Do-nothing'),('always_fallback','Always-fallback'),('bootstrap','Ensemble (ungated)'),('detector_nobr','Detector gate (no BR)')]
rows=[]
for n in ['n20','n50']:
    c=json.load(open(f'{src}/sens/{n}_summary.json'))['cells']
    for r,rl in regs:
        for i,(a,al) in enumerate(ags):
            x=c[r][a]
            rows.append((n[1:] if i==0 and r==regs[0][0] else '', rl if i==0 else '', al, x['harm']['mean'], x['availability']['mean'], x['reward_per_step']['mean']))
L=[r"\begin{table}[t]\centering\caption{Do-nothing and always-fallback beside the learned agents on larger random graphs (5 seeds, descriptive only; $N$ is the number of services).}\label{tab:fbN}\footnotesize",r"\begin{tabular}{llrrrr}\toprule",r"$N$ & Regime & Agent & Harm & Availability & Reward\\\midrule"]
for k,(a,b,c_,h,av,rw) in enumerate(rows):
    L.append(f"{a} & {b} & {c_} & {h:.2f} & {av:.3f} & {rw:.3f}\\\\")
    if (k+1)%4==0 and k<len(rows)-1: L.append(r"\addlinespace")
L+= [r"\bottomrule\end{tabular}\end{table}"]
open(out,'w').write("\n".join(L)+"\n")
