import json,collections,statistics as st
R=[json.loads(l) for l in open('/tmp/ids80/cv_results.jsonl')]
by=collections.defaultdict(list)
for r in R: by[(r['flow'],r['variant'])].append(r)
asis={f:v[0] for (f,k),v in by.items() if k=='a_asis'}
print(f"{'flow':5} {'variant':18} n | {'neurons':>9} {'distinct':>9} | {'F1':>14} {'dF1 pp':>7} | {'FPR %':>13} {'dFPR':>7} | {'acc %':>8} | {'CE':>8}")
for (f,k),v in sorted(by.items()):
	F=[100*x['f1'] for x in v]; P=[100*x['fpr'] for x in v]; A=[100*x['acc'] for x in v]; C=[x['ce'] for x in v]
	sd=lambda a: st.stdev(a) if len(a)>1 else 0
	a=asis[f]
	print(f"{f:5} {k:18} {len(v)} | {sum(v[0]['neurons']):9} {sum(v[0]['distinct']):9} | {st.mean(F):7.3f}±{sd(F):5.3f} {st.mean(F)-100*a['f1']:+7.3f} | {st.mean(P):6.4f}±{sd(P):5.4f} {st.mean(P)-100*a['fpr']:+7.4f} | {st.mean(A):8.4f} | {st.mean(C):8.5f}")
