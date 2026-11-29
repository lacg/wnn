import numpy as np
D="/Users/lacg/wnn/logs/controller/ctrl83/data"
R=np.load("/tmp/ctrl83audit/R.npy")
import glob
asym={}
for f in glob.glob(f"{D}/fixtures/all/unit_*.txt"):
	d={l.split()[0]:np.array([float(x) for x in l.split()[1:]]) for l in open(f)}
	a=d["dist_motor_asym"]; u=(a/1.04-1)/0.38461538
	asym[int(d["unit_seed"][0])]=(1+0.2*u, d["s1_mass"]/0.0393)
for n in ("pid","lqi","mpcofA"):
	z=np.load(f"{D}/{n}__nom.npz"); e=z["eps"]
	errs=e[:,2]; st=e[:,3]
	f=st==0
	print(n,"nom fails",int(f.sum()),"fail err pct 5-8:",np.mean((errs[f]>5)&(errs[f]<=8))*100 if f.any() else 0, ">8:",np.mean(errs[f]>8)*100 if f.any() else 0, "median fail err %.2f"%(np.median(errs[f]) if f.any() else 0))
	# per unit
	pu={}
	for r in e: pu.setdefault(int(r[0]),[]).append(r[3])
	sp=[];fr=[];mn=[]
	for u,v in pu.items():
		a=asym[u][0]; sp.append(a.max()-a.min()); mn.append(a.min()); fr.append(1-np.mean(v))
	sp,fr,mn=map(np.array,(sp,fr,mn))
	o=np.argsort(sp)
	print("  corr(fail rate, asym spread) %.2f ; units with >0 fails %d/35; fail rate top-8-spread units %.1f%% vs bottom-8 %.1f%%"%(np.corrcoef(sp,fr)[0,1],(fr>0).sum(),fr[o[-8:]].mean()*100,fr[o[:8]].mean()*100))
for n in ("pid","mpcofA","lqi"):
	z=np.load(f"{D}/{n}__all.npz"); e=z["eps"]; f=e[:,3]==0; errs=e[:,2]
	print(n,"all fails",int(f.sum()),"err 5-8: %.0f%% ; >8: %.0f%%; >30 %.0f%%"%(np.mean((errs[f]>5)&(errs[f]<=8))*100,np.mean(errs[f]>8)*100,np.mean(errs[f]>30)*100))
# pid fails at T/W>2 in all: by mass factor
z=np.load(f"{D}/pid__all.npz");e=z["eps"]
key={(int(r[0]),int(r[1])):r for r in e}
st=np.array([key[(int(r[0]),int(r[1]))][3] for r in R])
for lo,hi in [(0.6,0.8),(0.8,1.0),(1.0,1.2),(1.2,1.4)]:
	m=(R[:,2]>=lo)&(R[:,2]<hi)&(R[:,5]>=2.0)
	print(f"pid TW>2 massf[{lo},{hi}) n={m.sum()} fail {100*(1-st[m].mean()):.1f}%")
