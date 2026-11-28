import numpy as np, glob, os
D="/Users/lacg/wnn/logs/controller/ctrl83/data"
def fx(cell):
	U={}
	for f in sorted(glob.glob(f"{D}/fixtures/{cell}/unit_*.txt")):
		d={}
		for line in open(f):
			p=line.split(); d[p[0]]=np.array([float(x) for x in p[1:]])
		U[int(d["unit_seed"][0])]=d
	return U
F=fx("all")
g=9.81;k=0.2;m0=0.0393
rows=[]
for u,d in F.items():
	a=d["dist_motor_asym"]; ms=d["s1_mass"]
	for i,m in enumerate(ms):
		W=m*g
		full=4*k*a.min()/W          # equal-thrust (full attitude incl. yaw) T/W
		tot=k*a.sum()/W              # total T/W
		red=2*k*(min(a[0],a[2])+min(a[1],a[3]))/W  # yaw-sacrificing hover T/W
		uh=W/(4*k*a.min())          # pwm^2 of weakest motor at hover (full attitude)
		rows.append((u,i,m/m0,a.min(),tot,full,red,uh))
R=np.array(rows)
print("mass factor range %.3f..%.3f  amin range %.3f..%.3f"%(R[:,2].min(),R[:,2].max(),R[:,3].min(),R[:,3].max()))
print("total T/W  min %.2f med %.2f | equal-thrust T/W min %.2f med %.2f"%(R[:,4].min(),np.median(R[:,4]),R[:,5].min(),np.median(R[:,5])))
inf_full=R[:,5]<1.0; inf_red=R[:,6]<1.0
for thr in (1.0,1.1,1.25,1.5):
	print(f"equal-thrust T/W < {thr}: {np.mean(R[:,5]<thr)*100:.1f}%   yaw-sacrifice T/W < {thr}: {np.mean(R[:,6]<thr)*100:.1f}%")
def load(n):
	z=np.load(f"{D}/{n}__all.npz"); e=z["eps"]
	st = e[:,3] if e[:,3].min()>=0 else (e[:,2]<=5.0).astype(float)
	key={(int(r[0]),int(r[1])):s for r,s in zip(e,st)}
	return np.array([key[(int(r[0]),int(r[1]))] for r in R])
bins=[(0,1.0),(1.0,1.1),(1.1,1.25),(1.25,1.5),(1.5,2.0),(2.0,9)]
names=["pid","lqi","mpcofA","wnn_s1","l2bnmw_s1"]
S={n:load(n) for n in names}
print("bin(equal-thrust T/W)  share%  " + "  ".join(f"{n}_fail%" for n in names))
for lo,hi in bins:
	msk=(R[:,5]>=lo)&(R[:,5]<hi)
	print(f"[{lo:.2f},{hi:.2f})  {msk.mean()*100:5.1f}  "+"  ".join(f"{(1-S[n][msk].mean())*100 if msk.any() else float('nan'):7.1f}" for n in names))
for n in names:
	f=1-S[n]; print(f"{n}: fails {int(f.sum())}, share of fails with eqT/W<1: {f[inf_full].sum()/f.sum()*100:.1f}%, <1.25: {f[R[:,5]<1.25].sum()/f.sum()*100:.1f}%")
# per-unit amin bins
print("amin bin fails")
for lo,hi in [(0.6,0.7),(0.7,0.8),(0.8,0.9),(0.9,1.5)]:
	msk=(R[:,3]>=lo)&(R[:,3]<hi)
	print(f"amin[{lo},{hi}) units {len(set(R[msk,0]))} " + " ".join(f"{n} {(1-S[n][msk].mean())*100:.1f}" for n in names))
np.save("/tmp/ctrl83audit/R.npy",R)
