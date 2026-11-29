import numpy as np
D="/Users/lacg/wnn/logs/controller/ctrl83/data"
R=np.load("/tmp/ctrl83audit/R.npy")
def st(n,c):
	e=np.load(f"{D}/{n}__{c}.npz")["eps"]; key={(int(r[0]),int(r[1])):r[3] for r in e}
	return np.array([key[(int(r[0]),int(r[1]))] for r in R])
for n in ("mpcofA","pid","lqi"):
	a69=st(n,"all_a69"); a70=st(n,"all")
	for lo,hi in [(0,1.25),(1.25,2),(2,9)]:
		m=(R[:,5]>=lo)&(R[:,5]<hi)
		print(n,f"TW[{lo},{hi})", "fail a69 %.1f  a70 %.1f"%(100*(1-a69[m].mean()),100*(1-a70[m].mean())))
# per unit spread
import glob
rat=[]
for f in glob.glob(f"{D}/fixtures/all/unit_*.txt"):
	d={l.split()[0]:np.array([float(x) for x in l.split()[1:]]) for l in open(f)}
	a=d["dist_motor_asym"]; rat.append(a.max()/a.min())
rat=np.array(rat); print("all: per-unit max/min motor ratio median %.2f max %.2f; nominal-equiv (1+0.2u): "%(np.median(rat),rat.max()))
# nominal equal-thrust T/W floor
print("nominal worst eqT/W = %.2f"%(4*0.2*0.8/(1.15*0.0393*9.81)))
print("eps with eqT/W < nominal worst: %.1f%%"%(100*np.mean(R[:,5]<4*0.2*0.8/(1.15*0.0393*9.81))))
