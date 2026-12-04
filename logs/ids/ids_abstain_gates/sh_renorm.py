from common import *
D = Data()
for v in ("C_renorm", "C2_0.1_renorm", "C2_0.25_renorm"):
	o = [split_half(D, np.load(f"{OUT}/m_base_E{f}.npy").astype(float), {"p": np.load(f"{OUT}/m_C_E{f}_{v}.npy").astype(float)}, seed=i) for i, f in enumerate(E_FLOWS)]
	print(v, "split-half tau only", round(np.mean([x[0] for x in o]), 3), "share>0", round(np.mean([x[1] for x in o]), 2), flush=True)
