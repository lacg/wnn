"""CTRL-97 scorer: one (controller x read) on the 35 TEST units x 100 eps. REPORT-ONLY, CPU, no src edits.

  score97.py allin <k>          THE all-in at 10 s  -> ctrl83/allin.py score <k> (ctrl83/data/<k>__all__10s.json,
                                what scripts/ctrl_seed_table.py --experiment all-in reads)
  score97.py nom <k>            in-range reference  -> ctrl83/score_cell.py <k> nom ctrl83/data/<k>__nom.npz (2 s, G4)
  score97.py curve <k> <ms>     latency curve cell allat<ms> (common97: all-in, latency FIXED at ms) at 10 s
                                -> ctrl97/data/curve/<k>__allat<ms>__10s.{npz,json}

k = a cells.py id (l2bnmi_sN, l2bnmiz_sN, pid, ...) | mpcofB (eq-info MPCOF, ctrl93/rowb_long.py cargo probe) |
    mlp<arm>[cap|dr]_sN (ctrl84/mlp_ids.py).
The curve reuses the all-in scorers UNCHANGED (ctrl93/long_score.py score_wnn / score_rival: G1, G2 plant identity vs
the rival, G5 T/W floor, steps reached; row B = rowb_long's fixture + probe self-check) on an in-process cell, plus G3L:
the latency level of the cell reached EVERY captured scorer call (score_cell._gate_jitter; allat0 = none sent).
"""
import json, math, os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common97 import *
import score_cell as S
import long_score as L

PY = "/Volumes/20260401-WDBlack-SN850X-2TB/wnn/venv/bin/python"
D83 = os.path.join(LOGS, "ctrl83")
H = 10.0


def _gate_latency(cell):
	"""Patch both capture classes so every scorer call is checked against the cell's latency level (G3L)."""
	for cls in (S.Capture, L.OneCall):
		orig = cls.__call__

		def checked(self, *aa, _orig=orig, **kk):
			r = _orig(self, *aa, **kk)
			S._gate_jitter(cell, S.bound(self.real, *self.calls[-1]))
			return r
		cls.__call__ = checked


def curve_base(k, ms):
	return os.path.join(CURVE, f"{k}__{lat_cell(ms)}__{H:g}s")


def floor_pct(fails, n):
	return math.floor(10000 * (1 - fails / n) + 1e-9) / 100


def curve(k, ms):
	b = curve_base(k, ms)
	if os.path.exists(b + ".json"):
		print(f"[ctrl97] {k} {lat_cell(ms)}: cached"); return
	cell = lat_cell(ms)
	t0 = time.time()
	if k == "mpcofB":
		import rowb_long as RB
		tmp = b + ".probe.json"
		sys.argv = ["rowb_long.py", cell, str(H), tmp]
		RB.main()
		r = json.load(open(tmp))
		x = r["rows"]["B"]
		s = dict(controller=k, cell=cell, latency_ms=ms, horizon_s=H, units=35, episodes=x["episodes"], fails=x["fails"],
		         stable=floor_pct(x["fails"], x["episodes"]), err=x["err"], steady=x["steady"], pos=x["pos"],
		         abi=r["abi_wheel"], gate=r["gate"] + "; probe self-check ok", wall_s=round(time.time() - t0, 1))
	else:
		_gate_latency(cell)
		if M.is_mlp(k):
			from wnn.control.mlp_payload import MlpPayload
			tag, a, steps, U = L.score_wnn(M.base_id(k), cell, H, mlp=MlpPayload.load(M.payload_path(k)))
		elif C.is_wnn(k):
			tag, a, steps, U = L.score_wnn(k, cell, H)
		else:
			tag, a, steps, U = L.score_rival(k, cell, H)
		n = int(len(U) * a.test_episodes)
		fails = int(U[:, 4].sum())
		s = dict(controller=k, cell=cell, latency_ms=ms, horizon_s=H, units=int(len(U)), episodes=n, fails=fails,
		         stable=floor_pct(fails, n), err=float(U[:, 2].mean()), steady=float(U[:, 3].mean()), pos=float(U[:, 8].mean()),
		         tag=tag, mlp_payload=M.payload_path(k) if M.is_mlp(k) else None,
		         abi=int(__import__("ram_controller").ABI_VERSION), gate="G1 G2 G5 G3L ok", wall_s=round(time.time() - t0, 1))
		np.savez(b + ".tmp.npz", units=U, meta=json.dumps(s))
		os.replace(b + ".tmp.npz", b + ".npz")
	json.dump(s, open(b + ".json.tmp", "w"), indent=1)
	os.replace(b + ".json.tmp", b + ".json")
	print(f"[ctrl97] {k:12s} {cell:7s} {H:g}s stable {s['stable']:.2f} err {s['err']:.3f} steady {s['steady']:.3f} "
	      f"pos {s['pos']:.3f} fails {s['fails']}/{s['episodes']} | {s['gate']} | {s['wall_s']}s", flush=True)


def env83():
	return {**os.environ, "PYTHONPATH": "/Users/lacg/wnn/src", "ALLIN_DATA": os.path.join(D83, "data"), "RAYON_NUM_THREADS": "1"}


def allin(k):
	p = subprocess.run(["nice", "-n", "15", PY, os.path.join(D83, "allin.py"), "score", k, "--horizon", "10"], cwd=D83, env=env83())
	sys.exit(p.returncode)


def nom(k):
	out = os.path.join(D83, "data", f"{k}__nom.npz")
	if os.path.exists(out):
		print(f"[ctrl97] {k} nom: cached"); return
	p = subprocess.run(["nice", "-n", "15", PY, os.path.join(D83, "score_cell.py"), k, "nom", out], cwd=D83, env=env83())
	sys.exit(p.returncode)


if __name__ == "__main__":
	cmd, k = sys.argv[1], sys.argv[2]
	if cmd == "allin":
		allin(k)
	elif cmd == "nom":
		nom(k)
	elif cmd == "curve":
		curve(k, int(sys.argv[3]))
	else:
		sys.exit(f"unknown command {cmd}")
