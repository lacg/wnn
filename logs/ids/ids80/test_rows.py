import sqlite3,json,re,statistics as st
db=sqlite3.connect("file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro",uri=True)
def row(fid):
	r=db.execute("""select t.threshold_metadata,t.logical_neurons,t.logical_cells,e.phase_type from test_summaries t join experiments e on e.id=t.experiment_id
	 where t.flow_id=? and t.genome_type='best_f1' and t.test_point='final' order by t.experiment_id desc limit 1""",(fid,)).fetchone()
	if not r: return None
	m=json.loads(r[0]); k='margin_val_cal' if 'margin_val_cal' in m else 'val_cal'
	v=m[k]; return (100*v['f1'],100*v['fpr'],100*v['acc'],r[1],r[2],r[3],k)
for f in (7591,7592,7593,7639,7640): print(f,row(f))
names=dict(db.execute("select name,id from flows where name like 'GAF-unswt-%'").fetchall())
for arm in ("CTRL","DEDUP","DEDUPNF","NOXO"):
	vals=[row(names[f"GAF-unswt-{arm}-r{s}"]) for s in range(20419,20424)]
	print(arm,[ (round(v[0],2),round(v[1],2),v[3]) for v in vals if v], "meanF1",round(st.mean(v[0] for v in vals),3),"meanFPR",round(st.mean(v[1] for v in vals),3),"neur",[v[3] for v in vals])
