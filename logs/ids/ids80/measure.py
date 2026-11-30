import sqlite3, json, collections, sys
DB="file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro"
db=sqlite3.connect(DB,uri=True)
rows=[("E",7591,"9eb675edb1324084","d78659429d05f145"),("E",7592,"22a2b5e2590bd608","c592e1fbf9a4bcf7"),("E",7593,"2cd380f5a4adf25b","717b4f47f1706433"),
      ("E500",7639,"a67a92025f8dc442","6e6f30a4b9ef3767"),("E500",7640,"b21ec0e5d6dc1549","24f2c27d6f6e86e3")]
def load(h):
	t,c=db.execute("select tiers_json,connections_json from genomes where genome_hash=? limit 1",(h,)).fetchone()
	t=json.loads(t); conns=[int(x) for x in c.split(",")] if not c.startswith("[") else json.loads(c)
	return t["bits_per_neuron"],t["neurons_per_cluster"],conns
def analyse(bits,npc,conns):
	out=[]; i=0; o=0
	for c,n in enumerate(npc):
		keys=[];sets=[];selfdup=0
		for _ in range(n):
			b=bits[i]; k=tuple(conns[o:o+b]); keys.append(k); sets.append(frozenset(k)); selfdup+= (len(set(k))<b); i+=1;o+=b
		cnt=collections.Counter(keys); scnt=collections.Counter(sets)
		dist=collections.Counter(cnt.values())
		out.append(dict(cluster=c,slots=n,distinct=len(cnt),dup_slots=n-len(cnt),distinct_sets=len(scnt),copy_dist=dict(sorted(dist.items())),max_copies=max(cnt.values()),repeated_conn_in_neuron=selfdup))
	return out
for arm,flow,ga,grid in rows:
	for stage,h in (("grid",grid),("GA",ga)):
		r=analyse(*load(h))
		tot=sum(x["slots"] for x in r); d=sum(x["distinct"] for x in r)
		print(arm,flow,stage,h,f"slots={tot} distinct={d} dup={tot-d} ({100*(tot-d)/tot:.1f}%)")
		for x in r: print("   ",x)
