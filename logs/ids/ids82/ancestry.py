import gzip,json,sqlite3,collections
db=sqlite3.connect("file:/Volumes/20260401-WDBlack-SN850X-2TB/wnn/db/wnn.db?mode=ro",uri=True)
ROOT="/Volumes/20260401-WDBlack-SN850X-2TB/wnn/"
def keys(bits,npc,conns):
	out=[];i=o=0
	for c,n in enumerate(npc):
		for _ in range(n):
			b=bits[i]; out.append((c,tuple(conns[o:o+b]))); i+=1;o+=b
	return out
def gload(h):
	t,c=db.execute("select tiers_json,connections_json from genomes where genome_hash=? limit 1",(h,)).fetchone()
	t=json.loads(t); c=json.loads(c) if c.startswith('[') else [int(x) for x in c.split(',')]
	return keys(t['bits_per_neuron'],t['neurons_per_cluster'],c)
G={7591:("9eb675edb1324084","d78659429d05f145"),7592:("22a2b5e2590bd608","c592e1fbf9a4bcf7"),7593:("2cd380f5a4adf25b","717b4f47f1706433"),7639:("a67a92025f8dc442","6e6f30a4b9ef3767"),7640:("b21ec0e5d6dc1549","24f2c27d6f6e86e3")}
for f,(ga,grid) in G.items():
	gridck=db.execute("select c.file_path from checkpoints c join experiments e on e.id=c.experiment_id where e.flow_id=? and e.phase_type='grid_search' and c.checkpoint_type='experiment_end'",(f,)).fetchone()[0]
	gack=db.execute("select c.file_path from checkpoints c join experiments e on e.id=c.experiment_id where e.flow_id=? and e.phase_type='ga_neurons' and c.checkpoint_type='experiment_end'",(f,)).fetchone()[0]
	gp=json.load(gzip.open(ROOT+gridck))['phase_result']['final_population']
	gridpool=collections.Counter()
	owners=collections.defaultdict(set)
	for j,g in enumerate(gp):
		for k in keys(g['bits_per_neuron'],g['neurons_per_cluster'],g['connections']): owners[k].add(j)
	gak=gload(ga); winner=set(gload(grid))
	d=set(gak); cnt=collections.Counter(gak)
	inw=sum(1 for k in d if k in winner); inpool=sum(1 for k in d if k in owners); fresh=len(d)-inpool
	anc=collections.Counter(min(owners[k]) for k in d if k in owners)
	slots_w=sum(v for k,v in cnt.items() if k in winner); slots_fresh=sum(v for k,v in cnt.items() if k not in owners)
	# GA final population duplicate stats
	pop=json.load(gzip.open(ROOT+gack))['phase_result']['final_population']
	dupfr=[1-len(set(keys(g['bits_per_neuron'],g['neurons_per_cluster'],g['connections'])))/sum(g['neurons_per_cluster']) for g in pop]
	allpop=set(k for g in pop for k in keys(g['bits_per_neuron'],g['neurons_per_cluster'],g['connections']))
	print(f, f"GA-best distinct={len(d)} of {len(gak)} slots | distinct from grid winner={inw} ({slots_w} slots) | from other grid genomes={inpool-inw} | fresh(random-appended)={fresh} ({slots_fresh} slots) | grid genomes contributing={len(anc)} | GA final pop: {len(pop)} genomes, dup-slot fraction mean={sum(dupfr)/len(dupfr):.3f} min={min(dupfr):.3f} max={max(dupfr):.3f}, distinct neurons in whole pop={len(allpop)}")
