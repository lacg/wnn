"""Research file I/O (WNN-12, NO JSON — YAML ONLY).

	from wnn.io import research_yaml as ry
	ry.dump(obj, path)              # one document (.yaml, .yaml.gz)
	obj = ry.load(path)             # .yaml first, legacy .json fallback
	ry.append_record(path, rec)     # multi-document stream, '---' per record
	for rec in ry.load_records(path): ...

Hash / cache keys that used to hash a json.dumps string go through
wnn.io.canonical_key, so their bytes never change.
"""
