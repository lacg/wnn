"""CTRL-172: raised when a read needs a per-episode field the run record does not carry (unit_read.py)."""


class MissingEpisodeField(Exception):
	pass
