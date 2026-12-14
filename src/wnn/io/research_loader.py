"""ResearchLoader: the libyaml safe loader, reading every legacy JSON file faithfully.

JSON is a subset of YAML 1.2, but PyYAML resolves YAML 1.1, which reads three JSON number forms
as strings: an exponent without a dot or without a sign ('1e-07', '1.5e3') and Python's
non-standard 'Infinity' / '-Infinity' / 'NaN'. One extra implicit resolver restores them as
floats. Timestamps are NOT resolved: a date stays the string it was in JSON.
"""
import re

import yaml

FLOAT_TAG = "tag:yaml.org,2002:float"
TIMESTAMP_TAG = "tag:yaml.org,2002:timestamp"
JSON_FLOAT = re.compile(r"^(?:-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?[eE][-+]?[0-9]+|-?Infinity|NaN)$")
JSON_FLOAT_FIRST = list("-0123456789IN")


class ResearchLoader(yaml.CSafeLoader):
	"""CSafeLoader + the JSON float forms, minus timestamp resolution."""

	@classmethod
	def configure(cls) -> None:
		cls.add_implicit_resolver(FLOAT_TAG, JSON_FLOAT, JSON_FLOAT_FIRST)
		cls.yaml_implicit_resolvers = {
			ch: [(tag, rx) for tag, rx in rules if tag != TIMESTAMP_TAG]
			for ch, rules in cls.yaml_implicit_resolvers.items()}


ResearchLoader.configure()
