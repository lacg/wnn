import sys; sys.path.insert(0, "/Users/lacg/wnn/logs/controller/ctrl96")
from common import *
tag, a, ec0, spec, seeds, thr, genome = load(1)
print(len(thr), spec.num_features(), spec.bits_per_feature, spec.drop_features)
print(thr[:40])
from wnn.control import features as F
print([n for n in dir(F) if "NAME" in n.upper()])
