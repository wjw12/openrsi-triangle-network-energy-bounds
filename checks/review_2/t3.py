"""Label choices that are not in the list 'up to symmetry': the lowest eigenvalue of my K_e must equal that of the listed representative. t3.py name count"""
import sys, itertools, numpy as np, scipy.linalg as sl
from own import *
name = sys.argv[1]; ct = Cert(name); rng = np.random.default_rng(11); n = ct.n
ref = {tuple(int(x) for x in r.split()[1]): float(r.split()[2]) for f in __import__('glob').glob('out_%s_*.txt' % name) for r in open(f) if r[0] != '#'}
allL = list(itertools.product(range(n), repeat=8)); allL = allL if len(allL) <= int(sys.argv[2]) else [allL[i] for i in rng.choice(len(allL), int(sys.argv[2]), replace=False)]; e = 0; non = 0
for l in allL:
    if canon(l) == l: continue
    non += 1; e = max(e, abs(sl.eigh(K(ct, 7, l), eigvals_only=True, subset_by_index=[0, 0])[0] - ref[canon(l)]))
print('%s: %d label choices outside the list (of %d drawn, %d in all): largest difference of the lowest eigenvalue from that of the listed representative %.1e' % (name, non, len(allL), n ** 8, e))
