"""Lowest eigenvalue of my K_e for label choices. k13.py name part/parts ups(comma)   -> out_<name>_<part>.txt, one line per label choice"""
import sys, time, numpy as np, scipy.linalg as sl
from own import *
name = sys.argv[1]; k, m = map(int, sys.argv[2].split('/')); ups = [int(x) for x in sys.argv[3].split(',')]; ct = Cert(name); P = patterns(ct.n); t0 = time.time()
out = open('out_%s_%d_of_%d.txt' % (name, k, m), 'w'); out.write('# %d patterns in all, target %s, sectors %s\n' % (len(P), ct.target, ups)); worst = 9
for i, l in enumerate(P):
    if i % m != k: continue
    ev = []
    for up in ups:
        B = K(ct, up, l); assert abs(B - B.T).max() < 1e-12; ev.append(sl.eigh(B, eigvals_only=True, subset_by_index=[0, 0])[0] if len(B) > 1 else B[0, 0])
    worst = min(worst, min(ev)); out.write('%d %s %s\n' % (i, ''.join(map(str, l)), ' '.join('%.10f' % x for x in ev))); out.flush()
out.write('# done %d\n' % len(P[k::m])); print(name, 'part', k, m, 'patterns', len(P[k::m]), 'of', len(P), 'lowest eigenvalue %.10f' % worst, 'target', ct.target, 'margin %.2e' % (worst - ct.target), '%.0f s' % (time.time() - t0))
