"""Tests of triangles/check.py (imported read-only) against my own K_e and against wrong inputs. t2.py name"""
import sys, io, contextlib, time, numpy as np
from fractions import Fraction
import own
sys.path.insert(0, '../../proof'); import check
name = sys.argv[1]; folder = '../../proof/cert_' + name; t0 = time.time()
c, lab, guess = check.load(folder); ct = check.Counterterm(lab, guess); mine = own.Cert(name); P = own.patterns(mine.n); rng = np.random.default_rng(5)
theirs = check.patterns(lab); conv = lambda l: (((l[0], l[1]), (l[2], l[3])), ((l[4], l[5]), (l[6], l[7])))
print(name, 'label choices: mine', len(P), 'check.py', len(theirs), 'same set', set(map(conv, P)) == set(theirs))
# 1. the integer matrices of check.py against my K_e
rows = [l.split() for f in __import__('glob').glob('out_%s_*.txt' % name) for l in open(f) if l[0] != '#']; rows.sort(key=lambda r: float(r[2])); low = [tuple(int(x) for x in r[1]) for r in rows[:6]]
sample = low + ([P[i] for i in rng.choice(len(P), 30, replace=False)] if len(P) > 40 else P); e = 0
for l in sample:
    for up in (7, 9, 12, 6):
        A = check.tree_matrix(ct, up, *conv(l)) / 3. / 2. ** check.FINE; B = own.K(mine, up, l); e = max(e, abs(A - B).max())
print('   largest difference between the matrices of check.py (as numbers) and my K_e, %d label choices incl. the six lowest, 7, 9, 12 and 6 spins up: %.1e  (%.0f s)' % (len(sample), e, time.time() - t0))
# 2. targets just above and just below my lowest eigenvalue of the worst label choice
def rejected(f):
    try:
        with contextlib.redirect_stdout(io.StringIO()): f()
    except check.Rejected as x: return str(x)
    return None
m = float(rows[0][2]); worst = conv(low[0]); old = check.patterns; check.patterns = lambda l: [worst]
for d in (+3e-9, +1e-9, -1e-9, -3e-9, -1e-8):
    tgt = Fraction(round((m + d) * 10 ** 12), 10 ** 12); print('   worst label choice %s, my lowest eigenvalue %.10f: target %+.0e from it -> %s' % (rows[0][1], m, d, rejected(lambda: check.prove(ct, tgt, (0, 1), False)) or 'accepted'))
check.patterns = old
# 3. the comparison of matrix products
n = 300; U = np.rint(rng.normal(size=(n, n)) * 2 ** 20); Pm = U @ U.T
for delta, where in ((1, 'one entry + 1'), (2 ** 23 - 15, 'one entry + (2^23 - 15)')):
    Q = Pm.copy(); Q[17, 5] += delta; print('   wrong matrix product, %s -> %s' % (where, rejected(lambda: check.compare(Q, U, U.T)) or 'NOT noticed'))
# 4. part argument outside the range
buf = io.StringIO()
with contextlib.redirect_stdout(buf): check.main(folder, (len(theirs) if len(theirs) > 1 else 1, max(len(theirs), 2)))
print('   part number outside the range ->', buf.getvalue().strip().split('\n')[-2], '|', buf.getvalue().strip().split('\n')[-1])
# 5. altered inputs: scaled coefficients, wrong sign, target a little too high
for fac in (1.001, 0.999, -1.0):
    ct2 = check.Counterterm(lab, lambda z, x, y, up, f=fac: f * guess(z, x, y, up)); check.patterns = lambda l: [worst]; r = rejected(lambda: check.prove(ct2, Fraction(c['target']), (0, 1), False)); check.patterns = old; print('   coefficients times %s -> %s' % (fac, r or 'accepted (worst label choice only)'))
print('   %.0f s' % (time.time() - t0))
