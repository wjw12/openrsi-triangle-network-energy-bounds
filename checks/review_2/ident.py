"""Operator identities on the true spins of real networks, between random complex product states (no state vector is stored).
For product states phi, psi and an operator A on a set S of spins, <phi|A|psi> / <phi|psi> = <phi_S|A|psi_S> / prod_{i in S} <phi_i|psi_i>. All numbers below are such ratios.
ident.py cert graph [number of vertices tested | all] [seed]"""
import sys, itertools, time, numpy as np
from own import *
from g import *
name, gname = sys.argv[1], sys.argv[2]; nv = sys.argv[3] if len(sys.argv) > 3 else 'all'; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ct = Cert(name); n = ct.n; E = hyperkagome(int(gname[2:]))[2] if gname.startswith('hk') else NAMED[gname]; N = len(E); rng = np.random.default_rng(seed); t0 = time.time()
at = {}
for i, (a, b) in enumerate(E): at.setdefault(a, []).append(i); at.setdefault(b, []).append(i)
assert all(len(x) == 3 for x in at.values())
phi = rng.normal(size=(N, 2)) + 1j * rng.normal(size=(N, 2)); psi = rng.normal(size=(N, 2)) + 1j * rng.normal(size=(N, 2)); o = (phi.conj() * psi).sum(1)
def far(c, u): a, b = E[c]; return b if a == u else a
def behind(c, u):
    """the pair behind the site c when c is reached from the vertex u, in random order, and the vertex of that pair"""
    w = far(c, u); p = [x for x in at[w] if x != c]; rng.shuffle(p); return p, w
def xr(i, j): return (phi[i].conj() @ psi[j]) * (phi[j].conj() @ psi[i]) / (o[i] * o[j])              # exchange
def pr(t, i, j): return (1 + (1 if t else -1) * xr(i, j)) / 2                                          # projector on pair spin t
def ss(i, j): return xr(i, j) / 2 - .25
def weights(c, u, used):
    """ratio of the projector on each label of the site c reached from u; `used` collects the spins involved"""
    if n == 1: return np.ones(1)
    (d, d2), w = behind(c, u); used += [d, d2]
    if n == 2: return np.array([pr(ct.pair[k], d, d2) for k in range(2)])
    (e1, e2), _ = behind(d, w); (f1, f2), _ = behind(d2, w); used += [e1, e2, f1, f2]; out = np.zeros(n, complex)
    for t, p, q in itertools.product((0, 1), repeat=3): out[ct.above[t][p][q]] += pr(t, d, d2) * pr(p, e1, e2) * pr(q, f1, f2)
    return out
def kron(v, sites):
    x = np.ones(1, complex)
    for s in sites: x = np.kron(x, v[s])
    return x
def Yratio(v, e):
    """<Y(v;e)>, with the two other sites of v and the sites of every pair in random order"""
    a = [x for x in at[v] if x != e]; rng.shuffle(a); arms = [e] + a; star = []; W = []; used = []
    for s in arms:
        (c, c2), w = behind(s, v); star += [s, c, c2]; W += [weights(c, w, used), weights(c2, w, used)]
    assert len(set(star + used)) == {1: 9, 2: 21, 4: 45}[n], 'the sites of the tree are not distinct'
    bra = kron(phi, star).conj(); ket = kron(psi, star); norm = np.prod(o[star]); tot = 0
    for l in itertools.product(range(n), repeat=6):
        w = np.prod([W[k][l[k]] for k in range(6)]); tot += w * (bra @ ct.Yop(l[0:2], l[2:4], l[4:6]) @ ket)
    return tot / norm
V = sorted(at); V = V if nv == 'all' else [V[i] for i in rng.choice(len(V), int(nv), replace=False)]
worst = 0; size = 0; sumY = 0
for v in V:
    y = [Yratio(v, e) for e in at[v]]; worst = max(worst, abs(sum(y))); size = max(size, max(map(abs, y))); sumY += sum(y)
print('%s on %s (%d spins, shortest ring %d): Y(v;e) + Y(v;a1) + Y(v;a2) at %d vertices: largest |sum| %.1e, largest single term %.1e' % (name, gname, N, girth(E), len(V), worst, size), end='')
if nv == 'all':
    H = sum(ss(i, j) for v in at for i, j in itertools.combinations(at[v], 2)); Ksum = sum(sum(ss(i, j) for v in E[e] for i, j in itertools.combinations(at[v], 2)) / 3 for e in range(N)) + sumY
    print('; sum_e K_e = %.12f%+.12fi, H = %.12f%+.12fi, difference %.1e' % (Ksum.real, Ksum.imag, H.real, H.imag, abs(Ksum - H)), end='')
print('  (%.0f s)' % (time.time() - t0))
