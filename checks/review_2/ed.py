"""Exact lowest energies (Lanczos, S^z = 0 or 1/2) of small networks: closed, open (Theorem 2) and with missing sites (Theorem 3), against the bounds. Own code.
A network is a list of edges; an edge with a vertex of degree one is a boundary spin. ed.py group"""
import sys, itertools, time, numpy as np, networkx as nx
from scipy.sparse.linalg import LinearOperator, eigsh
from g import *
C = {5: 0.4573, 6: 0.45101, 7: 0.44895, 8: 0.44895, 9: 0.4472}
def energy(E, removed=()):
    keep = [i for i in range(len(E)) if i not in removed]; n = len(keep); pos = {e: k for k, e in enumerate(keep)}
    B = [(pos[i], pos[j]) for i in keep for j in keep if i < j and set(E[i]) & set(E[j])]
    assert all(len(set(E[i]) & set(E[j])) <= 1 for i in keep for j in keep if i < j)
    s = np.arange(2 ** n, dtype=np.int32); c = np.zeros(2 ** n, np.int8)
    for i in range(n): c += ((s >> i) & 1).astype(np.int8)
    s = s[c == n // 2]; del c; T = []
    for i, j in B: d = ((s >> i) ^ (s >> j)) & 1; T.append(np.searchsorted(s, s ^ (d * ((1 << i) | (1 << j)))).astype(np.int32))
    def f(x):
        y = -len(B) / 4 * x
        for t in T: y += x[t] / 2
        return y
    return eigsh(LinearOperator((len(s),) * 2, matvec=f, dtype=float), k=1, which='SA', tol=1e-10)[0][0], n, len(B)
def report(name, E, removed=()):
    t = time.time(); g = girth(E); deg = {}
    for a, b in E: deg[a] = deg.get(a, 0) + 1; deg[b] = deg.get(b, 0) + 1
    assert set(deg.values()) <= {1, 3}; nb = sum(1 for a, b in E if deg[a] == 1 or deg[b] == 1); e, n, b = energy(E, removed); N = len(E)
    gb = min(g, 9); bound = -C[gb] if gb >= 5 else None
    txt = '%-46s spins %2d, boundary spins %2d, removed %d, shortest ring %s: E = %.6f, E/N = %.6f' % (name, N, nb, len(removed), g if g < 10 ** 9 else 'none', e, e / N)
    if removed: txt += ', per remaining spin %.6f' % (e / n)
    if bound: txt += ', bound %.5f %s' % (bound, 'obeyed, distance %.4f' % (e / N - bound) if e / N >= bound else 'VIOLATED') + ('' if not removed else '; per remaining spin %s' % ('obeyed' if e / n >= bound else 'violated (allowed by Theorem 3)'))
    print(txt + '  (%.0f s)' % (time.time() - t), flush=True)
def cubic(n, gmin, tries=4000):
    out = []
    for seed in range(tries):
        g = nx.random_regular_graph(3, n, seed=seed)
        if nx.is_connected(g) and nx.girth(g) >= gmin and not any(nx.is_isomorphic(g, h) for h in out): out.append(g)
    return [sorted(tuple(sorted(e)) for e in g.edges()) for g in out]
def opened(E, W):
    """the part of the network at the vertex set W: all edges with an end in W; ends outside W become separate free ends"""
    out = []
    for k, (a, b) in enumerate(E):
        if a in W and b in W: out.append((a, b))
        elif a in W: out.append((a, ('free', k)))
        elif b in W: out.append((b, ('free', k)))
    return out
def best_part(E, nmax, start=0):
    """greedy vertex set with many inner edges and at most nmax spins"""
    A = adj(E); W = {start}
    while True:
        cand = [(len(opened(E, W | {v})), v) for w in W for v in A[w] if v not in W]
        if not cand or min(cand)[0] > nmax: return W
        W = W | {min(cand)[1]}
def ring(m): return [(i, (i + 1) % m) for i in range(m)] + [(i, ('free', i)) for i in range(m)]
def tree(depth, root_edge=False):
    E = []; cnt = itertools.count(1); front = [(0, 3)] if not root_edge else []
    if root_edge: a, b = 0, next(cnt); E.append((a, b)); front = [(a, 2), (b, 2)]
    for d in range(depth + 1):
        new = []
        for v, k in front:
            for _ in range(k): w = next(cnt) if d < depth else ('free', next(cnt)); E.append((v, w)); new.append((w, 2))
        front = new
    return E
grp = sys.argv[1]
if grp == 'closed5':
    report('Petersen', NAMED['Petersen']); report('Heawood', NAMED['Heawood'])
    for n in (12, 14):
        for k, E in enumerate(cubic(n, 5)): report('%d triangles, no ring below five, number %d' % (n, k), E)
if grp == 'closed24': report('Moebius-Kantor', NAMED['Moebius-Kantor'])
if grp == 'short':
    for nm in ('K4', 'cube'): report(nm, NAMED[nm])
if grp == 'open':
    report('one triangle', tree(0)); report('tree S_1 (4 triangles)', tree(1)); report('tree T_1 (6 triangles)', tree(1, True)); report('tree S_2 (10 triangles)', tree(2))
    for m in (5, 7, 9, 10, 11): report('one ring of %d triangles with its outer spins' % m, ring(m))
    for nm, nmax in (('Petersen', 15), ('Heawood', 20), ('McGee', 20), ('McGee', 22), ('Tutte-Coxeter', 22), ('Tutte12', 22)):
        E = NAMED[nm]; W = best_part(E, nmax); report('part of %s with %d triangles' % (nm, len(W)), opened(E, W))
    E = NAMED['Petersen']; report('Petersen without one triangle (3 free ends)', opened(E, set(range(1, 10)))); E = NAMED['Heawood']; report('Heawood without one triangle (3 free ends)', opened(E, set(range(1, 14))))
if grp == 'missing':
    rng = np.random.default_rng(0)
    for nm in ('Petersen', 'Heawood'):
        E = NAMED[nm]
        for k in (1, 2, 3, 4):
            best = min((energy(E, tuple(r))[0], tuple(r)) for r in ([rng.choice(len(E), k, replace=False) for _ in range(12 if len(E) > 15 else 40)])); report('%s without %d spins (lowest of random choices)' % (nm, k), E, tuple(int(x) for x in best[1]))
    for m in (9, 10, 12): report('ring of %d triangles without its %d outer spins' % (m, m), ring(m), tuple(range(m, 2 * m)))
    E = NAMED['McGee']; W = best_part(E, 22); O = opened(E, W); bd = tuple(i for i, (a, b) in enumerate(O) if isinstance(b, tuple)); report('part of McGee without its boundary spins', O, bd)
