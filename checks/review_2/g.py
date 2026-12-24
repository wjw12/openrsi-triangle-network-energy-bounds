"""Graphs for the tests (own constructions). A network is a list of edges (pairs of vertices); spins = edges."""
import itertools, numpy as np
from collections import deque
def lcf(n, code, rep=None):
    code = code * (n // len(code)); return sorted({tuple(sorted((i, (i + 1) % n))) for i in range(n)} | {tuple(sorted((i, (i + code[i]) % n))) for i in range(n)})
PETERSEN = [(i, (i + 1) % 5) for i in range(5)] + [(i, i + 5) for i in range(5)] + [(5 + i, 5 + (i + 2) % 5) for i in range(5)]
NAMED = {'K4': [(i, j) for i in range(4) for j in range(i)], 'cube': [(a, a ^ (1 << k)) for a in range(8) for k in range(3) if a < a ^ (1 << k)], 'Petersen': PETERSEN, 'Heawood': lcf(14, [5, -5]), 'Moebius-Kantor': lcf(16, [5, -5]),
         'Pappus': lcf(18, [5, 7, -7, 7, -7, -5]), 'McGee': lcf(24, [12, 7, -7]), 'Tutte-Coxeter': lcf(30, [-13, -9, 7, -7, 9, 13]),
         'Tutte12': lcf(126, [17, 27, -13, -59, -35, 35, -11, 13, -53, 53, -27, 21, 57, 11, -21, -57, 59, -17])}
def adj(E):
    A = {}
    for a, b in E: A.setdefault(a, []).append(b); A.setdefault(b, []).append(a)
    return A
def girth(E):
    """shortest ring; multiple edges count as rings of length two"""
    if len(set(map(frozenset, E))) < len(E): return 2
    A = adj(E); best = 10 ** 9
    for s in A:
        d = {s: 0}; p = {s: None}; q = deque([s])
        while q:
            x = q.popleft()
            for y in A[x]:
                if y not in d: d[y] = d[x] + 1; p[y] = x; q.append(y)
                elif p[x] != y: best = min(best, d[x] + d[y] + 1)
    return best
def hyperkagome(L, which=0, info=False):
    """From the pyrochlore lattice (16 sites per cubic cell, unit 1/8 of the cell) by removing 4 sites per cell so that every tetrahedron loses exactly one site. Of the solutions the ones whose network has no planar
    kagome layers are hyperkagome. Returns the sites (coordinates mod 8L), the triangles (triples of sites) and the network: vertices = triangles, edges = sites."""
    fcc = [(0, 0, 0), (0, 4, 4), (4, 0, 4), (4, 4, 0)]; bas = [(0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 2, 0)]
    cell = [tuple((f[i] + b[i]) % 8 for i in range(3)) for f in fcc for b in bas]
    up = [frozenset(tuple((f[i] + b[i]) % 8 for i in range(3)) for b in bas) for f in fcc]; down = [frozenset(tuple((f[i] - b[i]) % 8 for i in range(3)) for b in bas) for f in fcc]
    sols = [r for r in itertools.combinations(cell, 4) if all(len(t & set(r)) == 1 for t in up + down)]
    def build(r, L):
        n = 8 * L; sites = [tuple(c[i] + 8 * s[i] for i in range(3)) for s in itertools.product(range(L), repeat=3) for c in cell if c not in r]; idx = {s: i for i, s in enumerate(sites)}; tris = []
        for s in itertools.product(range(L), repeat=3):
            for f in fcc:
                for sg in (1, -1):
                    t = [tuple((f[i] + sg * b[i] + 8 * s[i]) % n for i in range(3)) for b in bas]; t = [idx[x] for x in t if x in idx]; assert len(t) == 3; tris.append(tuple(t))
        of = {}
        for k, t in enumerate(tris):
            for x in t: of.setdefault(x, []).append(k)
        assert all(len(v) == 2 for v in of.values()) and len(of) == len(sites); return sites, tris, [tuple(of[i]) for i in range(len(sites))]
    kinds = [(girth(build(r, 3)[2]), r) for r in sols]
    if info: return kinds
    hk = [r for gth, r in kinds if gth > 6]; return build(hk[which], L)
