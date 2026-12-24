"""Hyperkagome from coordinates: shortest ring of triangles for periodic boxes, shortest ring around the box, comparison with the construction of triangles/lattices.py."""
import itertools, sys, numpy as np, networkx as nx
from collections import deque
from g import *
kinds = hyperkagome(3, info=True); print('ways to remove one site of every tetrahedron with a cubic cell of 16 sites:', len(kinds), '; shortest rings of the resulting networks (L = 3):', sorted(k for k, _ in kinds))
def wrap_girth(sites, tris, E, L):
    """shortest ring with nonzero winding and shortest ring without, by breadth-first search in the infinite covering: vertices (triangle, winding vector). A step between triangles is a displacement of their centres, taken to the nearest image"""
    n = 8 * L; cen = [np.mean([np.array(sites[s]) for s in t], 0) for t in tris]
    # centre of a triangle across the boundary: use unwrapped positions relative to its first site
    cen = []
    for t in tris:
        p0 = np.array(sites[t[0]]); cen.append(p0 + sum(((np.array(sites[s]) - p0 + n // 2) % n) - n // 2 for s in t) / 3.)
    A = {}
    for a, b in E:
        d = cen[b] - cen[a]; w = np.rint(d / n).astype(int); A.setdefault(a, []).append((b, tuple(-w))); A.setdefault(b, []).append((a, tuple(w)))
    best_wrap = best_flat = 10 ** 9; steps = set()
    for a, b in E: d = cen[b] - cen[a]; d -= n * np.rint(d / n); steps.add(round(float(d @ d), 6))
    for s in list(A)[:len(tris) // L ** 3]:                                       # one cell is enough (translations)
        start = (s, (0, 0, 0)); d = {start: 0}; p = {start: None}; q = deque([start])
        while q:
            x = q.popleft()
            if d[x] > 7: break
            for y, w in A[x[0]]:
                z = (y, tuple(np.add(x[1], w)))
                if z not in d: d[z] = d[x] + 1; p[z] = x; q.append(z)
        for (v, w), k in d.items():
            if v == s and any(w): best_wrap = min(best_wrap, k)
    return best_wrap, steps
for L in (1, 2, 3, 4):
    sites, tris, E = hyperkagome(L); simple = len(set(map(frozenset, E))) == len(E) and all(a != b for a, b in E)
    nn = {}
    gth = girth(E); bw, steps = wrap_girth(sites, tris, E, L)
    print('L = %d: %d sites, %d triangles, simple graph %s, shortest ring %d, shortest ring around the box %s, squared step lengths between triangle centres %s (unit 1/8 cell)' % (L, len(sites), len(tris), simple, gth, bw if bw < 10 ** 9 else 'none up to length 8', sorted(steps)))
sys.path.insert(0, '../../proof'); sys.path.insert(0, '../small_networks'); import lattices
for L in (2, 3):
    sites, tris, E = hyperkagome(L); g1 = nx.Graph(E); g2 = lattices.srs(L); print('L = %d: same network as triangles/lattices.py srs(L): %s' % (L, nx.is_isomorphic(g1, g2)))
# number of sites of the trees
sites, tris, E = hyperkagome(3); A = adj(E)
def ball(roots, k):
    d = {r: 0 for r in roots}; q = deque(roots)
    while q:
        x = q.popleft()
        if d[x] < k:
            for y in A[x]:
                if y not in d: d[y] = d[x] + 1; q.append(y)
    return {i for i, e in enumerate(E) if e[0] in d or e[1] in d}
print('L = 3: sizes of T_1, T_2, T_3 of every site:', {tuple(len(ball(list(e), k)) for k in (1, 2, 3)) for e in E}, '; S_1..S_4 of every triangle:', {tuple(len(ball([v], k)) for k in (1, 2, 3, 4)) for v in A})
