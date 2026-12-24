"""(1) Counting lemma on random graphs. (2) Construction of section 7: copies of an open network indexed by a finite group, free ends number i of a, a z_i, a z_i^2 joined; shortest ring of the result against the shortest
product of z_i^(+-1) with cyclically different neighbouring indices that equals 1."""
import itertools, numpy as np, networkx as nx
from collections import deque
from g import *
# ---------------------------------------------------------------- (1)
def tree_size(E, roots, k):
    A = adj(E); d = {r: 0 for r in roots}; q = deque(roots)
    while q:
        x = q.popleft()
        if d[x] < k:
            for y in A[x]:
                if y not in d: d[y] = d[x] + 1; q.append(y)
    return sum(1 for a, b in E if a in d or b in d)
count = {}; graphs = [(nm, E) for nm, E in NAMED.items()] + [('random', sorted(nx.random_regular_graph(3, int(n), seed=i).edges())) for i, n in enumerate(np.random.default_rng(3).choice([8, 12, 16, 24, 36, 50, 80], 300))] + [('hk%d' % L, hyperkagome(L)[2]) for L in (2, 3)]
for nm, E in graphs:
    r = girth(E); count[r] = count.get(r, 0) + 1; V = sorted(adj(E))
    for k in (1, 2, 3):
        assert all(tree_size(E, [v], k) == 3 * (2 ** (k + 1) - 1) for v in V) == (r >= 2 * k + 2), (nm, k); assert all(tree_size(E, list(e), k) == 2 ** (k + 3) - 3 for e in E) == (r >= 2 * k + 3), (nm, k)
print('counting lemma, both parts, k = 1, 2, 3: holds on %d graphs; shortest rings %s' % (len(graphs), dict(sorted(count.items()))))
# ---------------------------------------------------------------- (2)
def mul(p, q): return tuple(p[i] for i in q)                                  # first q, then p
def inv(p):
    r = [0] * len(p)
    for i, x in enumerate(p): r[x] = i
    return tuple(r)
def closure(gens, limit=30000):
    e = tuple(range(len(gens[0]))); S = {e}; q = deque([e])
    while q:
        x = q.popleft()
        for g_ in gens:
            y = mul(x, g_)
            if y not in S:
                S.add(y); q.append(y)
                if len(S) > limit: return None
    return S
def shortest_word(z, mmax=6):
    """smallest m such that a product of m factors z_i^(+-1), neighbouring indices different (also last and first if m > 1), equals 1"""
    e = tuple(range(len(z[0]))); f = [(i, s, z[i] if s > 0 else inv(z[i])) for i in range(len(z)) for s in (1, -1)]
    for m in range(1, mmax + 1):
        for w in itertools.product(f, repeat=m):
            if any(w[k][0] == w[k + 1][0] for k in range(m - 1)) or (m > 1 and w[0][0] == w[-1][0]): continue
            p = e
            for _, _, x in w: p = mul(p, x)
            if p == e: return m
    return mmax + 1
def glue(E, z, F):
    """E: open network, free ends are vertices ('free', i), i = 0..s-1"""
    out = []
    for a in F:
        for u, v in E:
            if isinstance(v, tuple) and v[0] == 'free':
                i = v[1]; orbit = frozenset([a, mul(a, z[i]), mul(a, mul(z[i], z[i]))]); assert len(orbit) == 3; out.append(((a, u), ('new', i, orbit)))
            else: out.append(((a, u), (a, v)))
    A = adj(out); assert all(len(set(x)) == 3 for x in A.values()), 'not three different neighbours'; return out
def girth_from(E, starts):
    """shortest ring through one of the start vertices (the group moves every vertex to one of them)"""
    A = adj(E); best = 10 ** 9
    for s in starts:
        d = {s: 0}; p = {s: None}; q = deque([s])
        while q:
            x = q.popleft()
            if 2 * d[x] > best: break
            for y in A[x]:
                if y not in d: d[y] = d[x] + 1; p[y] = x; q.append(y)
                elif p[x] != y: best = min(best, d[x] + d[y] + 1)
    return best
def cyc3(n, cycles):
    p = list(range(n))
    for a, b, c in cycles: p[a], p[b], p[c] = b, c, a
    return tuple(p)
tri = [(0, ('free', i)) for i in range(3)]; ring5 = [(i, (i + 1) % 5) for i in range(5)] + [(i, ('free', i)) for i in range(5)]
path = [(0, 1), (0, ('free', 0)), (0, ('free', 1)), (1, ('free', 2)), (1, ('free', 3))]
rng = np.random.default_rng(2); cases = [('Z3^3', [cyc3(9, [(0, 1, 2)]), cyc3(9, [(3, 4, 5)]), cyc3(9, [(6, 7, 8)])], tri), ('Z3^5', [cyc3(15, [(3 * i, 3 * i + 1, 3 * i + 2)]) for i in range(5)], ring5), ('Z3^4', [cyc3(12, [(3 * i, 3 * i + 1, 3 * i + 2)]) for i in range(4)], path)]
tries = 0
while len(cases) < 9 and tries < 400:
    tries += 1; n = int(rng.choice([6, 7, 8])); z = []
    for _ in range(3): p = rng.permutation(n); z.append(cyc3(n, [tuple(p[3 * j:3 * j + 3]) for j in range(int(rng.integers(1, n // 3 + 1)))]))
    F = closure(z, 21000)
    if F is None or len(F) < 100: continue
    m = shortest_word(z)
    if m >= 3 and not any(c[0] == 'S%d, order %d, word %d' % (n, len(F), m) for c in cases): cases.append(('S%d, order %d, word %d' % (n, len(F), m), z, tri))
for nm, z, E in cases:
    F = closure(z); m = shortest_word(z[:max(v[1] for u, v in E if isinstance(v, tuple)) + 1]); G2 = glue(E, z, F); g0 = girth(E); e0 = tuple(range(len(z[0]))); g2 = girth_from(G2, [v for v in adj(G2) if v[0] == e0 or (v[0] == 'new' and e0 in v[2])])
    print('group %-28s order %5d, open network with %d spins and shortest ring %s: shortest trivial product m = %d, so rings between copies have at least %d triangles; result: %d triangles, %d spins, shortest ring %d  %s' % (
        nm, len(F), len(E), g0 if g0 < 10 ** 9 else 'none', m, 2 * m, len(adj(G2)), len(G2), g2, 'ok' if g2 >= min(g0, 2 * m) and len(G2) == len(F) * len(E) else 'CONTRADICTION'))
