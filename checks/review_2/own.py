"""Own construction of the counterterm Y and of K_e from THEOREM.md section 5/6. No code from triangles/ is imported.
Input: raw_<name>.npy (decoded stored numbers, see dump.py). Conventions: star places 0..8, arm i = places 3i (site of v), 3i+1, 3i+2 (pair behind it); arm 0 is the special one.
A 9-spin basis state is an integer, place p = bit 8-p, bit 1 = up. 13-spin tree: place 0 = e, v side 1(2,3), 4(5,6), w side 7(8,9), 10(11,12); place p = bit 12-p."""
import json, itertools, functools, numpy as np, scipy.sparse as sp
POP9 = np.array([bin(s).count('1') for s in range(512)]); SECT = [np.nonzero(POP9 == u)[0] for u in range(10)]
OFF = np.concatenate([[0], np.cumsum([len(s) ** 2 for s in SECT])])
def perm9(pl):
    """index map of the renaming place j -> pl[j]"""
    b = np.arange(512); out = np.zeros(512, int)
    for j in range(9): out |= ((b >> (8 - j)) & 1) << (8 - pl[j])
    return out
def move(M, pl):
    m = perm9(pl); R = np.empty_like(M); R[np.ix_(m, m)] = M; return R
def places(order, turn):
    """matrix arm i goes to position order[i]; its two pair sites are exchanged if turn[i]"""
    pl = []
    for i in range(3): pl += [3 * order[i], 3 * order[i] + (2 if turn[i] else 1), 3 * order[i] + (1 if turn[i] else 2)]
    return pl
class Cert:
    def __init__(s, name):
        d = json.load(open('keys_%s.json' % name)); s.keys = [tuple(map(tuple, k)) for k in d['keys']]; s.index = {k: i for i, k in enumerate(s.keys)}; s.pair = d['pair']; s.above = d['above']; s.n = len(s.pair)
        s.target = float(d['target']); s.raw = np.load('raw_%s.npy' % name, mmap_mode='r'); s.name = name
    def f(s, t, a, b): return s.above[t][s.pair[a]][s.pair[b]]
    def rawfull(s, key):
        r = s.raw[s.index[key]]; G = np.zeros((512, 512))
        for u in range(5, 10):
            i = SECT[u]; blk = np.array(r[OFF[u]:OFF[u + 1]]).reshape(len(i), len(i)); G[np.ix_(i, i)] = blk; G[np.ix_(511 - i, 511 - i)] = blk       # reversal of all spins defines u < 5
        return G
    @functools.lru_cache(40)
    def X(s, key):
        """symmetric part of the raw matrix, summed over the exchanges that leave the labels of the key unchanged"""
        z, x, y = key; G = s.rawfull(key); G = G + G.T; S = np.zeros_like(G)
        for o in ([(0, 1, 2), (0, 2, 1)] if x == y else [(0, 1, 2)]):
            for t in itertools.product(*[(0, 1) if a == b else (0,) for a, b in (z, x, y)]): S += move(G, places(o, t))
        return S
    def Xop(s, L0, L1, L2):
        """X on a star whose places carry the labels L0 (special arm, at position 0), L1, L2 in the given order"""
        t = [L[0] > L[1] for L in (L0, L1, L2)]; q = [tuple(sorted(L)) for L in (L0, L1, L2)]
        if q[1] <= q[2]: return move(s.X((q[0], q[1], q[2])), places((0, 1, 2), (t[0], t[1], t[2])))
        return move(s.X((q[0], q[2], q[1])), places((0, 2, 1), (t[0], t[2], t[1])))
    @functools.lru_cache(300)
    def Yop(s, L0, L1, L2):
        """Y = X - (1/3) sum of X over the three choices of the special arm"""
        A = s.Xop(L0, L1, L2); B = move(s.Xop(L1, L0, L2), places((1, 0, 2), (0, 0, 0))); C = move(s.Xop(L2, L1, L0), places((2, 1, 0), (0, 0, 0))); return A - (A + B + C) / 3
# ------------------------------------------------------------------ 13 spins
BONDS = [(0, 1), (0, 4), (1, 4), (0, 7), (0, 10), (7, 10)]
@functools.lru_cache(None)
def sector(up):
    st = np.array([x for x in range(8192) if bin(x).count('1') == up]); inv = np.full(8192, -1); inv[st] = np.arange(len(st)); return st, inv
@functools.lru_cache(None)
def exch(up, i, j):
    st, inv = sector(up); d = ((st >> (12 - i)) ^ (st >> (12 - j))) & 1; t = st ^ (d * ((1 << (12 - i)) | (1 << (12 - j)))); n = len(st); return sp.csr_matrix((np.ones(n), (inv[t], np.arange(n))), (n, n))
def proj(up, t, i, j):
    n = len(sector(up)[0]); return (sp.identity(n, format='csr') + (1 if t else -1) * exch(up, i, j)) / 2
@functools.lru_cache(None)
def embed_index(up, star):
    st, inv = sector(up); env = [p for p in range(13) if p not in star]; out = []
    for x in itertools.product((0, 1), repeat=4):
        u = up - sum(x)
        if not 0 <= u <= 9: continue
        b = SECT[u]; full = sum(((b >> (8 - k)) & 1) << (12 - p) for k, p in enumerate(star)) + sum(x[k] << (12 - p) for k, p in enumerate(env)); out.append((u, inv[full]))
    return out
def embed(up, M, star):
    n = len(sector(up)[0]); B = np.zeros((n, n))
    for u, idx in embed_index(up, star): B[np.ix_(idx, idx)] += M[np.ix_(SECT[u], SECT[u])]
    return B
def heis(up):
    n = len(sector(up)[0]); return sum(exch(up, a, b) / 2 - sp.identity(n) / 4 for a, b in BONDS).toarray()
def K(ct, up, l):
    """K_e in the sector with `up` spins up; l = labels of the places 2,3,5,6,8,9,11,12"""
    l2, l3, l5, l6, l8, l9, l11, l12 = l; B = heis(up) / 3
    for s, t in itertools.product((0, 1), repeat=2):
        Yv = embed(up, ct.Yop((ct.f(s, l8, l9), ct.f(t, l11, l12)), (l2, l3), (l5, l6)), (0, 7, 10, 1, 2, 3, 4, 5, 6)); Q = proj(up, s, 8, 9) @ proj(up, t, 11, 12); B += (Q.T @ Yv.T).T
        Yw = embed(up, ct.Yop((ct.f(s, l2, l3), ct.f(t, l5, l6)), (l8, l9), (l11, l12)), (0, 1, 4, 7, 8, 9, 10, 11, 12)); Q = proj(up, s, 2, 3) @ proj(up, t, 5, 6); B += (Q.T @ Yw.T).T
    return B
def canon(l):
    a = [tuple(sorted(l[2 * i:2 * i + 2])) for i in range(4)]; s = sorted([tuple(sorted(a[:2])), tuple(sorted(a[2:]))]); return tuple(x for side in s for arm in side for x in arm)
def patterns(n): return sorted({canon(l) for l in itertools.product(range(n), repeat=8)})
