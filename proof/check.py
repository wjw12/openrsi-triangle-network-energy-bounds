#!/usr/bin/env python3
"""Proof, in integer arithmetic, of a lower bound on the energy per spin of the spin-1/2 Heisenberg antiferromagnet on every network of corner-sharing triangles whose shortest ring
is long enough. The argument is in THEOREM.md; section numbers refer to it. Usage: check.py folder [part/parts]

Everything is done in the product basis of the spins; no theory of angular momentum is needed. Floating-point numbers appear only as guesses (the counterterm X, a triangular factor), which are
rounded to integers before they are used, and as containers of integers below 2^53. compare and prove_positive are those of ../repo/submission/check.py."""
import hashlib, itertools, json, os, sys, time
from fractions import Fraction
from functools import lru_cache
import numpy as np
from scipy.linalg.lapack import dpotrf
FINE = 44                                    # matrices are integers times 2^-44
class Rejected(Exception): pass
def require(ok, what):
    if not ok: raise Rejected(what)
# ==================================================================== exact comparison of matrix products, positivity
def largest(a): return max(int(a.max()), -int(a.min())) if a.size else 0
def compare(P, X, W):
    """P = X W for integer matrices stored in floating point, tested modulo a prime with a random vector and by the size of the entries before the call"""
    q = 2**23 - 15; r = np.random.default_rng(P.shape[1]).integers(0, q, P.shape[1])
    apply = lambda M, x: (M.astype(np.int64) % q * x % q).sum(1) % q
    require(np.array_equal(apply(P, r), apply(X, apply(W, r))), 'matrix product'); return P
def prove_positive(B, error):
    """Proves that every symmetric matrix A with |2^44 A - B| <= E elementwise is positive definite, if the rows of E sum to at most error."""
    n = len(B); require((B == B.T).all(), 'the block is not symmetric')
    require(largest(B) < 2**56, 'the entries are too large')
    A = np.ldexp(B.astype(np.float64), -FINE); A[np.arange(n), np.arange(n)] -= 2.0**-29
    L, info = dpotrf(A, lower=1, clean=1, overwrite_a=1)
    if info: return False
    L *= 2.0**22; U = np.rint(L); V = np.rint((L - U) * 2.0**20); del L, A
    require(max(np.max(np.sum(U * U, 1)), n * np.max(np.abs(V)) ** 2) < 2.0**52, 'size of the triangular factor')
    UU, UV, VV = (compare(X @ W.T, X, W.T) for X, W in ((U, U), (U, V), (V, V)))
    R = B - UU.astype(np.int64); require(largest(R) < 2**42, 'the remainder is too large')
    R = R * 2**20 - (UV + UV.T).astype(np.int64) - (VV.astype(np.int64) >> 20)
    if largest(R) >= 2**63 // (2 * n): return False
    d = R.diagonal().copy(); R[np.arange(n), np.arange(n)] = 0
    return bool((d - np.abs(R).sum(1) > n + 2**20 * error).all())
# ==================================================================== labels (section 5)
class Labels:
    """label k of a site c: pair[k] = 0 or 1 tells whether the pair of sites behind c has total spin 0 or 1. above[t][p][q] = label of a site whose pair has total spin t and
    whose pair sites have themselves pairs with total spins p and q. A single label means that nothing is recorded"""
    def __init__(s, pair, above):
        s.pair, s.above, s.n = list(pair), above, len(pair)
        require(set(s.pair) == ({0, 1} if s.n > 1 else {0}), 'pair spins of the labels')
        for t, p, q in itertools.product((0, 1), repeat=3):
            k = above[t][p][q]; require(type(k) is int and 0 <= k < s.n and (s.n == 1 or s.pair[k] == t) and k == above[t][q][p], 'table of the labels')
        s.deep = any(len({above[t][p][q] for p in (0, 1) for q in (0, 1)}) > 1 for t in (0, 1))
        require({above[t][p][q] for t in (0, 1) for p in (0, 1) for q in (0, 1)} == set(range(s.n)), 'unused label')
        s.ring, s.sites = (5, 13) if s.n == 1 else (9, 61) if s.deep else (7, 29)
        s.arms = [(a, b) for a in range(s.n) for b in range(a, s.n)]
    def behind(s, t, a, b):
        """label of a site whose pair has spin t and whose pair sites carry the labels a and b"""
        return s.above[t][s.pair[a]][s.pair[b]]
# ==================================================================== product basis
@lru_cache(None)
def states(n, up):
    """states of n spins with `up` spins up, as sorted integers; spin 0 is the highest bit"""
    x = np.arange(2**n); c = sum((x >> i) & 1 for i in range(n)); return x[c == up]
def bit(x, i, n): return (x >> (n - 1 - i)) & 1
@lru_cache(None)
def moved(n, up, p):
    """index array m: state number m[i] is state i after the content of place j has been moved to place p[j]"""
    x = states(n, up); y = sum(bit(x, j, n) << (n - 1 - p[j]) for j in range(n)); return np.searchsorted(states(n, up), y)
@lru_cache(None)
def flipped(n, up): return np.searchsorted(states(n, up), 2**n - 1 - states(n, n - up))
def transport(M, up, p):
    """the operator M with its places renamed: place j becomes p[j]"""
    m = moved(9, up, p); R = np.empty_like(M); R[np.ix_(m, m)] = M; return R
# ==================================================================== the counterterm Y (section 5)
# star of v: arm i = places 3i, 3i+1, 3i+2 = site of v and the two other sites of the neighbour triangle; the latter carry labels. Arm 0 is the special one.
UPS = (5, 6, 7, 8, 9)                          # S^z > 0; the other half follows from the reversal of all spins
def arms_moved(order, turn):
    """places after arm i has moved to position order[i] and its two pair sites have been exchanged if turn[i]"""
    p = []
    for i in range(3): p += [3 * order[i], 3 * order[i] + (2 if turn[i] else 1), 3 * order[i] + (1 if turn[i] else 2)]
    return tuple(p)
class Counterterm:
    """3 Y = 3 X - (sum of X over the three choices of the special arm), integers times 2^-42"""
    def __init__(s, lab, guess):
        """guess(z, x, y, up): any real matrix; z, x <= y: label pairs of the three arms"""
        s.lab = lab; s.X = {}; s.Y = {}
        for z in lab.arms:
            for x, y in itertools.combinations_with_replacement(lab.arms, 2):
                for up in UPS:
                    G = guess(z, x, y, up); G = np.rint(np.ldexp(G, FINE - 2)); require(np.isfinite(G).all() and np.abs(G).max() < 2.0**46, 'size of the counterterm')
                    G = G.astype(np.int64); G = G + G.T; S = np.zeros_like(G)
                    for o in ((0, 1, 2), (0, 2, 1)) if x == y else ((0, 1, 2),):
                        for t in itertools.product(*[(0, 1) if a == b else (0,) for a, b in (z, x, y)]): S += transport(G, up, arms_moved(o, t))
                    s.X[z, x, y, up] = S
        for (z, x, y, up), M in s.X.items():
            A = sum(s.special(s.X, i, (z, x, y), up) for i in range(3)); s.Y[z, x, y, up] = 3 * M - A
        for z in lab.arms:                                       # test on the finished matrices
            for x, y in itertools.combinations_with_replacement(lab.arms, 2):
                for up in UPS:
                    M = s.Y[z, x, y, up]; require((M == M.T).all(), 'Y is not symmetric')
                    for i, (a, b) in enumerate((z, x, y)):
                        if a == b: require((transport(M, up, arms_moved((0, 1, 2), [j == i for j in range(3)])) == M).all(), 'Y changes under an exchange of two pair sites')
                    if x == y: require((transport(M, up, arms_moved((0, 2, 1), (0, 0, 0))) == M).all(), 'Y changes under an exchange of two arms')
                    require(not sum(s.special(s.Y, i, (z, x, y), up) for i in range(3)).any(), 'the sum of Y over the three arms is not zero')
        s.size = max(largest(M) for M in s.Y.values())
    @staticmethod
    def special(T, i, arms, up):
        """operator T with arm i as the special one, on the star with label pairs arms[0], arms[1], arms[2] (each sorted) at the arms 0, 1, 2"""
        j, k = [q for q in range(3) if q != i]
        if arms[j] > arms[k]: j, k = k, j
        order = [i, j, k]; return transport(T[arms[i], arms[j], arms[k], up], up, arms_moved(order, (0, 0, 0)))
    def on(s, z, x, y, up):
        """3 Y for label pairs in any order"""
        if up < 5: f = flipped(9, 9 - up); return s.on(z, x, y, 9 - up)[np.ix_(f, f)]
        arms = (z, x, y); t = [a > b for a, b in arms]; q = [tuple(sorted(a)) for a in arms]; o = (0, 1, 2) if q[1] <= q[2] else (0, 2, 1); src = (q[0],) + ((q[1], q[2]) if o == (0, 1, 2) else (q[2], q[1]))
        return transport(s.Y[src + (up,)], up, arms_moved(o, (t[0], t[o[1]], t[o[2]])))
# ==================================================================== K_e, the tree of an edge, 13 inner sites (section 5)
# places: 0 = e; the other places are named by V1, V2, W1, W2
V1, V2, W1, W2 = (1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)          # (site of v or w, its two pair sites)
BONDS = [(0, V1[0]), (0, V2[0]), (V1[0], V2[0]), (0, W1[0]), (0, W2[0]), (W1[0], W2[0])]
@lru_cache(None)
def frame(up, near, far):
    """for the star at the centre whose own arms are `near` (the arms `far` belong to the other centre): for every state x of the four pair sites of `far`, (number up in the star, positions in the
    sector of the states star x x), and the positions after exchanges in the first, the second, both pairs"""
    star = (0, far[0][0], far[1][0]) + near[0] + near[1]; env = far[0][1:] + far[1][1:]; X = states(13, up); out = []
    def place(y, x): return np.searchsorted(X, sum(bit(y, i, 9) << (12 - p) for i, p in enumerate(star)) + sum(int(x[i]) << (12 - p) for i, p in enumerate(env)))
    for x in itertools.product((0, 1), repeat=4):
        u = up - sum(x)
        if not 0 <= u <= 9: continue
        y = states(9, u); out.append((u, [place(y, x), place(y, (x[1], x[0], x[2], x[3])), place(y, (x[0], x[1], x[3], x[2])), place(y, (x[1], x[0], x[3], x[2]))]))
    return out
def add_star(B, ct, up, near, far, lx, ly, lf, lg):
    """adds 2^44 * 3 Y(centre; e): the labels of the two other sites of the far triangle follow from the total spins of their pairs, projectors (1 -+ exchange)/2"""
    lab = ct.lab
    for u, pos in frame(up, near, far):
        Y = {(s, t): ct_on(ct, (lab.behind(s, *lf), lab.behind(t, *lg)), lx, ly, u) for s in (0, 1) for t in (0, 1)}; f = lambda s: 1 if s else -1
        C = [sum(Y.values()), sum(f(s) * M for (s, t), M in Y.items()), sum(f(t) * M for (s, t), M in Y.items()), sum(f(s) * f(t) * M for (s, t), M in Y.items())]
        for p, M in zip(pos, C): B[np.ix_(p, pos[0])] += M
@lru_cache(2048)
def ct_on(ct, z, x, y, u): return ct.on(z, x, y, u)
def tree_matrix(ct, up, side_v, side_w):
    """2^44 * 3 K_e = 2^44 (h_v + h_w + 3 Y(v;e) + 3 Y(w;e)) in the sector with `up` of the 13 spins up"""
    X = states(13, up); n = len(X); B = np.zeros((n, n), np.int64); i = np.arange(n)
    for a, b in BONDS:                                                   # S_a.S_b = exchange/2 - 1/4
        p = list(range(13)); p[a], p[b] = b, a; B[moved(13, up, tuple(p)), i] += 2**(FINE - 1); B[i, i] -= 2**(FINE - 2)
    add_star(B, ct, up, (V1, V2), (W1, W2), *side_v, *side_w); add_star(B, ct, up, (W1, W2), (V1, V2), *side_w, *side_v); return B
def patterns(lab):
    sides = list(itertools.combinations_with_replacement(lab.arms, 2)); return list(itertools.combinations_with_replacement(sides, 2))
def prove(ct, target, part=(0, 1), verbose=True):
    lab = ct.lab; t0 = time.time(); P = patterns(lab); require(0 <= part[0] < part[1] <= len(P), 'no such part'); shift = (-3 * target * 2**FINE).__floor__(); require(ct.size < 2**50, 'size of the counterterm'); count = 0
    for k, (sv, sw) in enumerate(P):
        if k % part[1] != part[0]: continue
        for up in range(7, 14):
            B = tree_matrix(ct, up, sv, sw); B[np.arange(len(B)), np.arange(len(B))] += shift; require(prove_positive(B, 1), 'not proved positive: labels %s %s, %d spins up' % (sv, sw, up)); count += 1
        if verbose and (k // part[1]) % 50 == 0: print('   labels %d of %d, %.0f s' % (k + 1, len(P), time.time() - t0), flush=True)
    return len(P), count
# ==================================================================== guess of the counterterm from the stored numbers
def load(folder):
    c = json.load(open(folder + '/certificate.json')); lab = Labels(c['pair'], c['above']); d = np.load(folder + '/coefficients.npz', allow_pickle=False)
    import coupled; return c, lab, coupled.guess(lab, {k: d[k] for k in d.files})
def main(folder, part=(0, 1)):
    t0 = time.time(); c, lab, guess = load(folder); sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest(); target = Fraction(c['target'])
    print('check.py %s\ncoefficients %s\nto be proved: E >= %s N for all networks without rings shorter than %d; %d labels, trees of %d sites' % (sha(os.path.abspath(__file__)), sha(folder + '/coefficients.npz'), c['target'], lab.ring, lab.n, lab.sites), flush=True)
    ct = Counterterm(lab, guess); print('counterterm: Y does not depend on the order of the arms and its sum over the three arms is exactly zero; largest entry %.3f, %.0f s' % (ct.size / 3 / 2**(FINE - 2), time.time() - t0), flush=True)
    n, count = prove(ct, target, part); print('K_e: %d of %d label patterns, %d matrices positive' % (count // 7, n, count))
    print('PROVED: E >= %s N   (%.0f s)' % (c['target'], time.time() - t0) if part == (0, 1) else 'part %d of %d passed; the proof needs all parts   (%.0f s)' % (part[0] + 1, part[1], time.time() - t0))
if __name__ == '__main__':
    try: main(sys.argv[1], tuple(map(int, sys.argv[2].split('/'))) if len(sys.argv) > 2 else (0, 1))
    except Rejected as e: raise SystemExit('REJECTED: %s' % e)
