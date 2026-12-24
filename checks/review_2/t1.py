"""Properties (Y1), (Y2) of my Y for all label arrangements (sampled for four labels); pattern counts."""
import sys, itertools, numpy as np, time
from own import *
name = sys.argv[1]; ct = Cert(name); rng = np.random.default_rng(0); n = ct.n; t0 = time.time()
print(name, 'labels', n, 'pair', ct.pair, 'above', ct.above, 'patterns up to symmetry', len(patterns(n)) if n < 4 else '(counted in t1b)')
Sp = sum(np.kron(np.kron(np.eye(2 ** k), np.array([[0, 0], [1, 0.]]).T), np.eye(2 ** (8 - k))) for k in range(9)); Sz = np.diag(POP9 - 4.5)
allL = list(itertools.product(itertools.product(range(n), repeat=2), repeat=3))
if len(allL) > 300: allL = [allL[i] for i in rng.choice(len(allL), 300, replace=False)]
e = dict(sym=0, sz=0, su2=0, flip=0, turn=0, swap=0, y2=0, size=0)
for L0, L1, L2 in allL:
    Y = ct.Yop(L0, L1, L2); e['size'] = max(e['size'], abs(Y).max()); e['sym'] = max(e['sym'], abs(Y - Y.T).max()); e['sz'] = max(e['sz'], abs(Y @ Sz - Sz @ Y).max()); e['su2'] = max(e['su2'], abs(Y @ Sp - Sp @ Y).max())
    e['flip'] = max(e['flip'], abs(Y - Y[::-1, ::-1]).max())
    for i in range(3):                                   # exchange of the two sites of a pair together with their labels
        Ls = [L0, L1, L2]; Ls[i] = Ls[i][::-1]; e['turn'] = max(e['turn'], abs(move(Y, places((0, 1, 2), [j == i for j in range(3)])) - ct.Yop(*Ls)).max())
    e['swap'] = max(e['swap'], abs(move(Y, places((0, 2, 1), (0, 0, 0))) - ct.Yop(L0, L2, L1)).max())                   # exchange of a_1 and a_2 with pairs and labels
    S = Y + move(ct.Yop(L1, L0, L2), places((1, 0, 2), (0, 0, 0))) + move(ct.Yop(L2, L0, L1), places((2, 0, 1), (0, 0, 0))); e['y2'] = max(e['y2'], abs(S).max())
print('  %d label arrangements; largest entry of Y %.4f; violations: ' % (len(allL), e['size']) + ', '.join('%s %.1e' % kv for kv in e.items() if kv[0] != 'size'), ' (%.0f s)' % (time.time() - t0))
