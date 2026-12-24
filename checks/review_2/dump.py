"""Decodes the stored coefficients of a certificate into raw 9-spin matrices (the 'guess' of check.py) with coupled.guess. This is the only use of code from triangles/.
Output: raw_<name>.npy, shape (keys, 48620): for each key (z, x<=y) the blocks u = 5..9 are filled, the others zero; keys_<name>.json. Basis of a block: integers 0..511 with u bits set, ascending; place p = bit 8-p."""
import sys, json, itertools, numpy as np
sys.path.insert(0, '../../proof')
import check
name = sys.argv[1]; folder = '../../proof/cert_' + name
c, lab, guess = check.load(folder)
arms = [(a, b) for a in range(lab.n) for b in range(a, lab.n)]
keys = [(z, x, y) for z in arms for x, y in itertools.combinations_with_replacement(arms, 2)]
dims = [len([s for s in range(512) if bin(s).count('1') == u]) for u in range(10)]; off = np.concatenate([[0], np.cumsum([d * d for d in dims])])
out = np.zeros((len(keys), off[-1]))
for i, (z, x, y) in enumerate(keys):
    for u in range(5, 10): out[i, off[u]:off[u + 1]] = guess(z, x, y, u).ravel()
np.save('raw_%s.npy' % name, out); json.dump(dict(keys=keys, pair=c['pair'], above=c['above'], target=c['target']), open('keys_%s.json' % name, 'w'))
print(name, len(keys), 'keys', out.shape, 'max', abs(out).max())
