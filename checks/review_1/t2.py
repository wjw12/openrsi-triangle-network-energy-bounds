"""Lowest eigenvalue of every block of check21.py (floating point), grouped by the pair spins of the three arms, to compare with own.py / t3*.py."""
import sys, time, itertools, warnings, numpy as np
sys.dont_write_bytecode=True; sys.path.insert(0,'../../proof/ring6'); warnings.filterwarnings('ignore')
import check21 as C
from fractions import Fraction
d=np.load(C.__file__.replace('check21.py','cert21_0.45101/coefficients.npz')); st={k:d[k] for k in d.files}; ct=C.Counterterm(st,40); z={}; t=time.time()
for A in C.TYPES:
    for B in C.TYPES: z[A,B],l=C.rounded(ct,A,B)
best={}; states=0
for T in itertools.combinations_with_replacement(C.TYPES,3):
    top=sum(max(y[3] for y in C.arm(x)) for x in T)
    for S in range(top%2,top+1,2):
        B,gram,err=C.block(T,S,z); n=len(B)
        if n==0: continue
        g=np.array([float(x) for x in gram])**-.5; w=np.linalg.eigvalsh(np.ldexp(B.astype(float),-C.FINE)*g[:,None]*g[None,:])[0]; k=tuple(x[:2] for x in T); best[k]=min(best.get(k,(9,))+((w,S,T),)) if False else min(best.get(k,(9,0,0)),(w,S,tuple(C.TYPES.index(x) for x in T)))
for k,(w,S,T) in sorted(best.items(),key=lambda x:x[1]): print(k,'lowest %.8f'%w,'twice the total spin',S,'types',T,flush=True)
print('%.0fs'%(time.time()-t))
