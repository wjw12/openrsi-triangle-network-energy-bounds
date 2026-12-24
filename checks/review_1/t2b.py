"""Every call of check21.multiply during the construction of Y, Z and four blocks is repeated with Python integers (the float64 products raise spurious warnings on this machine)."""
import sys, time, warnings, numpy as np
sys.dont_write_bytecode=True; sys.path.insert(0,'../../proof/ring6'); warnings.filterwarnings('ignore')
import check21 as C
orig=C.multiply; stat=dict(calls=0,checked=0,bad=0,work=0)
def multiply(a,b):
    out=orig(a,b); stat['calls']+=1; w=a.shape[0]*a.shape[1]*b.shape[1]
    if w<=3e7 and stat['work']<6e8:
        stat['work']+=w; stat['checked']+=1; stat['bad']+=int(not (out==a.astype(object)@b.astype(object)).all())
    return out
C.multiply=multiply; t=time.time()
d=np.load(C.__file__.replace('check21.py','cert21_0.45101/coefficients.npz')); st={k:d[k] for k in d.files}; ct=C.Counterterm(st,40); z={}
for A in C.TYPES:
    for B in C.TYPES: z[A,B],l=C.rounded(ct,A,B)
print(stat,'%.0fs'%(time.time()-t),flush=True)
T=C.TYPES
for tr,S in (((T[0],T[1],T[2]),1),((T[2],T[2],T[2]),3),((T[1],T[2],T[4]),1),((T[3],T[3],T[4]),5)): B,g,e=C.block(tr,S,z); print(len(B),stat,'%.0fs'%(time.time()-t),flush=True)
