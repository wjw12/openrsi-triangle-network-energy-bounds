"""Lowest eigenvalues of K_v per class of outer pair spins (own construction). usage: t3.py first last"""
import sys, time, itertools, warnings, numpy as np, own
warnings.filterwarnings('ignore')
from scipy.sparse.linalg import LinearOperator, eigsh
kinds=[(0,0),(2,0),(2,2)]; classes=list(itertools.combinations_with_replacement(kinds,3))+[((0,2),(2,0),(0,0)),((2,2),(0,2),(2,0)),((0,2),(0,2),(0,2))]
classes.sort(key=lambda c:np.prod([(p+1)*(q+1) for p,q in c]))
low=1.5*-0.45101
for n in range(int(sys.argv[1]),min(int(sys.argv[2]),len(classes))):
    c=classes[n]; t=time.time(); f,D=own.K_apply(c)
    if D<=4000:
        M=np.array([f(e) for e in np.eye(D)]); assert np.allclose(M,M.T); w=np.linalg.eigvalsh(M)[:3]
    else: w=np.sort(eigsh(LinearOperator((D,D),matvec=f,dtype=float),k=3,which='SA',tol=1e-10,ncv=40,v0=np.random.default_rng(n).normal(size=D))[0])
    print(n,c,'dim',D,'lowest',np.round(w,8),'x2/3 = %.8f'%(w[0]*2/3),'margin over 1.5*(-0.45101): %.2e'%(w[0]-low),'%.0fs'%(time.time()-t),flush=True)
