"""Plain Lanczos (own loop) for the lowest eigenvalue of K_v in the larger classes of outer pair spins. usage: t3c.py index [seed]"""
import sys, time, itertools, warnings, numpy as np, own
warnings.filterwarnings('ignore')
from scipy.linalg import eigvalsh_tridiagonal
big=[((2,0),(2,0),(2,0)),((0,2),(0,2),(0,2)),((0,0),(2,2),(2,2)),((2,0),(2,0),(2,2)),((2,2),(0,2),(2,0)),((2,0),(2,2),(2,2)),((2,2),(2,2),(2,2))]
c=big[int(sys.argv[1])]; seed=int(sys.argv[2]) if len(sys.argv)>2 else 0; low=1.5*-0.45101; t=time.time(); f,D=own.K_apply(c)
q=np.random.default_rng(seed).normal(size=D); q/=np.linalg.norm(q); a=[];b=[];old=0*q; hist=[]
for n in range(4000):
    r=f(q)-(b[-1]*old if b else 0); a.append(q@r); r-=a[-1]*q; b.append(np.linalg.norm(r)); old,q=q,r/b[-1]
    if n%25==24:
        hist.append(eigvalsh_tridiagonal(np.array(a),np.array(b[:-1]),select='i',select_range=(0,0))[0])
        if len(hist)>4 and hist[-5]-hist[-1]<2e-10: break
print(c,'dim',D,'seed',seed,'steps',n+1,'lowest Lanczos value %.8f'%hist[-1],'x2/3 = %.8f'%(hist[-1]*2/3),'margin %.2e'%(hist[-1]-low),'%.0fs'%(time.time()-t),flush=True)
