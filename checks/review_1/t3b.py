import sys, time, warnings, numpy as np, own
warnings.filterwarnings('ignore')
for c in (((0,0),(2,0),(2,0)),((0,0),(0,0),(2,2))):
    t=time.time(); f,D=own.K_apply(c); M=np.array([f(e) for e in np.eye(D)]); print('symmetric',np.abs(M-M.T).max()); w=np.linalg.eigvalsh(M); print(c,D,'dense lowest',np.round(w[:8],8),'highest %.4f'%w[-1],'%.0fs'%(time.time()-t),flush=True)
