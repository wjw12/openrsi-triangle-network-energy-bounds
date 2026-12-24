"""small.py level target [threads]: bound from the edge tree of a level, e.g. small.py 1,exact -0.448"""
import sys, time
from cluster import *; from solver import *
sp=sys.argv[1]; t=time.time(); l=make(sp); st=Star(l); C=EdgeTree(st); P=Problem(st,st.energy()/3,(b for A,B in C.sectors() for b in C.blocks(A,B)),int(sys.argv[3]) if len(sys.argv)>3 else 2)
print('T',sp,'types',len(l.V.types),'sides',len(st.S.types),'keys',len(st.keys),'numbers',st.size,'largest key',max(st.dim.values()),'| blocks',len(P.bn),'largest',P.bn.max(),'sum n^3 %.2e'%(P.bn.astype(float)**3).sum(),'nonzeros %.2e'%len(P.ix),'%.1fs'%(time.time()-t),flush=True)
x=np.zeros(st.size); assert abs(P.lowest(x,-.5).min()+.5)<1e-9
if '-t' in sys.argv: rng=np.random.default_rng(0); y=st.project(rng.normal(size=st.size)*.02); q=st.project(rng.normal(size=st.size)*.02); f=lambda a:P.f(y+a*q,-.4); g=f(0.)[1]; print('derivative',g@q,(f(1e-4)[0]-f(-1e-4)[0])/2e-4)
E0=float(sys.argv[2]); b0=-9
for k in range(4): x,b,est=maximize(P,x,E0,300,save='sol/T_%s.pkl'%sp,best=b0,quiet=True); b0=max(b,b0); E0=est+(E0-est)*.2
