"""smallv.py level target [threads]: bound from the vertex tree of a level (energy per site)"""
import sys, time
from vertex import *; from solver import *
sp_=sys.argv[1]; t=time.time(); l=make(sp_); st=Star(l); ed=Edge(st); C=VertexTree(ed); sec=C.sectors(); print('S',sp_,'types',len(l.V.types),'sides',len(st.S.types),'sectors',len(sec),'keys',len(ed.keys),'numbers',ed.size,'%.1fs'%(time.time()-t),flush=True)
P=Problem(ed,ed.energy(1/6),(b for X in sec for b in C.blocks(X)),int(sys.argv[3]) if len(sys.argv)>3 else 2,scale=2/3)
print('blocks',len(P.bn),'largest',P.bn.max(),'sum n^3 %.2e'%(P.bn.astype(float)**3).sum(),'nonzeros %.2e'%len(P.ix),'%.1fs'%(time.time()-t),flush=True)
x=np.zeros(ed.size); print('no counterterms',P.lowest(x,-.5).min())
if '-t' in sys.argv: rng=np.random.default_rng(0); y=ed.project(rng.normal(size=ed.size)*.02); q=ed.project(rng.normal(size=ed.size)*.02); f=lambda a:P.f(y+a*q,-.4); g=f(0.)[1]; print('derivative',g@q,(f(1e-4)[0]-f(-1e-4)[0])/2e-4)
E0=float(sys.argv[2]); b0=-9
for k in range(4): x,b,est=maximize(P,x,E0,300,save='sol/S_%s.pkl'%sp_,best=b0,quiet=True); b0=max(b,b0); E0=est+(E0-est)*.2
