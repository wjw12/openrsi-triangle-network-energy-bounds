"""Lowest eigenvalue of all blocks as a function of the counterterm, and its maximization: L-BFGS on the sum of squared negative eigenvalues of K - E (kernel.cpp, copied from ../tree34_more)."""
import ctypes, os, time, pickle, numpy as np
HERE=os.path.dirname(os.path.abspath(__file__)); P8=lambda a:a.ctypes.data_as(ctypes.c_void_p)
class Problem:
    """keys with sizes and offsets, energy h (vector), projection; blocks: iterable of (name, n, [(factor,key,W)], multiplicity)"""
    def __init__(s,space,h,blocks,threads=2,scale=1.):
        s.space=space; s.h=h; s.nz=space.size; s.scale=scale; s.names=[]; s.mult=[]; bn=[];bp=[0];P=[];ip=[];ix=[];vx=[];e=0;q=0;pi=[]
        for name,n,parts,mult in blocks:
            s.names.append(name); s.mult.append(mult); bn.append(n)
            for f,k,W in parts:
                m=space.dim[k]; P.append((f*scale,space.off[k],m,W.shape[0]//m)); pi.append(q); q+=W.shape[0]+1; ip.append(W.indptr.astype(np.int64)+e); e+=W.nnz; ix.append(W.indices.astype(np.int32)); vx.append(W.data.astype(np.float32 if SINGLE else float))
            bp.append(len(P))
        s.bn=np.array(bn,np.int64); s.bp=np.array(bp,np.int64); s.pf=np.array([p[0] for p in P],float); s.pz,s.pm,s.pr=(np.array([p[i] for p in P],np.int64) for i in (1,2,3)); s.pi=np.array(pi,np.int64)
        s.ip=np.concatenate(ip); s.ix=np.concatenate(ix); s.v=np.concatenate(vx); s.nt=threads; s.lib=ctypes.CDLL(HERE+'/kernel.dylib'); s.low=-1e-3*np.ones(len(bn)); s.neg=np.zeros(len(bn),np.int64); s.active=np.arange(len(bn))
    def run(s,Z,E,mode,act,double=True):
        if double: s.vd=s.v if s.v.dtype==float else s.v.astype(float); fn,v=s.lib.evaluate_d,s.vd; Z=Z.astype(float)
        else:
            if not hasattr(s,'vf'): s.vf=s.v.astype(np.float32)
            fn,v=s.lib.evaluate_f,s.vf; Z=Z.astype(np.float32)
        out=np.zeros(2); G=np.zeros(s.nz if mode==1 else 1); act=np.ascontiguousarray(act,np.int64)
        fn(*(P8(a) for a in (s.bn,s.bp,s.pf,s.pz,s.pm,s.pr,s.pi,s.ip,s.ix,v,act)),ctypes.c_longlong(len(act)),P8(Z),ctypes.c_longlong(s.nz),ctypes.c_double(E),mode,s.nt,P8(s.low),P8(s.neg),P8(out),P8(G)); return out,G
    def f(s,x,E):
        out,G=s.run(s.h+x*s.space.unit,E,1,s.active,s.double)
        for k in s.space.keys: m=s.space.mat(G,k); m[:]=np.tril(m)+np.tril(m,-1).T
        s.tr=out[1]; s.G=G; G*=s.space.unit; return out[0],s.space.project(G)
    double=not (os.environ.get('SINGLE','0')=='1')
    def refresh(s,x,E,margin):
        l=s.low.copy(); s.run(s.h+x*s.space.unit,E+margin,0,np.arange(len(s.bn)),s.double); s.active=np.where(s.low<0)[0]; s.low[:]=np.where(l<0,l,-1e-4)
    def lowest(s,x,E): s.run(s.h+x*s.space.unit,E,2,np.arange(len(s.bn)),not SINGLE); return s.low+E
SINGLE=os.environ.get('SINGLE','0')=='1'
class Metric:
    """approximate inverse second derivative: in the eigenbasis of the marginal state of every key, entry (a,b) is divided by rho_a + rho_b + eps"""
    def __init__(s,P,rel):
        s.P=P; s.U={}; s.d={}; R=[]
        for k in P.space.keys: w,u=np.linalg.eigh(-P.space.mat(P.G,k)); R.append((k,np.maximum(w,0),u))
        top=max(w.max() for _,w,_ in R); eps=rel*top
        for k,w,u in R: s.U[k]=u; s.d[k]=eps/(w[:,None]+w[None,:]+eps)
    def apply(s,x):
        y=np.empty_like(x); sp=s.P.space
        for k in sp.keys: u=s.U[k]; sp.mat(y,k)[:]=u@((u.T@sp.mat(x,k)@u)*s.d[k])@u.T
        return sp.project(y)
class LBFGS:
    def __init__(s,m=60): s.m=m; s.S=[]; s.Y=[]; s.M=None
    def direction(s,g):
        q=g.copy(); a=[]
        for x,y in zip(reversed(s.S),reversed(s.Y)): r=1/float(x@y); c=r*float(x@q); q-=c*y; a.append((c,r))
        if s.M:
            q=s.M.apply(q)
            if s.S: q*=float(s.S[-1]@s.Y[-1])/float(s.Y[-1]@s.M.apply(s.Y[-1]))
        elif s.S: q*=float(s.S[-1]@s.Y[-1])/float(s.Y[-1]@s.Y[-1])
        for (c,r),x,y in zip(reversed(a),s.S,s.Y): q+=(c-r*float(y@q))*x
        return -q
    def add(s,x,y):
        if x@y>1e-10*np.linalg.norm(x)*np.linalg.norm(y): s.S.append(x); s.Y.append(y); s.S=s.S[-s.m:]; s.Y=s.Y[-s.m:]
def maximize(P,x,E,iters=200,rel=1e-2,margin=.004,every=10,tol=1e-3,save=None,show=20,limit=1e9,quiet=False,mem=60,best=-9.):
    """at a fixed target E: minimize v = sum of squared negative parts. E - v/trace is an upper estimate of the optimum when the relative gradient is small"""
    t=time.time(); L=LBFGS(mem); P.refresh(x,E,margin); v,g=P.f(x,E); est=E
    if rel and P.tr>0: L.M=Metric(P,rel)
    for it in range(1,iters+1):
        if v==0:
            P.refresh(x,E,margin); v,g=P.f(x,E)
            if v==0: break
        d=L.direction(g); dg=float(g@d); a=1. if L.S else min(1.,.3*v/-dg)
        if dg>=0: L.S=[];L.Y=[]; continue
        while True:
            x2=x+a*d; v2,g2=P.f(x2,E)
            if v2<=v+1e-4*a*dg: break
            a*=.4
            if a<1e-7: break
        if a<1e-7:
            if not L.S: break
            L.S=[];L.Y=[]; continue
        if v2==0: P.refresh(x2,E,margin); v2,g2=P.f(x2,E); L.S=[];L.Y=[]
        else: L.add(x2-x,g2-g)
        x,v,g=x2,v2,g2; rg=np.linalg.norm(g)/max(P.tr,1e-99); est=E-v/max(P.tr,1e-99)
        if it%every==0:
            P.refresh(x,E,margin); v,g=P.f(x,E)
            if rel and P.tr>0: L.M=Metric(P,rel)
        if it%show==0 and not quiet:
            if save: pickle.dump(dict(x=x,E=E),open(save+'.run','wb'))
            print('  %d v %.3e  blocks %d active %d  lowest %.6f  upper estimate %.6f (rel. gradient %.1e) %.0fs'%(it,v,len(P.active),(P.neg[P.active]>0).sum(),E+P.low[P.active].min(),est,rg,time.time()-t),flush=True)
        if rg<tol or time.time()-t>limit: break
    l=P.lowest(x,E-.0) ; i=int(np.argmin(l)); print('target %.6f: its %d v %.2e BOUND %.7f at %s, upper estimate %.7f (rel. gradient %.1e) %.0fs'%(E,it,v,l[i],P.names[i],est,np.linalg.norm(g)/max(P.tr,1e-99),time.time()-t),flush=True)
    if save and l[i]>best: pickle.dump(dict(x=x,E=E,e=l[i]),open(save,'wb'))
    return x,l[i],est
