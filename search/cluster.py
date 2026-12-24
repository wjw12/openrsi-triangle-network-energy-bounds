"""Clusters built from one level (V, E). Counterterm space of a vertex v: V x V x V, the first arm special (key (A,z,I): side type A, type z of the special arm, total spin I,
basis ((z Jz)(a wa))I). Tree of an edge ("T"): site e with two sides, K_e = (h_v+h_w)/3 + Y(v;e) + Y(w;e), energy per site >= lowest eigenvalue."""
import numpy as np, scipy.sparse as sp
from arms import *
def cat(L): return np.concatenate(L) if L else np.zeros(0)
class Star:
    """operators on the three arms at a vertex"""
    def __init__(s,l,select=None):
        s.select=select
        s.V,s.GV,s.E=l.V,l.GV,l.E; V=l.V; s.S=S=l.side; S.spins(); s.basis={}
        for A in S.types:
            for z in V.types:
                if select and not select(flat(A)+flat(z)): continue
                for Jz,mz in sorted(V.dim[z].items()):
                    for wa,ma in sorted(S.dim[A].items()):
                        for I in tri(Jz,wa): s.basis.setdefault((A,z,I),[]).append((Jz,wa,mz,ma))
        s.keys=sorted(s.basis,key=repr); s.dim={}; s.at={}
        for k in s.keys:
            o=0; s.at[k]={}
            for Jz,wa,mz,ma in s.basis[k]: s.at[k][Jz,wa]=o; o+=mz*ma
            s.dim[k]=o
        s.off={}; o=0
        for k in s.keys: s.off[k]=o; o+=s.dim[k]**2
        s.size=o; s.averages(); s.unit=np.ones(o)
        for k in s.keys: s.mat(s.unit,k)[:]=s.count[k]**-.5
    def mat(s,x,k): m=s.dim[k]; return x[s.off[k]:s.off[k]+m*m].reshape(m,m)
    def energy(s):
        """h_v = sum of the three bonds between the first sites of the arms"""
        x=np.zeros(s.size)
        for k in s.keys:
            A,z,I=k; H=s.mat(x,k); R=s.V.root[z]; T=s.S.tot[A]
            for Jz,wa,mz,ma in s.basis[k]:
                o=s.at[k][Jz,wa]; H[o:o+mz*ma,o:o+mz*ma]+=np.kron(np.eye(mz),s.S.dot[A][wa])
                for Kz,wb,nz,mb in s.basis[k]:
                    if (Jz,Kz) in R and (wa,wb) in T: q=s.at[k][Kz,wb]; H[o:o+mz*ma,q:q+nz*mb]+=ph(Kz+wa+I)*sixj(I,wa,Jz,2,Kz,wb)*np.kron(R[Jz,Kz],T[wa,wb])
        return x
    def averages(s):
        """for every set of three types and total spin: maps from the three choices of the special arm to one common basis"""
        s.avg=[]; s.count={k:0 for k in s.keys}; V=s.V; o=s.S.order
        for X in itertools.combinations_with_replacement(V.types,3):
            if s.select and not s.select(sum(map(flat,X))): continue
            un={}
            for js in itertools.product(*[sorted(V.dim[x]) for x in X]):
                for j12 in tri(js[0],js[1]):
                    for I in tri(j12,js[2]): un.setdefault(I,[]).append((js,j12))
            for I,L in un.items():
                pos={}; n=0
                for js,j12 in L: pos[js,j12]=n; n+=int(np.prod([V.dim[x][j] for x,j in zip(X,js)]))
                P=[]
                for i in range(3):
                    j,l=[q for q in range(3) if q!=i]
                    for sg in ((0,) if X[j]!=X[l] else (1,-1)):
                        A=(X[j],X[l],sg); k=(A,X[i],I)
                        if k not in s.basis: continue
                        M=np.zeros((n,s.dim[k]))
                        for Jz,wa,mz,ma in s.basis[k]:
                            Q=s.S.sym[A][wa]; col=s.at[k][Jz,wa]; bl={}
                            for r,(p,a,q,b) in enumerate(s.S.un[A][wa]): bl.setdefault((p,q),[]).append(r)
                            for (p,q),rr in bl.items():
                                js=[p,q]; js.insert(i,Jz); js=tuple(js); mp,mq=V.dim[X[j]][p],V.dim[X[l]][q]; q0=Q[rr].reshape(mp,mq,ma)
                                T=np.einsum('zy,abc->zabyc',np.eye(mz),q0).reshape(mz,mp,mq,mz*ma); T=np.moveaxis(T,0,i).reshape(-1,mz*ma)
                                for j12 in tri(js[0],js[1]):
                                    if (js,j12) not in pos: continue
                                    c=(exchange_sign(Jz,wa,I)*(j12==wa) if i==2 else assoc(js[0],js[1],js[2],j12,wa,I) if i==0 else exchange_sign(Jz,wa,I)*swap(js[0],js[1],js[2],j12,wa,I))
                                    if abs(c)>1e-14: e=pos[js,j12]; M[e:e+len(T),col:col+mz*ma]+=c*T
                        P.append((k,M)); s.count[k]+=1
                assert abs(sum(M@M.T for _,M in P)-3*np.eye(n)).max()<1e-9; s.avg.append(P)
    def project(s,x):
        """orthogonal projection on symmetric matrices whose average over the three arms vanishes. Unknowns: x = Y / unit, unit = (number of special arms that lead to the key)^(-1/2)"""
        return s.zero_mean(x*s.unit)/s.unit
    def zero_mean(s,x):
        y=np.empty_like(x)
        for k in s.keys: m=s.mat(x,k); s.mat(y,k)[:]=(m+m.T)/2
        for P in s.avg:
            a=sum(M@s.mat(y,k)@M.T for k,M in P)/3; done=set()
            new={}
            for k,M in P:
                if k not in new: new[k]=s.mat(y,k)-M.T@a@M
            for k,v in new.items(): s.mat(y,k)[:]=v
        return y
class EdgeTree:
    """the tree of an edge: site e, side A at v, side B at w"""
    def __init__(s,st,scale=1.):
        s.st=st; s.nblocks=0
    def basis(s,A,B,S):
        """((y Jy)(a wa))S, y = state of e with side B"""
        G=s.st.GV; out={}; o=0
        for Jy,my in sorted(G.dim[B].items()):
            for wa,ma in sorted(s.st.S.dim[A].items()):
                if S in tri(Jy,wa): out[Jy,wa]=(o,my,ma); o+=my*ma
        return out,o
    def turn(s,A,B,S):
        """matrix from the basis (A,B) to the basis (B,A) of the same space"""
        G=s.st.GV; b0,n=s.basis(A,B,S); b1,m=s.basis(B,A,S); assert n==m; r=[];c=[];v=[]
        for (Jy,wa),(o,my,ma) in b0.items():
            for y,(wb,ib) in enumerate(G.st[B][Jy]):
                for Jx in tri(wa,1):
                    if (Jx,wb) not in b1: continue
                    f=ph(wb+1-Jy)*ph(wa+1-Jx)*swap(1,wb,wa,Jy,Jx,S)
                    if abs(f)<1e-14: continue
                    q,mx,mb=b1[Jx,wb]; x0=G.st[A][Jx].index((wa,0))
                    for a in range(ma): r.append(q+(x0+a)*mb+ib); c.append(o+y*ma+a); v.append(f)
        return sp.csr_matrix((v,(r,c)),shape=(n,n))
    def half(s,A,B,S):
        """rows for Y(v;e): {key: [sparse matrices, one per environment state]}"""
        st=s.st; b0,n=s.basis(A,B,S); g={}
        for (Jy,wa),(o,my,ma) in b0.items():
            for z,Jz,U,t,M in st.E.data[B][Jy]:
                for I in tri(Jz,wa):
                    if S not in tri(I,U): continue
                    f=swap(Jz,U,wa,Jy,I,S)
                    if abs(f)<1e-14: continue
                    k=(A,z,I); i,j=np.nonzero(M); q=g.setdefault(k,{}).setdefault((U,t),([],[],[])); a=np.arange(ma); base=st.at[k][Jz,wa]
                    q[0].append((base+i[:,None]*ma+a).ravel()); q[1].append((o+j[:,None]*ma+a).ravel()); q[2].append(np.repeat(f*M[i,j],ma))
        return {k:sp.vstack([sp.csr_matrix((cat(v),(cat(r),cat(c))),shape=(st.dim[k],n)) for r,c,v in q.values()],format='csr') for k,q in g.items()},n
    def blocks(s,A,B):
        S0=[(Jy,wa) for Jy in s.st.GV.dim[B] for wa in s.st.S.dim[A]]; top=max(a+b for a,b in S0)
        for S in range(top%2,top+1,2):
            g,n=s.half(A,B,S)
            if n==0: continue
            if A!=B:
                R=s.turn(A,B,S); assert abs(R.T@R-sp.eye(n)).max()<1e-9; h,_=s.half(B,A,S); yield (A,B,S,0),n,[(1.,k,W) for k,W in g.items()]+[(1.,k,(W@R).tocsr()) for k,W in h.items()],S+1
            else:
                R=s.turn(A,A,S); assert abs(R@R-sp.eye(n)).max()<1e-9
                for p in (1,-1):
                    Q=orth((sp.eye(n)+p*R)/2)
                    if Q.shape[1]: yield (A,A,S,p),Q.shape[1],[(2.,k,(W@Q).tocsr()) for k,W in g.items()],S+1
    def sectors(s): T=s.st.S.types; return [(T[i],T[j]) for i in range(len(T)) for j in range(i,len(T))]
def orth(P):
    """orthonormal basis of the range of a sparse projector, block by block"""
    from scipy.sparse.csgraph import connected_components
    P=((P+P.T)/2).tocsr(); P.data[abs(P.data)<1e-12]=0; P.eliminate_zeros(); n,l=connected_components(P); r=[];c=[];v=[]; o=0; ix=[[] for _ in range(n)]
    for i,k in enumerate(l): ix[k].append(i)
    for I in ix:
        w,u=np.linalg.eigh(P[I][:,I].toarray()); assert np.all((abs(w)<1e-9)|(abs(w-1)<1e-9)); u=u[:,w>.5]
        for a in range(u.shape[1]):
            for i,x in zip(I,u[:,a]):
                if abs(x)>1e-14: r.append(i); c.append(o); v.append(x)
            o+=1
    return sp.csr_matrix((v,(r,c)),shape=(P.shape[0],o))
