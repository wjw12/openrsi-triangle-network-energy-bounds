"""Tree of a vertex v ("S"): three arms grow(V) at v. Counterterms: operators on the tree of an edge, odd under the exchange of its two ends.
K_v = h_v/2 + sum_i h_vi/6 + sum_i Y_i, sum over v of K_v = H; energy per site >= (2/3) lowest eigenvalue of K_v."""
from cluster import *
class Edge:
    """operators on the tree of an edge: key (A,B,S), basis EdgeTree.basis(A,B,S)"""
    def __init__(s,st):
        s.st=st; s.C=C=EdgeTree(st); T=st.S.types; s.keys=[]; s.dim={}; s.off={}; o=0; s.R={}
        for A in T:
            for B in T:
                S0=[Jy+wa for Jy in st.GV.dim[B] for wa in st.S.dim[A]]
                for S in range(max(S0)%2,max(S0)+1,2):
                    n=C.basis(A,B,S)[1]
                    if n: k=(A,B,S); s.keys.append(k); s.dim[k]=n; s.off[k]=o; o+=n*n; s.R[k]=C.turn(A,B,S)
        s.size=o; s.unit=np.ones(1)
    mat=Star.mat
    def project(s,x):
        y=np.empty_like(x)
        for k in s.keys: A,B,S=k; R=s.R[k]; a=s.mat(x,k); q=a-R.T@(s.mat(x,(B,A,S))@R.toarray()); s.mat(y,k)[:]=(q+q.T)/4
        return y
    def energy(s,f):
        """f (h_v + h_w)"""
        h=s.st.energy(); half={}
        for k in s.keys:
            g,n=s.C.half(*k); K=np.zeros((n,n))
            for q,W in g.items(): m=s.st.dim[q]; Z=s.st.mat(h,q); D=W.toarray().reshape(-1,m,n); K+=np.einsum('rai,rai->i',D,D)[0]*0+sum(d.T@Z@d for d in D)
            half[k]=K
        x=np.zeros(s.size)
        for k in s.keys: A,B,S=k; R=s.R[k].toarray(); s.mat(x,k)[:]=f*(half[k]+R.T@half[B,A,S]@R)
        return x
S3=list(itertools.permutations(range(3))); r3=3**.5/2
def rep2(p):
    B=np.array([[2,-1,-1],[0,1,-1]])/np.sqrt([[6],[2]]); M=np.zeros((3,3))
    for i in range(3): M[p[i],i]=1
    return B@M@B.T
def parity(p): return round(np.linalg.det(np.eye(3)[list(p)]))
class VertexTree:
    def __init__(s,ed):
        s.ed=ed; s.st=ed.st; s.G=s.st.GV; s.SG=Side(s.G); s.PM=pairmap(s.st.E,s.SG,s.st.S)
    def basis(s,X,S):
        pos={}; o=0; d=[s.G.dim[x] for x in X]
        for js in itertools.product(*[sorted(q) for q in d]):
            for j12 in tri(js[0],js[1]):
                if S in tri(j12,js[2]): pos[js,j12]=o; o+=d[0][js[0]]*d[1][js[1]]*d[2][js[2]]
        return pos,o
    def permute(s,X,S,g):
        """arm i goes to place g[i] (types must agree)"""
        pos,n=s.basis(X,S); inv=[g.index(i) for i in range(3)]; r=[];c=[];v=[]
        for (js,j12),o in pos.items():
            d=[s.G.dim[x][j] for x,j in zip(X,js)]; ks=tuple(js[i] for i in inv); e=[d[i] for i in inv]; ix=np.arange(np.prod(d)).reshape(d).transpose(inv).ravel()      # state number of the source for every target
            for k12 in tri(ks[0],ks[1]):
                if (ks,k12) not in pos: continue
                f=perm_coeff(js,j12,k12,tuple(inv),S)
                if abs(f)>1e-14: r.append(pos[ks,k12]+np.arange(len(ix))); c.append(o+ix); v.append(np.full(len(ix),f))
        return sp.csr_matrix((cat(v),(cat(r),cat(c))),shape=(n,n))
    def rows(s,X,S,i):
        """sparse rows of the tree of the edge between v and its neighbour i: {key: matrix, environment states stacked}"""
        pos,n=s.basis(X,S); j,l=[q for q in range(3) if q!=i]; g={}; D=[s.G.dim[x] for x in X]
        for sg in ((0,) if X[j]!=X[l] else (1,-1)):
            P=(X[j],X[l],sg)
            if P not in s.SG.dim: continue
            for w,Q in s.SG.sym[P].items():
                bl={}
                for r,(p,a,q,b) in enumerate(s.SG.un[P][w]): bl.setdefault((p,q),[]).append(r)
                for Ji,mi in D[i].items():
                    if S not in tri(Ji,w): continue
                    # (Ji (jj jl)w)S as combination of the basis states: one sparse matrix, columns = side states
                    T=[]
                    for (p,q),rr in bl.items():
                        js=[p,q]; js.insert(i,Ji); js=tuple(js); dd=[x[j0] for x,j0 in zip(D,js)]; idx=np.moveaxis(np.arange(np.prod(dd)).reshape(dd),i,0).reshape(mi,-1); q0=Q[rr]
                        for j12 in tri(js[0],js[1]):
                            if (js,j12) not in pos: continue
                            c=(exchange_sign(Ji,w,S)*(j12==w) if i==2 else assoc(js[0],js[1],js[2],j12,w,S) if i==0 else exchange_sign(Ji,w,S)*swap(js[0],js[1],js[2],j12,w,S))
                            if abs(c)>1e-14: T.append((pos[js,j12]+idx,c*q0))
                    for A,wp,U,t,M in s.PM.data[P][w]:
                        for I in tri(Ji,wp):
                            if S not in tri(I,U): continue
                            f=assoc(Ji,wp,U,I,w,S)
                            if abs(f)<1e-14: continue
                            k=(A,X[i],I); o,my,ma=s.ed.C.basis(A,X[i],I)[0][Ji,wp]; e=g.setdefault(k,{}).setdefault((P,U,t),([],[],[]))
                            for cols,q0 in T:
                                N=f*M@q0.T; a,b=np.nonzero(abs(N)>1e-14)
                                for y in range(mi): e[0].append(o+y*ma+a); e[1].append(cols[y][b]); e[2].append(N[a,b])
        return {k:sp.vstack([sp.csr_matrix((cat(v),(cat(r),cat(c))),shape=(s.ed.dim[k],n)) for r,c,v in q.values()],format='csr') for k,q in g.items()},n
    def blocks(s,X):
        G=[g for g in S3 if all(X[i]==X[g[i]] for i in range(3))]; top=sum(max(s.G.dim[x]) for x in X)
        reps=[(0,3.)] if len(G)==6 else [(0,2.),(2,1.)] if len(G)==2 and X[0]==X[1] else [(1,2.),(0,1.)] if len(G)==2 else [(i,1.) for i in range(3)]
        for S in range(top%2,top+1,2):
            n=s.basis(X,S)[1]
            if n==0: continue
            R={g:s.permute(X,S,g) for g in G}; irr=[('+',1,[sum(R.values())/len(G)])]
            if len(G)>1: irr.append(('-',1,[sum(parity(g)*R[g] for g in G)/len(G)]))
            if len(G)==6: irr.append(('2',2,[2*sum(rep2(g)[0,0]*R[g] for g in G)/6,2*sum(rep2(g)[1,0]*R[g] for g in G)/6]))
            W=[(f,s.rows(X,S,i)[0]) for i,f in reps]; count=0
            for name,d,P in irr:
                Q=orth(P[0]) if len(G)>1 else sp.eye(n,format='csr'); m=Q.shape[1]; count+=d*m
                if m==0: continue
                qs=[Q]+[p@Q for p in P[1:]]; parts=[]
                for f,g in W:
                    for k,w in g.items():
                        for q in qs:
                            u=trim((w@q).tocsr(),s.ed.dim[k])
                            if u.shape[0]: parts.append((f/len(qs),k,u))
                yield (X,S,name),m,parts,d*(S+1)
            assert count==n
    def sectors(s): return list(itertools.combinations_with_replacement(s.st.S.types,3))
def trim(W,m):
    W.data[abs(W.data)<1e-13]=0; W.eliminate_zeros(); nz=np.diff(W.indptr).reshape(-1,m).sum(1)>0; return W[np.repeat(nz,m)] if not nz.all() else W
@lru_cache(None)
def perm_coeff(js,j12,k12,inv,S):
    """<((k0 k1)k12 k2)S with k_i = j_inv(i) | ((j0 j1)j12 j2)S>"""
    j0,j1,j2=js; ks=tuple(js[i] for i in inv)
    if inv==(0,1,2): return float(j12==k12)
    if inv==(1,0,2): return exchange_sign(j0,j1,j12)*(j12==k12)
    if inv==(0,2,1): return swap(j0,j1,j2,j12,k12,S)
    if inv==(2,0,1): return exchange_sign(j0,j2,k12)*swap(j0,j1,j2,j12,k12,S)                       # (2 0)1 <- (0 2)1
    if inv==(1,2,0): return exchange_sign(j0,j1,j12)*swap(j1,j0,j2,j12,k12,S)                       # (1 2)0 <- (1 0)2
    return exchange_sign(j1,j2,k12)*exchange_sign(j0,j1,j12)*swap(j1,j0,j2,j12,k12,S)               # (2 1)0
