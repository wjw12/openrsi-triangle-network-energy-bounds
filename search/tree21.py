"""21-site tree of the kagome lattice: triangle v=(1,2,3), its neighbours v_i=(i,c_i,d_i), and the triangles beyond c_i, d_i, whose outer pairs have
conserved spin. Arm i = site i, c_i, d_i and the two outer pairs. Counterterm: general operator on the 13-site tree of site i (triangles v, v_i and their
four other neighbours), odd under the inversion at i. K_v = h_v/2 + sum_i h_vi/6 + sum_i Y_i, sum over v of K_v = H, e0 >= (2/3) lowest eigenvalue of K_v.
Spins are twice their value. Side of a 13-site tree: sites 1,2 with pairs p1,p2: (s1 s2)->t, (p1 p2)->u, (t u)->w. Arm = side + site: (w s)->a.
Side types: (0,0,+), (0,0,-), (2,0,0), (2,2,+), (2,2,-): pair spins and sign under the exchange of the two sites with their pairs."""
import itertools, sys, pickle, time
from core import *
MAXCOR=80
TYPES=[(0,0,1),(0,0,-1),(2,0,0),(2,2,1),(2,2,-1)]
def tri(a,b): return range(abs(a-b),a+b+1,2)
def sign(t,u,p,q): return (-1)**((2-t)//2)*(-1)**((p+q-u)//2)
@lru_cache(None)
def side(T):
    """list of (t,u,w)"""
    p,q,s=T; return [(t,u,w) for t in (0,2) for u in tri(p,q) if s==0 or sign(t,u,p,q)==s for w in tri(t,u)]
@lru_cache(None)
def arm(T): return [(t,u,w,a) for t,u,w in side(T) for a in tri(w,1)]
@lru_cache(None)
def star_basis(A,B):
    """13-site tree, side A at v, side B with the site e: J -> list of (arm state of B, side state of A)"""
    out={}
    for y in arm(B):
        for x in side(A):
            for J in tri(y[3],x[2]): out.setdefault(J,[]).append((y,x))
    return out
@lru_cache(None)
def three(j,S,order):
    """legs with spins j. columns: ((0 1)J 2)S; rows: ((o0 o1)J' o2)S for order o. returns row J', column J, matrix"""
    def vec(o):
        P=chain(tuple(j[i] for i in o)); 
        if S not in P: return [],None
        J=[c for c in tri(j[o[0]],j[o[1]]) if S in tri(c,j[o[2]])]; T=P[S][:,:,0].reshape([j[i]+1 for i in o]+[len(J)]); ax=[o.index(i) for i in range(3)]; return J,T.transpose(ax+[3]).reshape(-1,len(J))
    J,V=vec((0,1,2)); K,W=vec(order); return K,J,(W.T@V if J else None)
def inversion(A,B,J):
    """matrix from the basis of (A,B) to that of (B,A): the content of the two sides is exchanged"""
    old=star_basis(A,B)[J]; new={z:i for i,z in enumerate(star_basis(B,A)[J])}; M=np.zeros((len(new),len(old)))
    for n,(y,x) in enumerate(old):                       # ((y e)a x)J, legs y,e,x ; new ((x e)a' y)J
        rows,cols,R=three((y[2],1,x[2]),J,(2,1,0)); c=cols.index(y[3])
        for r,a in enumerate(rows): M[new[(x+(a,),y[:3])],n]=R[r,c]
    return M
PAIRS=list(itertools.product(TYPES,repeat=2)); KEYS=[((A,B),J) for A,B in PAIRS for J in sorted(star_basis(A,B))]
INV={((A,B),J):inversion(A,B,J) for (A,B),J in KEYS}
def project(Y):
    Y={k:(v+v.T)/2 for k,v in Y.items()}
    return {((A,B),J):(Y[(A,B),J]-INV[(B,A),J]@Y[(B,A),J]@INV[(B,A),J].T)/2 for (A,B),J in KEYS}
def energy():
    """(h_v+h_v')/6 on the 13-site tree"""
    out={}
    for (A,B),J in KEYS:
        b=star_basis(A,B)[J]; H=np.zeros((len(b),)*2); groups={}
        for i,(y,x) in enumerate(b): groups.setdefault((y[:2],x[:2]),[]).append(i)
        for ((tb,ub),(ta,ua)),ix in groups.items():
            js=(tb,ub,1,ta,ua); sh=[j+1 for j in js]; V=[]
            for i in ix:
                y,x=b[i]; V.append(np.einsum('abw,wsc,dex,cxm->absdem',cgt(tb,ub,y[2]),cgt(y[2],1,y[3]),cgt(ta,ua,x[2]),cgt(y[3],x[2],J),optimize=True)[...,0].ravel())
            V=np.array(V).T; assert abs(V.T@V-np.eye(len(ix))).max()<1e-10
            h=ss(js,0,2)+ss(js,2,3)+np.eye(len(V))*((-.75 if tb==0 else .25)+(-.75 if ta==0 else .25)); H[np.ix_(ix,ix)]=V.T@h@V/6
        out[(A,B),J]=H
    return out
@lru_cache(None)
def recouple(i,ai,tj,uj,tk,uk,S):
    """columns: arms in order 1,2,3, ((a1 a2)J12 a3)S with a=((t u)w s); rows: ((a_i ((s_j s_k)t',(t_j t_k)u')w')J (u_j u_k)U)S for the 13-site tree of site i (j<k the other arms)"""
    legs=(ai,tj,uj,1,tk,uk,1); n=[l+1 for l in legs]; cols=[]; V=[]; rows=[]; W=[]
    A=[(w,a) for w in tri(tj,uj) for a in tri(w,1)]; B=[(w,a) for w in tri(tk,uk) for a in tri(w,1)]
    ta={(w,a):np.einsum('tuw,wsa->tusa',cgt(tj,uj,w),cgt(w,1,a)) for w,a in A}; tb={(w,a):np.einsum('tuw,wsa->tusa',cgt(tk,uk,w),cgt(w,1,a)) for w,a in B}
    for x in A:
        for y in B:
            a=[x[1],y[1]]; a.insert(i,ai)
            for J in tri(a[0],a[1]):
                if S not in tri(J,a[2]): continue
                c=np.einsum('abJ,Jc->abc',cgt(a[0],a[1],J),cgt(J,a[2],S)[:,:,0]); c=np.moveaxis(c,i,0)
                V.append(np.einsum('iab,tusa,vwrb->ituSvwr'.replace('S','s'),c,ta[x],tb[y],optimize=True).ravel()); cols.append((x,y,J))
    for t in (0,2):
        for u in tri(tj,tk):
            for w in tri(t,u):
                C=np.einsum('srt,Tvu,tuw->sTrvw',cgt(1,1,t),cgt(tj,tk,u),cgt(t,u,w),optimize=True)     # s_j t_j s_k t_k
                for J in tri(ai,w):
                    for U in tri(uj,uk):
                        if S not in tri(J,U): continue
                        W.append(np.einsum('iwJ,xyU,JU,sTrvw->iTxsvyr',cgt(ai,w,J),cgt(uj,uk,U),cgt(J,U,S)[:,:,0],C,optimize=True).ravel()); rows.append((t,u,w,J,U))
    if not cols: assert not rows; return rows,cols,None
    M=np.array(W)@np.array(V).T; assert M.shape[0]==M.shape[1] and abs(M@M.T-np.eye(len(M))).max()<1e-9; return rows,cols,M
S3=list(itertools.permutations(range(3))); r3=3**.5/2
def rep2(p):
    B=np.array([[2,-1,-1],[0,1,-1]])/np.sqrt([[6],[2]]); M=np.zeros((3,3))
    for i in range(3): M[p[i],i]=1
    return B@M@B.T
def parity(p): return round(np.linalg.det(np.eye(3)[list(p)]))
def full_basis(T,S):
    out=[]
    for x in arm(T[0]):
        for y in arm(T[1]):
            for J in tri(x[3],y[3]):
                for z in arm(T[2]):
                    if S in tri(J,z[3]): out.append((x,y,z,J))
    return out
def permutation(basis,index,g,S):
    """arm i goes to position g[i]; sparse columns"""
    from scipy.sparse import csc_matrix
    r=[];c=[];v=[]; inv=[g.index(i) for i in range(3)]
    for n,b in enumerate(basis):
        rows,cols,R=three((b[0][3],b[1][3],b[2][3]),S,tuple(inv)); k=cols.index(b[3])
        for i,J in enumerate(rows):
            if abs(R[i,k])>1e-14: r.append(index[(b[inv[0]],b[inv[1]],b[inv[2]],J)]); c.append(n); v.append(R[i,k])
    return csc_matrix((v,(r,c)),shape=(len(basis),)*2)
def orth(P):
    """orthonormal basis of the range of a sparse projector, block by block, as a sparse matrix"""
    from scipy.sparse import csc_matrix; from scipy.sparse.csgraph import connected_components
    P=(P+P.T)/2; n,l=connected_components(abs(P)>1e-12); r=[];c=[];v=[]; o=0; ix=[[] for _ in range(n)]
    for i,k in enumerate(l): ix[k].append(i)
    P=P.tocsr()
    for I in ix:
        w,u=np.linalg.eigh(P[I][:,I].toarray()); assert np.all((abs(w)<1e-9)|(abs(w-1)<1e-9)); u=u[:,w>.5]
        for a in range(u.shape[1]):
            for i,x in zip(I,u[:,a]):
                if abs(x)>1e-14: r.append(i); c.append(o); v.append(x)
            o+=1
    return csc_matrix((v,(r,c)),shape=(P.shape[0],o))
def cluster_map(T,S,basis,index,i):
    """groups for the 13-site tree of site i: (key, spectators) -> sparse rows (state of the tree, column, value)"""
    j,k=[x for x in range(3) if x!=i]; g={}; pos={key:{z:n for n,z in enumerate(star_basis(*key[0])[key[1]])} for key in KEYS if key[0][1]==T[i]}
    armi={}
    for x in arm(T[i]): armi.setdefault(x[3],[]).append(x)
    lab=lambda Q:sorted({(t,u) for t,u,w in side(Q)})
    for tj,uj in lab(T[j]):
        for tk,uk in lab(T[k]):
            for ai,xs in armi.items():
                rows,cols,M=recouple(i,ai,tj,uj,tk,uk,S)
                if M is None: continue
                p=max(tj,tk),min(tj,tk)
                for x in xs:
                    ci=[]
                    for (wj,aj),(wk,ak),J in cols:
                        s=[(tj,uj,wj,aj),(tk,uk,wk,ak)]; s.insert(i,x); ci.append(index[(s[0],s[1],s[2],J)])
                    for r,(t,u,w,J,U) in enumerate(rows):
                        e=0 if tj!=tk else sign(t,u,tj,tk); A=p+(e,); f=-1. if tj<tk and t==0 else 1.
                        key=((A,T[i]),J); q=g.setdefault((key,(tj,uj,tk,uk,U)),([],[],[])); m=pos[key][(x,(t,u,w))]
                        for c,z in zip(ci,M[r]):
                            if abs(z)>1e-13: q[0].append(m); q[1].append(c); q[2].append(f*z)
    return g
def blocks(verbose=True,select=None):
    from scipy.sparse import csc_matrix
    out=[]; t0=time.time()
    for T in itertools.combinations_with_replacement(TYPES,3):
        if select and T not in select: continue
        G=[g for g in S3 if all(T[i]==T[g[i]] for i in range(3))]; orbits=6//len(G); two=2**sum(x==(2,0,0) for x in T)
        smax=sum(max(x[3] for x in arm(q)) for q in T)
        for S in range(smax%2,smax+1,2):
            basis=full_basis(T,S)
            if not basis: continue
            index={b:i for i,b in enumerate(basis)}; R={g:permutation(basis,index,g,S) for g in G}
            irr=[('+',1,[sum(R[g] for g in G)/len(G)])]
            if len(G)>1: irr.append(('-',1,[sum(parity(g)*R[g] for g in G)/len(G)]))
            if len(G)==6:
                P=2*sum(rep2(g)[0,0]*R[g] for g in G)/6; C=2*sum(rep2(g)[1,0]*R[g] for g in G)/6; irr.append(('2',2,[P,C]))
            reps=[(0,3.)] if len(G)==6 else ([(i,2.) for i in range(3) if [T.count(T[i])==2][0]][:1]+[(i,1.) for i in range(3) if T.count(T[i])==1] if len(G)==2 else [(i,1.) for i in range(3)])
            maps=[(f,cluster_map(T,S,basis,index,i)) for i,f in reps]; count=0
            for name,d,P in irr:
                Q=orth(P[0]); n=Q.shape[1]; count+=d*n
                if n==0: continue
                rows=[Q]+[p@Q for p in P[1:]]; parts=[]
                for f,g in maps:
                    for (key,sp),(r,c,v) in g.items():
                        m=len(star_basis(*key[0])[key[1]]); M=csc_matrix((v,(r,c)),shape=(m,len(basis)))
                        for q in rows:
                            z=(M@q).tocsc(); z.eliminate_zeros(); col=np.where(np.diff(z.indptr)>0)[0]
                            if len(col): parts.append((key,f/len(rows),col,z[:,col].toarray(),(f,sp[:4])))
                b=Block((T,S,name),n,parts); merge(b); b.w=orbits*two*d*(S+1); out.append(b)
            assert count==len(basis),(T,S,count,len(basis))
        if verbose: print('sector',T,'blocks',sum(b.name[0]==T for b in out),'largest',max(b.n for b in out if b.name[0]==T),'%.0fs'%(time.time()-t0),flush=True)
    return out
def merge(b):
    """parts with the same spectator labels are stacked: (columns, G, [(key, factor, first row, last row)])"""
    g={}
    for key,f,c,G,lab in b.parts: g.setdefault(lab,[]).append((key,f,c,G))
    b.groups=[]
    for q in g.values():
        cols=np.unique(np.concatenate([z[2] for z in q])); M=np.zeros((sum(len(z[3]) for z in q),len(cols))); o=0; rows=[]
        for key,f,c,G in q: M[o:o+len(G),np.searchsorted(cols,c)]=G; rows.append((key,f,o,o+len(G))); o+=len(G)
        b.groups.append((cols,M,rows))
    del b.parts
class Tree(Problem):
    def matrix(s,b,Z):
        K=np.zeros((b.n,b.n))
        for c,G,rows in b.groups:
            T=np.empty_like(G)
            for key,f,i,j in rows: T[i:j]=f*(Z[key]@G[i:j])
            K[np.ix_(c,c)]+=G.T@T
        return (K+K.T)/2
    def penalty(s,x,E,mult,sig):
        Y=s.unvec(x); Z={k:s.h[k]+Y[k] for k in s.keys}; g={k:np.zeros_like(s.h[k]) for k in s.keys}; v=0; tr=0; s.new=[]
        for b,L in zip(s.B,mult):
            K=s.matrix(b,Z)*s.scale; K[np.diag_indices(b.n)]-=E
            if L is not None: K-=(L*(1/sig))@L.T
            if sl.lapack.dpotrf(K,lower=1)[1]==0: s.new.append(None); continue
            w,u=sl.eigh(K,subset_by_value=[-np.inf,0],driver='evr',check_finite=False) if b.n>150 else np.linalg.eigh(K); k=np.searchsorted(w,0)
            if k==0: s.new.append(None); continue
            d=-w[:k]; u=u[:,:k]; v+=sig/2*np.sum(d*d); tr+=sig*d.sum(); W=u*np.sqrt(sig*d); s.new.append(W)
            for c,G,rows in b.groups:
                q=G@W[c]
                for key,f,i,j in rows: g[key]-=f*s.scale*(q[i:j]@q[i:j].T)
        return v,tr,g
def work(conn,path,part):
    """one process: keeps its blocks and their multipliers"""
    P=pickle.load(open(path,'rb')); P.B=[P.B[i] for i in part]; mult=[None]*len(P.B)
    while True:
        m=conn.recv()
        if m[0]=='f': v,tr,g=P.penalty(m[1],m[2],mult,m[3]); conn.send((v,tr,P.vec(g)))
        elif m[0]=='low': conn.send(P.low(m[1]))
        elif m[0]=='keep': mult=list(P.new); conn.send(sum(L is not None for L in mult))
        elif m[0]=='get': conn.send([(b.name,L) for b,L in zip(P.B,mult)])
        elif m[0]=='set': mult=[m[1].get(b.name) for b in P.B]; conn.send(None)
        else: return
class Pool:
    def __init__(s,path,n=2):
        import multiprocessing as mp; ctx=mp.get_context('spawn'); P=pickle.load(open(path,'rb')); s.P=P; cost=[b.n**3+sum(G.shape[0]*G.shape[1]**2 for _,G,_ in b.groups) for b in P.B]; load=[0]*n; part=[[] for _ in range(n)]
        for i in np.argsort(cost)[::-1]: k=int(np.argmin(load)); part[k].append(int(i)); load[k]+=cost[i]
        s.w=[]
        for p in part: a,b=ctx.Pipe(); q=ctx.Process(target=work,args=(b,path,p),daemon=True); q.start(); s.w.append(a)
        P.B=None
    def ask(s,*m):
        for w in s.w: w.send(m)
        return [w.recv() for w in s.w]
    def solve(s,x,save,sig=1e3,rounds=20,inner=200,limit=3000,grow=2.,E=None,mult=None,tol=2e-7):
        P=s.P; t=time.time(); pr=lambda z:P.vec(P.project(P.unvec(z))); x=pr(x); best=min(s.ask('low',x))[0]; E=best if E is None else E; print('start',best,'%.0fs'%(time.time()-t),flush=True); n=[0]
        if mult: s.ask('set',mult)
        for r in range(rounds):
            def fun(z):
                y=pr(z[:-1]); o=s.ask('f',y,z[-1],sig); v=sum(q[0] for q in o); tr=sum(q[1] for q in o); g=pr(sum(q[2] for q in o)); n[0]+=1
                if n[0]%25==0: print('   ',n[0],'E %.6f f %.6f trace %.5f |g| %.1e %.0fs'%(z[-1],v-z[-1],tr,np.linalg.norm(g),time.time()-t),flush=True)
                return v-z[-1],np.append(g,tr-1)
            q=minimize(fun,np.append(x,E),jac=True,method='L-BFGS-B',options=dict(maxiter=inner,maxcor=MAXCOR,ftol=1e-15,gtol=1e-6)); fun(q.x); a=s.ask('keep')
            x=pr(q.x[:-1]); E=q.x[-1]; low,name=min(s.ask('low',x)); best=max(best,low)
            print('round %d sig %.1e E %.7f f %.7f bound %.7f at %s |grad| %.1e its %d active %d %.0fs'%(r,sig,E,-q.fun,low,name,np.linalg.norm(q.jac),q.nit,sum(a),time.time()-t),flush=True)
            pickle.dump(dict(e=low,x=x,E=E,sig=sig,mult={k:L for o in s.ask('get') for k,L in o if L is not None}),open(save+'.run','wb'))
            if low>=best: pickle.dump(dict(e=low,x=x),open(save,'wb'))
            if E-low<tol or time.time()-t>limit: break
            sig*=grow
        for w in s.w: w.send(('stop',))
        return x,best
def problem(select=None,verbose=True): return Tree(blocks(verbose,select),energy(),project,2/3)
if __name__=='__main__':
    # tree21.py build | tree21.py run seconds save.pkl [start.pkl] [sig]
    if sys.argv[1]=='build':
        import tree21; P=tree21.problem(); print('blocks',len(P.B),'largest',max(b.n for b in P.B),'states',sum(b.n*b.w for b in P.B),'of',2**21,'parameters (before symmetry)',P.size,'maps %.0f MB'%(sum(G.nbytes for b in P.B for _,G,_ in b.groups)/1e6),flush=True)
        print('no counterterms',P.low(np.zeros(P.size))); pickle.dump(P,open('tree21_problem.pkl','wb'))
    else:
        Q=Pool('tree21_problem.pkl'); z=pickle.load(open(sys.argv[4],'rb')) if len(sys.argv)>4 else {}
        Q.solve(z.get('x',np.zeros(Q.P.size)),sys.argv[3],inner=int(sys.argv[6]) if len(sys.argv)>6 else 200,grow=float(sys.argv[7]) if len(sys.argv)>7 else 2.,limit=float(sys.argv[2]),E=z.get('E'),mult=z.get('mult'),sig=float(sys.argv[5]) if len(sys.argv)>5 else z.get('sig',1e3))
