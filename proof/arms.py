"""Branches ("arms") of the tree of triangles with a reduced number of states, and the maps between them.
Arm: types (conserved labels), for each type the number of multiplets of every spin, reduced matrix elements of the first site.
Map: a trace-preserving, completely positive, rotation-invariant map from one arm to another, data[x][J] = [(z,Jz,U,tag,matrix)]: |x,J,.> = sum |z,Jz> x |environment tag,U>.
grow(V) = first site s and two arms V behind it. A level is a pair (V, E) with E: grow(V) -> V; see THEOREM.md."""
import itertools, numpy as np
from racah import *
class Arm:
    def __init__(s,dim,root,name=None): s.dim,s.root,s.name=dim,root,name; s.types=list(dim)
    def states(s,x): return sum(m*(J+1) for J,m in s.dim[x].items())
class Map:
    def __init__(s,src,dst,data): s.src,s.dst,s.data=src,dst,data
    def check(s):
        e=0
        for x in s.data:
            for J,L in s.data[x].items(): e=max(e,abs(sum(M.T@M for *_,M in L)-np.eye(s.src.dim[x][J])).max())
        assert e<1e-10,e; return s
    def compress(s):
        """fewest environment states: for every z and U a unitary change of the environment"""
        out={}
        for x,D in s.data.items():
            g={}
            for J,L in D.items():
                for z,Jz,U,t,M in L: g.setdefault((z,U),{}).setdefault(t,{})
                for z,Jz,U,t,M in L: q=g[z,U][t]; q[Jz,J]=q.get((Jz,J),0)+M
            out[x]={J:[] for J in D}
            for (z,U),T in g.items():
                ks=sorted({k for q in T.values() for k in q}); sh={k:(s.dst.dim[z][k[0]],s.src.dim[x][k[1]]) for k in ks}
                A=np.array([np.concatenate([(q[k] if k in q else np.zeros(sh[k])).ravel() for k in ks]) for q in T.values()]); u,v,w=np.linalg.svd(A,full_matrices=False)
                for i in range(len(v)):
                    if v[i]<1e-11: continue
                    r=v[i]*w[i]; o=0
                    for k in ks:
                        n=sh[k][0]*sh[k][1]; M=r[o:o+n].reshape(sh[k]); o+=n
                        if abs(M).max()>1e-13: out[x][k[1]].append((z,k[0],U,i,np.where(abs(M)>1e-14,M,0)))
        return Map(s.src,s.dst,out)
def exchange_sign(j1,j2,w): return ph(j1+j2-w)
class Side:
    """two arms of the same level: types (x1,x2,sign), x1 before x2 in the order of types; sign 0 for different types, else parity under exchange"""
    def __init__(s,V):
        s.V=V; o={x:i for i,x in enumerate(V.types)}; s.order=o; s.dim={}; s.un={}; s.sym={}
        for x1,x2 in itertools.combinations_with_replacement(V.types,2):
            un={}
            for j1,m1 in V.dim[x1].items():
                for j2,m2 in V.dim[x2].items():
                    for w in tri(j1,j2): un.setdefault(w,[]).extend((j1,a,j2,b) for a in range(m1) for b in range(m2))
            for sg in ((0,) if x1!=x2 else (1,-1)):
                A=(x1,x2,sg); s.un[A]=un; s.dim[A]={}; s.sym[A]={}
                for w,L in sorted(un.items()):
                    if sg==0: Q=np.eye(len(L))
                    else:
                        ix={q:i for i,q in enumerate(L)}; c=[]
                        for i,(j1,a,j2,b) in enumerate(L):
                            k=ix[j2,b,j1,a]; f=sg*exchange_sign(j1,j2,w); v=np.zeros(len(L))
                            if k==i:
                                if f==1: v[i]=1; c.append(v)
                            elif i<k: v[i]=.5**.5; v[k]=f*.5**.5; c.append(v)
                        Q=np.array(c).T if c else np.zeros((len(L),0))
                    if Q.shape[1]: s.dim[A][w]=Q.shape[1]; s.sym[A][w]=Q
                if not s.dim[A]: del s.dim[A],s.sym[A],s.un[A]
        s.types=list(s.dim)
    def spins(s):
        """scalar product of the two first sites, and reduced matrix elements of their sum"""
        V=s.V; s.dot={}; s.tot={}
        for A in s.types:
            x1,x2,sg=A; L=s.un[A]; R1,R2=V.root[x1],V.root[x2]; s.dot[A]={}; s.tot[A]={}
            for w,Q in s.sym[A].items():
                D=np.zeros((len(L[w]),)*2)
                for i,(j1,a,j2,b) in enumerate(L[w]):
                    for k,(q1,c,q2,d) in enumerate(L[w]):
                        if (j1,q1) in R1 and (j2,q2) in R2: D[i,k]=ph(q1+j2+w)*sixj(w,j2,j1,2,q1,q2)*R1[j1,q1][a,c]*R2[j2,q2][b,d]
                s.dot[A][w]=Q.T@D@Q
                for v,P in s.sym[A].items():
                    if abs(v-w)>2 or v+w<2: continue
                    D=np.zeros((len(L[w]),len(L[v])))
                    for i,(j1,a,j2,b) in enumerate(L[w]):
                        for k,(q1,c,q2,d) in enumerate(L[v]):
                            if j2==q2 and b==d and (j1,q1) in R1: D[i,k]+=ph(j1+j2+v+2)*sqrt((w+1)*(v+1))*sixj(j1,w,j2,v,q1,2)*R1[j1,q1][a,c]
                            if j1==q1 and a==c and (j2,q2) in R2: D[i,k]+=ph(j1+q2+w+2)*sqrt((w+1)*(v+1))*sixj(j2,w,j1,v,q2,2)*R2[j2,q2][b,d]
                    s.tot[A][w,v]=Q.T@D@P
        return s
def grow(V,side=None):
    """arm s + two arms V; states of spin J: list of (w,i) = state i of the side with spin w"""
    S=side or Side(V); dim={}; root={}; st={}
    for A in S.types:
        st[A]={}
        for w,m in S.dim[A].items():
            for J in tri(w,1): st[A].setdefault(J,[]).extend((w,i) for i in range(m))
        dim[A]={J:len(L) for J,L in sorted(st[A].items())}; root[A]={}
        for J,L in st[A].items():
            for K,N in st[A].items():
                if abs(J-K)>2 or J+K<2: continue
                M=np.zeros((len(L),len(N)))
                for i,(w,a) in enumerate(L):
                    for k,(v,b) in enumerate(N):
                        if (w,a)==(v,b): M[i,k]=ph(w+1+J+2)*sqrt((J+1)*(K+1))*sixj(1,J,w,K,1,2)*sqrt(1.5)
                if abs(M).max()>1e-14: root[A][J,K]=M
    G=Arm(dim,root); G.side=S; G.st=st; return G
def pairmap(M,S,T):
    """the map M on both arms of a side: S = Side(M.src), T = Side(M.dst). data[A][w] = [(A',w',U,tag,matrix)]"""
    out={}
    for A in S.types:
        x1,x2,sg=A; out[A]={}
        for w,Q in S.sym[A].items():
            L=S.un[A][w]; acc={}; blocks={}
            for i,(j1,a,j2,b) in enumerate(L): blocks.setdefault((j1,j2),[]).append(i)
            for (j1,j2),ii in blocks.items():
                for z1,p1,U1,t1,M1 in M.data[x1][j1]:
                    for z2,p2,U2,t2,M2 in M.data[x2][j2]:
                        K=np.kron(M1,M2); fl=T.order[z1]>T.order[z2]; B=(z2,z1) if fl else (z1,z2)
                        for v in tri(p1,p2):
                            for U in tri(U1,U2):
                                c=nine(p1,U1,p2,U2,j1,j2,v,U,w)
                                if abs(c)<1e-14: continue
                                for sn in ((0,) if z1!=z2 else (1,-1)):
                                    Ap=B+(sn,)
                                    if Ap not in T.sym or v not in T.sym[Ap]: continue
                                    acc.setdefault((Ap,v,U,(fl,t1,U1,t2,U2)),[]).append((p1,p2,ii,c*K,fl))
            res=[]
            for (Ap,v,U,tag),E in acc.items():
                ix=T.pos(Ap,v); D=np.zeros((len(ix),len(L)))
                for p1,p2,ii,K,fl in E:
                    m1=T.V.dim[Ap[1] if fl else Ap[0]][p1]; m2=T.V.dim[Ap[0] if fl else Ap[1]][p2]
                    r=[ix[(p2,b,p1,a) if fl else (p1,a,p2,b)] for a in range(m1) for b in range(m2)]; D[np.ix_(r,ii)]+=K*(exchange_sign(p1,p2,v) if fl else 1.)
                D=T.sym[Ap][v].T@D@Q
                if abs(D).max()>1e-14: res.append((Ap,v,U,tag,D))
            out[A][w]=res
    return Map(S,T,out).compress().check()
def _pos(s,A,w):
    if not hasattr(s,'_p'): s._p={}
    if (A,w) not in s._p: s._p[A,w]={q:i for i,q in enumerate(s.un[A][w])}
    return s._p[A,w]
Side.pos=_pos
def grow_map(PM,GS,GT):
    """1_s x PM: grow(src) -> grow(dst)"""
    out={}
    for A in GS.types:
        out[A]={}
        for J,L in GS.st[A].items():
            acc={}; cols={}
            for i,(w,a) in enumerate(L): cols.setdefault(w,[]).append(i)
            for w,ii in cols.items():
                for B,v,U,t,M in PM.data[A][w]:
                    for Jp in tri(v,1):
                        c=swap(v,U,1,w,Jp,J)
                        if abs(c)<1e-14: continue
                        D=acc.setdefault((B,Jp,U,t),np.zeros((GT.dim[B][Jp],len(L)))); rr=[k for k,(q,_) in enumerate(GT.st[B][Jp]) if q==v]; D[np.ix_(rr,ii)]+=c*M
            out[A][J]=[k+(D,) for k,D in acc.items()]
    return Map(GS,GT,out).compress().check()
def compose(L,M):
    """L after M"""
    out={}
    for x in M.src.types:
        out[x]={}
        for J,E in M.data[x].items():
            acc={}
            for y,Jy,U1,t1,A in E:
                for z,Jz,U2,t2,B in L.data[y][Jy]:
                    for U in tri(U1,U2):
                        c=assoc(Jz,U2,U1,Jy,U,J)
                        if abs(c)<1e-14: continue
                        k=(z,Jz,U,(y,t1,U1,t2,U2)); acc[k]=acc.get(k,0)+c*B@A
            out[x][J]=[k+(D,) for k,D in acc.items()]
    return Map(M.src,L.dst,out).compress().check()
def spin_root(j): return {(j,j):np.array([[sqrt(j*(j+2)*(j+1)/4)]])}
SPIN=Arm({'s':{1:1}},{'s':spin_root(1)},'site')
def pair_level(d):
    """V = site + pair behind it: label p = 0 (singlet) or 1 (triplet); a triplet keeps d states (spin (d-1)/2, the rest is traced out)"""
    k=d-1; G=grow(SPIN); dim={0:{1:1},1:{J:1 for J in tri(k,1)}}; root={0:{(1,1):spin_root(1)[1,1]},1:{}}
    for J in tri(k,1):
        for K in tri(k,1):
            if J+K>=2: root[1][J,K]=np.array([[ph(k+1+J+2)*sqrt((J+1)*(K+1))*sixj(1,J,k,K,1,2)*sqrt(1.5)]])
    V=Arm(dim,root,'pair%d'%d); D={}
    for A in G.types:
        D[A]={}
        for J,L in G.st[A].items():
            (w,_),=L; q={}
            if w==0: D[A][J]=[(0,J,0,0,np.eye(1))]
            else: D[A][J]=[(1,Jp,2-k,0,np.array([[swap(k,2-k,1,2,Jp,J)]])) for Jp in tri(k,1) if ok(Jp,2-k,J)]
    L=Map(G,V,D).check(); M={}                                     # M: V -> site
    for p in (0,1): M[p]={J:[('s',1,k if p else 0,0,np.eye(1)*(exchange_sign(k,1,J) if p else 1))] for J in dim[p]}
    M=Map(V,SPIN,M).check(); GV=grow(V); PM=pairmap(M,GV.side,G.side); return V,GV,compose(L,grow_map(PM,GV,G))
def with_site(R):
    """V = site x R; states of spin J: list of (w,i); type names of R"""
    dim={}; root={}; st={}
    for A,D in R.items():
        st[A]={}
        for w,m in D.items():
            for J in tri(w,1): st[A].setdefault(J,[]).extend((w,i) for i in range(m))
        dim[A]={J:len(L) for J,L in sorted(st[A].items())}; root[A]={}
        for J,L in st[A].items():
            for K,N in st[A].items():
                if abs(J-K)>2 or J+K<2: continue
                M=np.zeros((len(L),len(N)))
                for i,x in enumerate(L):
                    for k,y in enumerate(N):
                        if x==y: M[i,k]=ph(x[0]+1+J+2)*sqrt((J+1)*(K+1))*sixj(1,J,x[0],K,1,2)*sqrt(1.5)
                if abs(M).max()>1e-14: root[A][J,K]=M
    G=Arm(dim,root); G.st=st; G.R=R; return G
class Rest:
    """R as a target or source of maps: types and multiplicities, no order of arms"""
    def __init__(s,dim): s.dim=dim; s.types=list(dim)
class Level:
    """V = site x R and P: Side(V) -> R, the map that discards the outermost layer. E = 1_site x P"""
    def __init__(s,R,P=None):
        s.R=Rest(R); s.V=with_site(R); s.side=Side(s.V); s.GV=grow(s.V,s.side); s.P=P
    def finish(s): s.E=grow_map(s.P,s.GV,s.V); return s
def level0():
    """the bare site; nothing is known about what is behind it"""
    s=Level({'-':{0:1}}); s.P=Map(s.side,s.R,{X:{w:[('-',0,w,0,np.eye(m))] for w,m in D.items()} for X,D in s.side.dim.items()}).check(); return s.finish()
def lift(M,V,W):
    """1_site x M for a map M: R -> R', V = with_site(R), W = with_site(R')"""
    return grow_map(M,V,W)
def level1(d):
    """R = pair behind the site: label 0 (singlet) or 1 (triplet), of which d states are kept"""
    s=Level({0:{0:1},1:{d-1:1}}); G=Side(SPIN); s.discard=Map(s.R,Rest({'-':{0:1}}),{0:{0:[('-',0,0,0,np.eye(1))]},1:{d-1:[('-',0,d-1,0,np.eye(1))]}})   # R -> nothing
    L=Map(G,s.R,{('s','s',-1):{0:[(0,0,0,0,np.eye(1))]},('s','s',1):{2:[(1,d-1,3-d,0,np.eye(1))]}}).check()
    one=Level({'-':{0:1}}); lp=lift(s.discard,s.V,one.V)           # V -> bare site
    G2=one.side; ren=Map(G2,s.R,{('-','-',-1):L.data['s','s',-1],('-','-',1):L.data['s','s',1]}); s.P=compose(ren,pairmap(lp,s.side,G2)); return s.finish()
def exact(l):
    """next level with nothing discarded: R' = Side(V)"""
    new=Level(l.side.dim); I=Map(l.side,new.R,{X:{w:[(X,w,0,0,np.eye(m))] for w,m in D.items()} for X,D in l.side.dim.items()}); new.L=I; new.M=Map(new.R,l.R,l.P.data); new.P=compose(I,pairmap(lift(new.M,new.V,l.V),new.side,l.side)); return new.finish()
def refine(l,keep):
    """next level: R' = L(Side(V)), L = P with part of the environment kept: R' = R x (kept environment).
    keep(X,z,U,t) = (label, k): label is a conserved label (it may depend on X, z only); the environment multiplet (U,t) keeps a spin k <= U (k = U: exactly, coherent with
    the others; otherwise U = (k, U-k) and the second part is traced out); k = None: nothing is kept"""
    acc={}; st={}
    for X in l.side.types:
        for w,E in l.P.data[X].items():
            for z,Jz,U,t,A in E:
                lab,k=keep(X,z,U,t); zz=(z,lab); ent=[]
                if k is None: ent=[(Jz,U,('x',X,t),(Jz,None),1.)]
                else:
                    for J in tri(Jz,k):
                        c=assoc(Jz,k,U-k,U,J,w) if False else (assoc(Jz,k,U-k,J,U,w) if ok(J,U-k,w) and ok(Jz,k,J) else 0.)
                        if abs(c)>1e-14: ent.append((J,U-k,('k',X if k<U else '',t if k<U else 0),(Jz,(k,t)),c))
                for J,Ud,tag,src,c in ent:
                    L=st.setdefault(zz,{}).setdefault(J,[]); new=[src+(i,) for i in range(l.R.dim[z][Jz])]
                    for q in new:
                        if q not in L: L.append(q)
                    acc.setdefault((X,w),[]).append((zz,J,Ud,tag,new,c*A))
    R={z:{J:len(L) for J,L in sorted(D.items())} for z,D in st.items()}; new=Level(R); out={X:{w:[] for w in l.side.dim[X]} for X in l.side.types}
    for (X,w),E in acc.items():
        g={}
        for zz,J,Ud,tag,rows,A in E:
            D=g.setdefault((zz,J,Ud,tag),np.zeros((R[zz][J],l.side.dim[X][w]))); D[[st[zz][J].index(q) for q in rows]]+=A
        out[X][w]=[k+(D,) for k,D in g.items()]
    L=Map(l.side,new.R,out).check(); Mdata={}
    for zz,D in st.items():
        Mdata[zz]={}
        for J,S in D.items():
            q={}
            for n,(Jz,e,i) in enumerate(S): A=q.setdefault((zz[0],Jz,0 if e is None else e[0],e),np.zeros((l.R.dim[zz[0]][Jz],len(S)))); A[i,n]=1
            Mdata[zz][J]=[k+(A,) for k,A in q.items()]
    M=Map(new.R,l.R,Mdata).check(); new.P=compose(L,pairmap(lift(M,new.V,l.V),new.side,l.side)); new.L,new.M=L,M
    difference(compose(M,L),l.P); return new.finish()
def difference(A,B):
    """two maps are equal: compare their matrices of overlaps (Choi matrices)"""
    def choi(F):
        out={}
        for x in F.data:
            g={}
            for J,E in F.data[x].items():
                for z,Jz,U,t,M in E: g.setdefault((z,U,t),{})[Jz,J]=M
            for (z,U,t),q in g.items():
                for k1,M1 in q.items():
                    for k2,M2 in q.items(): c=out.setdefault((x,z,U,k1,k2),0); out[x,z,U,k1,k2]=c+np.einsum('ab,cd->abcd',M1,M2)
        return out
    a,b=choi(A),choi(B); e=max([abs(a.get(k,0)-b.get(k,0)).max() for k in set(a)|set(b)]); assert e<1e-9,e
OPT={'all':lambda X,z,U,t:(X,U),'half':lambda X,z,U,t:(X,min(U,1)),'labels':lambda X,z,U,t:(X[:2],None),'signlabels':lambda X,z,U,t:(X,None),'nothing':lambda X,z,U,t:('',None),'halfmerge':lambda X,z,U,t:(X[:2],min(U,1))}
def flat(x):
    if x=='-': return 0
    """number of triplets among the outer pairs of a type"""
    return sum(map(flat,x[:2])) if isinstance(x,tuple) else x
OPT.update({'q1':lambda X,z,U,t:(int(sum(X[:2])>=1),None),'q2':lambda X,z,U,t:(int(sum(X[:2])==2),None),'qe':lambda X,z,U,t:(int(X[0]!=X[1]),None),
 'c2':lambda X,z,U,t:(int(flat(X)>=2),None),'c3':lambda X,z,U,t:(int(flat(X)>=3),None),'c23':lambda X,z,U,t:((flat(X)>=2)+(flat(X)>=3)+0,None),'par':lambda X,z,U,t:(flat(X)%2,None),
 'n00':lambda X,z,U,t:(int((0,0) in (X[0][:2],X[1][:2])),None),'minus':lambda X,z,U,t:(int(-1 in (X[0][2],X[1][2])),None)})
PART={'1':lambda n:int(n>=1),'2':lambda n:int(n==2),'e':lambda n:n%2,'a':lambda n:n,'0':lambda n:0}
for _a in PART:
    for _b in PART: OPT['b'+_a+_b]=lambda X,z,U,t,f=PART[_a],g=PART[_b]:((f,g)[z](sum(X[:2])),None)
def make(spec):
    """'1,all,labels': level1(1), then refine with the given options"""
    q=spec.split(','); l=level1(int(q[0])) if q[0]!='0' else level0()
    for o in q[1:]: l=exact(l) if o=='exact' else refine(l,OPT[o])
    return l
if __name__=='__main__':
    for sp in ('1','2','3','1,exact','1,all','1,half','1,labels','2,exact','2,all','2,half','2,labels','3,exact','3,half','3,labels','1,labels,labels','1,half,labels','1,half,half'):
        l=make(sp); print(sp,'types',len(l.V.types),[l.V.states(x) for x in l.V.types],'sides',len(l.side.types),'largest',max(sum(m*(w+1) for w,m in D.items()) for D in l.side.dim.values()),flush=True)
