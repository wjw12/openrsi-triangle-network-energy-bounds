"""Edge tree in which the number d of states kept for an outer triplet depends on the number n of triplets among the outer pairs of the star (n is the same for all three choices
of the special arm, so the average over the arms stays exact). keep = 'd0d1d2...': digit n is d for stars with n triplets, non-increasing. depth 1: 13 sites, depth 2: 29 sites."""
import sys, os, time, pickle
from cluster import *; from solver import *; import solver
def cross(d1,d2):
    """Side(V_1(d1)) -> R_1(d2): the pair behind the site from the first sites of two arms"""
    a,b=level1(d1),level1(d2); one=Level({'-':{0:1}}); lp=lift(a.discard,a.V,one.V); L={('-','-',-1):{0:[(0,0,0,0,np.eye(1))]},('-','-',1):{2:[(1,d2-1,3-d2,0,np.eye(1))]}}
    return a,b,compose(Map(one.side,b.R,L).check(),pairmap(lp,a.side,one.side))
def forget(d1,d2):
    """R_1(d1) -> R_1(d2), d2 <= d1"""
    a,b=level1(d1),level1(d2); return a,b,Map(a.R,b.R,{0:{0:[(0,0,0,0,np.eye(1))]},1:{d1-1:[(1,d2-1,d1-d2,0,np.eye(1))]}}).check()
def maps(depth,d1,d2):
    """arm maps between levels with d1 and d2: E: grow(V(d1)) -> V(d2), and C: V(d1) -> V(d2) if d2 <= d1"""
    a,b,P=cross(d1,d2); f=forget(d1,d2)[2] if d2<=d1 else None
    if depth==1: return a,b,lift(P,a.GV,b.V),lift(f,a.V,b.V) if f else None
    A,B=exact(a),exact(b); E=lift(pairmap(lift(P,a.GV,b.V),A.side,b.side),A.GV,B.V)       # V(d1) = grow(V_1(d1)) with the same basis
    return A,B,E,(lift(pairmap(lift(f,a.V,b.V),a.side,b.side),A.V,B.V) if f else None)
class Union:
    """counterterm space: for every n the star operators of the level d(n)"""
    def __init__(s,depth,keep):
        s.depth=depth; s.keep=[int(c) for c in keep]; ds=sorted(set(s.keep)); s.M={(a,b):maps(depth,a,b) for a in ds for b in ds}; s.st={}; s.keys=[]; s.dim={}; s.off={}; o=0; s.part=[]; u=[]
        for d in ds:
            st=Star(s.M[d,d][0],lambda n,d=d:s.keep[n]==d); s.st[d]=st; s.part.append((d,o,st))
            for k in st.keys: s.keys.append((d,k)); s.dim[d,k]=st.dim[k]; s.off[d,k]=o+st.off[k]
            o+=st.size; u.append(st.unit)
        s.size=o; s.unit=np.concatenate(u); s.side={(a,b):pairmap(s.M[a,b][3],s.st[a].S,s.st[b].S) for a in ds for b in ds if b<=a}
    mat=Star.mat
    def project(s,x): return np.concatenate([st.project(x[o:o+st.size]) for d,o,st in s.part])
    def energy(s): return np.concatenate([st.energy() for d,o,st in s.part])
class MixedTree:
    def __init__(s,un): s.un=un; s.types=[(d,A) for A0 in [0] for d in sorted(un.st) for A in un.st[d].S.types if max(un.keep[count(A):count(A)+(3 if un.depth==2 else 2)])==d]
    def basis(s,a,b,S):
        (da,A),(db,B)=a,b; out={}; o=0
        for Jy,my in sorted(s.un.st[db].GV.dim[B].items()):
            for wa,ma in sorted(s.un.st[da].S.dim[A].items()):
                if S in tri(Jy,wa): out[Jy,wa]=(o,my,ma); o+=my*ma
        return out,o
    def turn(s,a,b,S):
        b0,n=s.basis(a,b,S); b1,m=s.basis(b,a,S); assert n==m; r=[];c=[];v=[]; GA,GB=s.un.st[a[0]].GV,s.un.st[b[0]].GV
        for (Jy,wa),(o,my,ma) in b0.items():
            for y,(wb,ib) in enumerate(GB.st[b[1]][Jy]):
                for Jx in tri(wa,1):
                    if (Jx,wb) not in b1: continue
                    f=ph(wb+1-Jy)*ph(wa+1-Jx)*swap(1,wb,wa,Jy,Jx,S)
                    if abs(f)<1e-14: continue
                    q,mx,mb=b1[Jx,wb]; x0=GA.st[a[1]][Jx].index((wa,0))
                    for i in range(ma): r.append(q+(x0+i)*mb+ib); c.append(o+y*ma+i); v.append(f)
        return sp.csr_matrix((v,(r,c)),shape=(n,n))
    def half(s,a,b,S):
        un=s.un; (da,A),(db,B)=a,b; b0,n=s.basis(a,b,S); g={}; nA=count(A)
        for (Jy,wa),(o,my,ma) in b0.items():
            for nz in range(3 if un.depth==2 else 2):
                d=un.keep[nA+nz]; st=un.st[d]; E=un.M[db,d][2]; D=un.side[da,d]
                for z,Jz,U1,t1,M1 in E.data[B][Jy]:
                    if count(z)!=nz: continue
                    for A2,w2,U2,t2,M2 in D.data[A][wa]:
                        i,j=np.nonzero(abs(M1)>1e-14); i2,j2=np.nonzero(abs(M2)>1e-14); m2=M2.shape[0]; val=np.multiply.outer(M1[i,j],M2[i2,j2]).ravel(); rr=(i[:,None]*m2+i2).ravel(); cc=(o+j[:,None]*ma+j2).ravel()
                        for I in tri(Jz,w2):
                            for U in tri(U1,U2):
                                if S not in tri(I,U): continue
                                f=nine(Jz,U1,w2,U2,Jy,wa,I,U,S)
                                if abs(f)<1e-14: continue
                                q=g.setdefault((d,(A2,z,I)),{}).setdefault((U,U1,t1,U2,t2),([],[],[])); q[0].append(st.at[A2,z,I][Jz,w2]+rr); q[1].append(cc); q[2].append(f*val)
        return {k:sp.vstack([sp.csr_matrix((cat(v),(cat(r),cat(c))),shape=(un.dim[k],n)) for r,c,v in q.values()],format='csr') for k,q in g.items()},n
    def blocks(s,a,b):
        S0=[Jy+wa for Jy in s.un.st[b[0]].GV.dim[b[1]] for wa in s.un.st[a[0]].S.dim[a[1]]]
        for S in range(max(S0)%2,max(S0)+1,2):
            g,n=s.half(a,b,S)
            if n==0: continue
            R=s.turn(a,b,S)
            if a!=b: h,_=s.half(b,a,S); yield (a,b,S,0),n,[(1.,k,W) for k,W in g.items()]+[(1.,k,(W@R).tocsr()) for k,W in h.items()],S+1
            else:
                for p in (1,-1):
                    Q=orth((sp.eye(n)+p*R)/2)
                    if Q.shape[1]: yield (a,a,S,p),Q.shape[1],[(2.,k,(W@Q).tocsr()) for k,W in g.items()],S+1
    def sectors(s): return [(s.types[i],s.types[j]) for i in range(len(s.types)) for j in range(i,len(s.types))]
def count(x): return flat(x)
def sizes(depth,keep):
    un=Union(depth,keep); C=MixedTree(un); L=[]
    for a,b in C.sectors():
        for S in range(1,40,2):
            n=C.basis(a,b,S)[1]
            if n: L.append(n if a!=b else n/2)
    return un,C,np.array(L)
def problem(depth,keep,threads):
    t=time.time(); un,C,L=sizes(depth,keep); print('depth',depth,'keep',keep,'numbers',un.size,'sectors',len(C.sectors()),'blocks',len(L),'largest %.0f'%L.max(),'sum n^3 %.2e'%(L**3).sum(),flush=True)
    P=Problem(un,un.energy()/3,(x for a,b in C.sectors() for x in C.blocks(a,b)),threads); print('nonzeros %.2e'%len(P.ix),'%.0fs'%(time.time()-t),flush=True); return P
def optm(argv):
    """mixed.py opt depth keep targets iterations save start [threads]; start: solution of opt.py for 1,exact (depth 2) or of this program with a coarser or equal keep"""
    from opt import pull
    depth,keep,targets,its,save,start=int(argv[0]),argv[1],[float(x) for x in argv[2].split(',')],int(argv[3]),argv[4],argv[5]; P=problem(depth,keep,int(argv[6]) if len(argv)>6 else 2); un=P.space
    D=pickle.load(open(start,'rb')) if start!='zero' else {}
    if D.get('keep')==keep: x=D['x']
    else:
        old=Union(depth,D.get('keep','1'*len(keep))); Y=D['x']*(old.unit if 'keep' in D else old.unit); x=np.zeros(un.size)
        for d,o,st in un.part:
            for d2,o2,s2 in old.part:
                if d2<=d:
                    m=maps(depth,d,d2)[3]; z=pull(st,s2,m,Y[o2:o2+s2.size],True); x[o:o+st.size]+=z
        x=P.space.project(x/un.unit)
    best=P.lowest(x,-.45).min(); print('start: bound %.7f'%best,flush=True)
    for E in targets:
        x,b,est=maximize(P,x,E,its,margin=float(os.environ.get('MARGIN','.001')),every=10,show=10,tol=float(os.environ.get('TOL','1e-3')),mem=int(os.environ.get('MEM','40')),save=save+'.run')
        if b>best: best=b; pickle.dump(dict(keep=keep,depth=depth,x=x,E=E,e=b),open(save,'wb'))
if __name__=='__main__' and sys.argv[1]=='opt': optm(sys.argv[2:]); sys.exit()
if __name__=='__main__':
    depth,keep=int(sys.argv[1]),sys.argv[2]
    if sys.argv[3]=='size': un,C,L=sizes(depth,keep); print(keep,'numbers',un.size,'blocks',len(L),'largest %.0f'%L.max(),'sum n^3 %.2e'%(L**3).sum()); sys.exit()
    P=problem(depth,keep,int(sys.argv[4]) if len(sys.argv)>4 else 2); x=np.zeros(P.nz); print('no counterterms',P.lowest(x,-.5).min())
    if '-t' in sys.argv: rng=np.random.default_rng(0); y=P.space.project(rng.normal(size=P.nz)*.02); q=P.space.project(rng.normal(size=P.nz)*.02); f=lambda a:P.f(y+a*q,-.4); g=f(0.)[1]; print('derivative',g@q,(f(1e-4)[0]-f(-1e-4)[0])/2e-4)
    E0=float(sys.argv[3]); b0=-9
    for k in range(5): x,b,est=maximize(P,x,E0,300,quiet=True); b0=max(b,b0); E0=est+(E0-est)*.2
    print('KEEP',keep,'best',b0,'estimate',est)
