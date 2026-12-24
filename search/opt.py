"""opt.py spec targets iterations save [start] [threads]: edge tree of a level. start: solution of another level from which this one can be reached by forgetting labels
(1,exact -> 1,x,exact) or of the same level. Every solution stores its level."""
import sys, time, os
from cluster import *; from solver import *; import solver
def chain_map(a,b):
    """map from the arm of level a = make('1,x,...,exact') to the arm of b = make('1,exact'): forget what was added at the second level"""
    la,lb=make(a.rsplit(',',1)[0]),make(b.rsplit(',',1)[0])
    if a.count(',')>b.count(','): m=lift(la.M,la.V,lb.V)
    else: m=merge_map(la,lb)
    A,B=make(a),make(b); return lift(pairmap(m,la.side,lb.side),A.V,B.V)
def merge_map(la,lb):
    """same underlying level, labels of la finer than those of lb: L_b after ... is a function of L_a; found from the common source"""
    f={}
    for X in la.L.data:
        for w in la.L.data[X]:
            for (z,J,U,t,_),(y,*_2) in zip(la.L.data[X][w],lb.L.data[X][w]): assert f.setdefault(z,y)==y
    return lift(Map(la.R,lb.R,{z:{J:[(f[z],J,0,0,np.eye(m))] for J,m in D.items()} for z,D in la.R.dim.items()}).check(),la.V,lb.V)
def pull(sa,sb,m,Y,partial=False):
    """operator Y on the star of level b, written on the star of level a through the map m: V_a -> V_b on every arm"""
    PM=pairmap(m,sa.S,sb.S); out=np.zeros(sa.size)
    for k in sa.keys:
        A,z,I=k; g={}
        for Jz,wa,mz,ma in sa.basis[k]:
            o=sa.at[k][Jz,wa]
            for y,Jy,U1,t1,M1 in m.data[z][Jz]:
                for B,wb,U2,t2,M2 in PM.data[A][wa]:
                    for I2 in tri(Jy,wb):
                        for U in tri(U1,U2):
                            c=nine(Jy,U1,wb,U2,Jz,wa,I2,U,I)
                            if abs(c)<1e-14: continue
                            q=(B,y,I2)
                            if partial and q not in sb.dim: continue
                            D=g.setdefault((q,U,U1,t1,U2,t2),np.zeros((sb.dim[q],sa.dim[k]))); e=sb.at[q][Jy,wb]; K=np.kron(M1,M2); D[e:e+K.shape[0],o:o+K.shape[1]]+=c*K
        X=sa.mat(out,k)
        for (q,*_),D in g.items(): X+=D.T@sb.mat(Y,q)@D
    return out
def problem(spec,threads):
    t=time.time(); st=Star(make(spec)); C=EdgeTree(st); P=Problem(st,st.energy()/3,(b for A,B in C.sectors() for b in C.blocks(A,B)),threads)
    print('T',spec,'types',len(st.V.types),'sides',len(st.S.types),'numbers',st.size,'| blocks',len(P.bn),'largest',P.bn.max(),'sum n^3 %.2e'%(P.bn.astype(float)**3).sum(),'nonzeros %.2e'%len(P.ix),'%.1fs'%(time.time()-t),flush=True); return P
def initial(P,spec,f):
    D=pickle.load(open(f,'rb')); b=D.get('spec') or f.split('/')[-1][2:-4]
    if b==spec: return D['x']
    sb=Star(make(b)); m=chain_map(spec,b); h=pull(P.space,sb,m,sb.energy()); assert abs(h-P.space.energy()).max()<1e-9; return P.space.project(pull(P.space,sb,m,D['x']*sb.unit)/P.space.unit)
if __name__=='__main__':
    spec,targets,its,save=sys.argv[1],[float(x) for x in sys.argv[2].split(',')],int(sys.argv[3]),sys.argv[4]; P=problem(spec,int(sys.argv[6]) if len(sys.argv)>6 else 2); 
    x=initial(P,spec,sys.argv[5]) if len(sys.argv)>5 else np.zeros(P.nz); best=P.lowest(x,-.45).min(); print('start: bound %.7f'%best,flush=True)
    for E in targets:
        x,b,est=maximize(P,x,E,its,margin=float(os.environ.get('MARGIN','.002')),every=10,show=10,tol=float(os.environ.get('TOL','1e-3')),rel=float(os.environ.get('REL','1e-2')),mem=int(os.environ.get('MEM','60')))
        if b>best: best=b; pickle.dump(dict(spec=spec,x=x,E=E,e=b),open(save,'wb'))
