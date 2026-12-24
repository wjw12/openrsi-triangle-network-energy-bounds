"""Matrix-product ground state with full spin symmetry (block2) for a network of corner-sharing triangles, after ../networks/dmrg.py. Energies are upper bounds in floating point.
dmrg.py graph maxbond threads; graph: heawood, mk, mcgee, tc, or a file with edges"""
import sys, time, os, json, shutil
import numpy as np, networkx as nx
def lcf(n,code): return nx.LCF_graph(n,code,n//len(code))
G={'heawood':lcf(14,[5,-5]),'mk':lcf(16,[5,-5]),'mcgee':lcf(24,[12,7,-7]),'tc':lcf(30,[-13,-9,7,-7,9,13])}
def bonds(E): return [(j,i) for i in range(len(E)) for j in range(i) if set(E[i])&set(E[j])]
def order(E,tries=400):
    """order of the edges with small cuts: greedy growth from different starts, then exchanges"""
    n=len(E); N=[set() for _ in E]
    for i,j in bonds(E): N[i].add(j); N[j].add(i)
    rng=np.random.default_rng(0); best=None
    def cost(o):
        p={x:k for k,x in enumerate(o)}; c=np.zeros(n)
        for i in range(n):
            for j in N[i]:
                if p[i]<p[j]: c[p[i]:p[j]]+=1
        return (c**2).sum()
    for t in range(tries):
        o=[int(rng.integers(n))]; left=set(range(n))-set(o)
        while left: k=min(left,key=lambda x:(len(N[x]&left)-2*len(N[x]-left),rng.random())); o.append(k); left.remove(k)
        c=cost(o)
        if best is None or c<best[0]: best=(c,o)
    c,o=best
    for t in range(20000):
        i,j=rng.integers(n,size=2); q=o.copy(); q.insert(j,q.pop(i)); d=cost(q)
        if d<=c: c,o=d,q
    return o
if __name__=='__main__':
    from pyblock2.driver.core import DMRGDriver, SymmetryTypes
    name,M,threads=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); g=G.get(name) or nx.Graph(json.load(open(name))); assert all(d==3 for _,d in g.degree())
    E=[tuple(e) for e in g.edges()]; E=[E[i] for i in order(E)]; N=len(E); print(name,'triangles',len(g),'spins',N,'shortest ring',nx.girth(g),'bonds',len(bonds(E)),flush=True)
    scratch='scratch_%s'%os.path.basename(name); d=DMRGDriver(scratch=scratch,symm_type=SymmetryTypes.SU2,n_threads=threads,stack_mem=int(1.5e9)); d.initialize_system(n_sites=N,n_elec=N,spin=N%2,heis_twos=1); b=d.expr_builder()
    for i,j in bonds(E): b.add_term('(T+T)0',[i,j],-np.sqrt(3)/2)
    mpo=d.get_mpo(b.finalize(adjust_order=False,merge=False),iprint=0); ket=d.get_random_mps(tag='K',bond_dim=250,nroots=1); t=time.time(); m=250
    while m<=M:
        e=d.dmrg(mpo,ket,n_sweeps=8 if m<=500 else 5,bond_dims=[m],noises=[1e-4,1e-5,1e-5,0] if m<=500 else [1e-5,1e-6,0],thrds=[1e-6 if m<=500 else 1e-7]*8,iprint=0)
        print('%s m %d per spin %.7f discarded %.1e %.0fs'%(name,m,e/N,d._dmrg.discarded_weights[-1],time.time()-t),flush=True); m=int(m*2**.5+.5) if m>250 else 500
    shutil.rmtree(scratch,ignore_errors=True)
