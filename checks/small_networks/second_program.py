"""Energy per spin of small networks of corner-sharing triangles: graph with three neighbours per vertex, spin 1/2 on every edge, edges that share a vertex are coupled.
Lanczos in the sector S^z = 0 or 1/2 (every total spin has a state there)."""
import sys, time
import numpy as np
from collections import deque
from scipy.sparse.linalg import LinearOperator, eigsh
def lcf(n,code): return sorted({tuple(sorted((i,(i+1)%n))) for i in range(n)}|{tuple(sorted((i,(i+code[i%len(code)])%n))) for i in range(n)})
G={'K(4), ring 3':[(i,j) for i in range(4) for j in range(i)],'K(3,3), ring 4':[(i,3+j) for i in range(3) for j in range(3)],
   'Petersen, ring 5':[(i,(i+1)%5) for i in range(5)]+[(i,i+5) for i in range(5)]+[(5+i,5+(i+2)%5) for i in range(5)],
   'Heawood, ring 6':lcf(14,[5,-5]),'Moebius-Kantor, ring 6':lcf(16,[5,-5])}
def girth(E):
    A={}
    for a,b in E: A.setdefault(a,[]).append(b); A.setdefault(b,[]).append(a)
    assert all(len(set(x))==3 for x in A.values()); best=99
    for s in A:
        d={s:0}; p={s:None}; q=deque([s])
        while q:
            x=q.popleft()
            for y in A[x]:
                if y not in d: d[y]=d[x]+1; p[y]=x; q.append(y)
                elif p[x]!=y: best=min(best,d[x]+d[y]+1)
    return best
def energy(E):
    n=len(E); B=[(i,j) for i in range(n) for j in range(i) if set(E[i])&set(E[j])]; s=np.arange(2**n,dtype=np.int32)
    c=np.zeros(2**n,np.int8)
    for i in range(n): c+=((s>>i)&1).astype(np.int8)
    s=s[c==n//2]; T=[]
    for i,j in B: d=((s>>i)^(s>>j))&1; T.append(np.searchsorted(s,s^(d*((1<<i)|(1<<j)))).astype(np.int32))
    f=lambda x: sum(x[t] for t in T)/2-len(B)/4*x
    return eigsh(LinearOperator((len(s),)*2,matvec=f,dtype=float),k=1,which='SA',tol=1e-9)[0][0]/n,n,len(B)
for name in sys.argv[1:]:
    k=[x for x in G if x.startswith(name)][0]; t=time.time(); e,n,b=energy(G[k]); print(f'{k}: girth {girth(G[k])}, {n} spins, {b} bonds, energy per spin {e:.6f}, bound -0.45101 {"obeyed" if e>-0.45101 else "VIOLATED"}  {time.time()-t:.0f}s',flush=True)
