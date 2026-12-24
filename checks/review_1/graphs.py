"""Graphs for the referee's tests."""
import random
from collections import deque
def lcf(n,code): return sorted({tuple(sorted((i,(i+1)%n))) for i in range(n)}|{tuple(sorted((i,(i+code[i%len(code)])%n))) for i in range(n)})
def adjacency(E):
    A={}
    for a,b in E: A.setdefault(a,[]).append(b); A.setdefault(b,[]).append(a)
    return A
def girth(E):
    A=adjacency(E); best=99
    for s in A:
        d={s:0}; p={s:None}; q=deque([s])
        while q:
            x=q.popleft()
            for y in A[x]:
                if y not in d: d[y]=d[x]+1; p[y]=x; q.append(y)
                elif p[x]!=y: best=min(best,d[x]+d[y]+1)
    return best
def bipartite(E):
    A=adjacency(E); col={}
    for s in A:
        if s in col: continue
        col[s]=0; q=deque([s])
        while q:
            x=q.popleft()
            for y in A[x]:
                if y not in col: col[y]=1-col[x]; q.append(y)
                elif col[y]==col[x]: return False
    return True
def connected(E):
    A=adjacency(E); s=next(iter(A)); seen={s}; q=[s]
    while q:
        x=q.pop()
        for y in A[x]:
            if y not in seen: seen.add(y); q.append(y)
    return len(seen)==len(A)
def random_cubic(n,g,seed,want_odd=None,tries=200000):
    """random cubic graph on n vertices with girth >= g: grow edge by edge, never closing a ring shorter than g"""
    r=random.Random(seed)
    for _ in range(tries):
        A={i:set() for i in range(n)}; ok=True
        def dist(a,b,lim):
            d={a:0}; q=deque([a])
            while q:
                x=q.popleft()
                if d[x]>=lim: continue
                for y in A[x]:
                    if y not in d:
                        d[y]=d[x]+1
                        if y==b: return d[y]
                        q.append(y)
            return 99
        while True:
            free=[i for i in range(n) if len(A[i])<3]
            if not free: break
            a=min(free,key=lambda i:(len(A[i]),r.random())); cand=[b for b in free if b!=a and b not in A[a] and dist(a,b,g-2)>=g-1]
            if not cand: ok=False; break
            b=r.choice(cand); A[a].add(b); A[b].add(a)
        if not ok: continue
        E=sorted({tuple(sorted((a,b))) for a in A for b in A[a]})
        if girth(E)>=g and connected(E) and (want_odd is None or bipartite(E)!=want_odd): return E
    raise SystemExit('no graph found')
COXETER=None
def coxeter():
    """28 vertices: a_i, b_i, c_i, d_i (i mod 7); a_i - b_i, c_i, d_i; b_i - b_{i+1}; c_i - c_{i+2}; d_i - d_{i+3}"""
    E=[]
    for i in range(7): E+=[(i,7+i),(i,14+i),(i,21+i),(7+i,7+(i+1)%7),(14+i,14+(i+2)%7),(21+i,21+(i+3)%7)]
    return sorted(tuple(sorted(e)) for e in E)
MCGEE=lcf(24,[12,7,-7])
if __name__=='__main__':
    for name,E in (('Coxeter',coxeter()),('McGee',MCGEE),('Heawood',lcf(14,[5,-5])),('Moebius-Kantor',lcf(16,[5,-5]))): print(name,len(adjacency(E)),'vertices',len(E),'edges, shortest ring',girth(E),'bipartite',bipartite(E))
    for n in (16,18,20,22,24):
        try: E=random_cubic(n,6,n,want_odd=True,tries=3000); print(n,'non-bipartite, ring',girth(E),E)
        except SystemExit: print(n,'none found')
