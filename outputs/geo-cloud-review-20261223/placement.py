"""Exact example for pinned work and deadlines. No timings and no GPU simulation."""
from itertools import combinations,product
from collections import Counter
import csv,sys
def partitions(pool):
    if not pool:
        yield ();return
    for p in combinations(pool[1:],2):
        part=(pool[0],)+p
        for suffix in partitions(tuple(i for i in pool if i not in part)):
            yield (part,)+suffix
def enumerate_world(groups):
    vectors=[]
    for bits in product(range(2),repeat=8):
        v=[0]*12
        for k,(i,j,h) in enumerate(groups):
            v[i],v[j]=bits[2*k:2*k+2];v[h]=v[i]^v[j]
        vectors.append(v)
    # Exact equality of all 66 pairwise histograms even when the underlying triples change.
    for i,j in combinations(range(12),2):
        assert Counter((v[i],v[j]) for v in vectors)==Counter({(a,b):64 for a,b in product(range(2),repeat=2)})
    return {t:sum(all(v[i] for i in t) for v in vectors) for t in combinations(range(12),3)}
a=tuple((i,i+1,i+2) for i in range(0,12,3))
b=tuple(tuple(sorted((3*i,3*((i+1)%4)+1,3*((i+2)%4)+2))) for i in range(4))
out=csv.writer(sys.stdout,lineterminator='\n');out.writerow(['world','misses','layouts','requests','optimal_layout','cross_layout_misses'])
for w,groups,other in [('A',a,b),('B',b,a)]:
    cost=enumerate_world(groups)
    count=lambda layout:sum(cost[t] for t in layout)
    freq=Counter(count(p) for p in partitions(tuple(range(12))))
    assert sum(freq.values())==15400 and freq[0]==1 and count(groups)==0 and count(other)==128
    for misses,n in sorted(freq.items()):
        out.writerow([w,misses,n,256*12,groups,count(other)])
