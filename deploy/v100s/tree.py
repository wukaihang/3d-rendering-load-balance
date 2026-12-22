"""Small exact multiscenario quadtree cut oracle. No GPU measurements are inferred."""
from itertools import product

def dominates(x,y):
    # label = certificate bytes, vector of transfer costs, selected leaves
    return x[0]<=y[0] and all(a<=b for a,b in zip(x[1],y[1]))

def pareto(labels):
    out=[]
    for z in sorted(labels,key=lambda v:(v[0],sum(v[1]),v[1])):
        if not any(dominates(x,z) for x in out):
            out.append(z)
    return out

def cuts(node,budget,prune=True):
    """Node dictionary: name, meta, cost[], raw[], optional children[4].
    raw skips certification and pays full sparse transfer; cost uses one certificate.
    All cost vectors share an identical, ordered state set.
    """
    cap=int(budget)
    if cap<0:raise ValueError('negative budget')
    k=len(node['cost'])
    if len(node['raw'])!=k or not k or node['meta']<0:raise ValueError('bad node')
    cells=[(0,tuple(node['raw']),(('raw',node['name']),))]
    if node['meta']<=cap:
        cells.append((node['meta'],tuple(node['cost']),(('cert',node['name']),)))
    if node.get('children'):
        if len(node['children'])!=4:raise ValueError('expected a quadtree')
        mix=[(0,(0,)*k,())]
        for c in node['children']:
            if len(c['cost'])!=k:raise ValueError('mismatched states')
            right=cuts(c,cap,prune)
            mix=[(u+v,tuple(x+y for x,y in zip(a,b)),p+q)
                 for (u,a,p),(v,b,q) in product(mix,right) if u+v<=cap]
            if prune:mix=pareto(mix)
        cells.extend(mix)
    return pareto(cells) if prune else cells

def best(node,budget):
    return min(cuts(node,budget),key=lambda v:(max(v[1]),sum(v[1]),v[0]))

