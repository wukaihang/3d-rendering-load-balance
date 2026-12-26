"""Adapt placement rules, keeping the per-request dispatch rule fixed."""
from collections import Counter
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'复评-7016cf8'))
from audit import capacity, baselines, workpoint, ROOT, online, write_csv

G, B, CAP, T = 4, 28, 14, 12
METHODS = ['pair','jaros','online_wait','pair_burst']
SCENARIOS = ['xor','hotspot_move','hot6']


def traces(name, seed):
    if name.startswith('hot') and name[-1].isdigit():
        tr = workpoint.shared_hotspot(hot_tenants=int(name[-1]))
        # The hot block is predictable. Only the first window is profiled.
        return tr, tr[:, :32].copy()
    tr = workpoint.trace(seed=seed, xor=name!='natural')
    pilot = workpoint.trace(seed=10000+seed, xor=name!='natural')
    if name not in ['xor','natural']:
        tr = baselines._scenario(tr, name)
    # No mid-run switch in the separate pre-session calibration.
    return tr, pilot[:len(tr), :32]


def layout(method, pilot, seed):
    if method in ['pair','pair_burst','pair_window']:
        return [[b for b in range(B) if g in (b%G,(b+1)%G)] for g in range(G)]
    if method in ['online_wait','home']:
        return [list(range(g,B,G)) for g in range(G)]
    if method == 'frey':
        return frey(seed)
    assert method == 'jaros'
    # Jaros et al., FGCS 175, Algorithm 1. One structure, 28 equal chunks.
    # One access per request on its tenant's nominal GPU. 9*4+19=55 slots.
    hits = np.zeros((G,B),dtype=int)
    for t,slots in enumerate(pilot):
        for b,_ in slots:
            hits[t%G,b]+=1
    cards = [[] for _ in range(G)]
    rr = 0
    for i,b in enumerate(sorted(range(B),key=lambda b:-hits[:,b].sum())):
        free = [g for g in range(G) if len(cards[g])<CAP]
        if i < (CAP*G-B)//(G-1) and len(free)==G and hits[:,b].sum():
            for card in cards:
                card.append(b)
        else:
            if hits[:,b].sum():
                g = max(free,key=lambda g:hits[g,b])
            else:
                g = min(free,key=lambda g:(g-rr)%G)
                rr=(g+1)%G
            cards[g].append(b)
    assert max(map(len,cards))<=CAP and len(set().union(*cards))==B
    return cards


def frey(seed):
    # Listing 1 only. The block trace has no spatial coordinates for swaps.
    rng=np.random.default_rng(seed)
    cards=[[] for _ in range(G)]
    dev=list(range(G))
    blocks=list(range(B))
    rng.shuffle(dev)
    rng.shuffle(blocks)
    i=j=0
    while dev and blocks:
        b=blocks[i]
        for _ in range(len(dev)):
            g=dev[j]
            if b not in cards[g]:
                cards[g].append(b)
                i+=1
                if len(cards[g])==CAP:
                    dev.pop(j)
                else:
                    j+=1
                if j==len(dev):
                    rng.shuffle(dev)
                    j=0
                break
            j=(j+1)%len(dev)
        else:
            blocks.pop(i)
        if i==len(blocks):
            rng.shuffle(blocks)
            i=0
    assert len(set().union(*cards))==B and all(len(c)==CAP for c in cards)
    return cards


def targets(method, recent, tenants):
    if method in ['online_wait','pair_window']:
        return [(b,1) for b,c in Counter(recent).items() if c >= 2*32*tenants/B]
    if method=='pair_burst':
        # Simple nonlearned combination. A single block would saturate
        # two evenly loaded GPUs when consuming 2/G of all requests.
        return [(b,G) for b,c in Counter(list(recent)[-tenants:]).items() if c >= 2*tenants/G]
    return []
