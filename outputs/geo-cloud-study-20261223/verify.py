"""Exhaustive single-ray checks. The index represents strict depth / ID order."""
from itertools import product, combinations, combinations_with_replacement

def prune(ray, a, b, k):
    selected, smallest = [], {}
    for i, h, group in ray:
        if h > b:
            continue
        t = max(a, h)
        blockers = {g for g, val in smallest.items() if val <= t}
        if group not in blockers and len(blockers) <= k:
            selected.append((i, h, group))
        smallest[group] = min(h, smallest.get(group, h))
        if len(smallest) > k+1:
            del smallest[max(smallest, key=smallest.get)]
    return selected

def test():
    groups = range(3)
    symbols = list(product(groups, repeat=2))
    masks = [(m, set(s)) for m in groups for s in combinations(groups, m)]
    n_rays = n_cases = n_winners = 0
    for n in range(1,5):
        for pairs in product(symbols, repeat=n):
            ray = [(i, h, g) for i, (h,g) in enumerate(pairs)]
            n_rays += 1
            for a,b in combinations_with_replacement(groups,2):
                reached = set()
                for k,hidden in masks:
                    for d in range(a,b+1):
                        win = next((f for f in ray if f[1] <= d and f[2] not in hidden), None)
                        if win is not None:
                            reached.add(win)
                        n_winners += 1
                    # Finish a budget only after testing every mask of the same size.
                    if hidden != set(range(3-k,3)):
                        continue
                    kept = prune(ray,a,b,k)
                    assert sorted(reached) == kept
                    halves = [prune(ray[i::2],a,b,k) for i in [0,1]]
                    assert prune(sorted(halves[0]+halves[1]),a,b,k) == kept
                    n_cases += 1
    print(f'{n_rays} rays, {n_cases} ray/interval/budget cases, {n_winners} explicit queries. All passed.')

if __name__ == '__main__':
    test()
