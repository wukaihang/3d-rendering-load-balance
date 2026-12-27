"""Finite discrete model checker, independent of CUDA floating point tests."""

from itertools import product

EMPTY = (99, 99)


def check():
    steps = 0
    # Every partition of four fragments between two cards, including empty cards.
    for owner in product(range(2), repeat=4):
        for depths in product((1, 2), repeat=4):
            keys = [(z, i) for i, z in enumerate(depths)]
            for old, new in product(range(16), repeat=2):
                merged = []
                for card in range(2):
                    before = {
                        k for k in keys if owner[k[1]] == card and old >> k[1] & 1
                    }
                    after = {k for k in keys if owner[k[1]] == card and new >> k[1] & 1}
                    a = min(before, default=EMPTY)
                    b = min(after, default=EMPTY)
                    seed = a if a in after else EMPTY
                    delta = after - before if seed != EMPTY else after
                    assert min(delta | {seed}) == b
                    assert (a == b) == (
                        (a == EMPTY or a in after)
                        and not any(k < a for k in after - before)
                    )
                    message = None if a == b else b[1]
                    cache = (
                        a
                        if message is None
                        else EMPTY
                        if message == 99
                        else keys[message]
                    )
                    assert cache == b
                    merged.append(cache)
                assert min(merged) == min(
                    (k for k in keys if new >> k[1] & 1), default=EMPTY
                )
                steps += 1
    print(f"{steps} transitions passed")


if __name__ == "__main__":
    check()
