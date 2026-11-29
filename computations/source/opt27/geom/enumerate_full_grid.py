"""Enumerate canonical open-cell profiles from their step deficits (even n)."""
import argparse
from itertools import combinations


def canonical(word, n):
    size = len(word)
    low = min(word)
    candidate = word[:n]
    for i, value in enumerate(word):
        if value != low:
            continue
        for step in (1, -1):
            for j, current in enumerate(candidate):
                comparison = word[(i + step*j) % size]
                if comparison < current:
                    return False
                if comparison > current:
                    break
    return True


def profiles(n, width):
    if n % 2 or not 0 < width < n // 2:
        raise ValueError("require even n and 0 < width < n/2")
    for low in range(width):
        deficit = 2*low + 1
        for backward in range(low + 1):
            pauses = deficit - 2*backward
            support = pauses + backward
            for changed in combinations(range(n), support):
                for reverse in combinations(changed, backward):
                    reverse = set(reverse)
                    change = iter(changed)
                    next_change = next(change, n)
                    values = [low]
                    for i in range(n):
                        new = values[-1] + 1
                        if i == next_change:
                            new -= 1 + (i in reverse)
                            next_change = next(change, n)
                        if not low <= new <= n-1-low:
                            break
                        values.append(new)
                    if len(values) != n+1:
                        continue
                    assert values[-1] == n-1-low
                    half = tuple(values[:-1])
                    word = half + tuple(n-1-value for value in half)
                    if canonical(word, n):
                        yield half


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('n', type=int)
    parser.add_argument('width', type=int)
    parser.add_argument('--binary', metavar='FILE', help='write each canonical profile as n unsigned bytes')
    args = parser.parse_args()
    if args.binary and args.n > 256:
        parser.error('byte encoding requires n <= 256')
    count = 0
    if args.binary:
        with open(args.binary, 'wb') as out:
            for row in profiles(args.n, args.width):
                out.write(bytes(row))
                count += 1
    else:
        count = sum(1 for _ in profiles(args.n, args.width))
    print(count)
