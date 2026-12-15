"""Replay only the grid arithmetic from failed8-1/2/3.py.txt, never run candidate code."""
from collections import Counter
from math import ceil

rows, cols, group = ceil(8205 / 64), ceil(5921 / 128), 8


def targets(pid):
    m, n = divmod(pid, cols)
    base_m, base_n = m // group * group, n // group * group
    yield base_m + m % group, base_n + n
    yield base_m + pid // (group * cols), base_n + pid % (group * cols) // group
    yield base_m + ((m % group) * group + n) % group, n % group * rows + m % group * cols


if __name__ == '__main__':
    for i, tiles in enumerate(zip(*(targets(pid) for pid in range(rows * cols))), 1):
        valid = Counter((m, n) for m, n in tiles if m < rows and n < cols)
        print(i, dict(missing=rows * cols - len(valid), duplicate=sum(valid.values()) - len(valid),
                      outside=len(tiles) - sum(valid.values()), covered=len(valid)))
