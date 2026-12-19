"""Independent list-based reference for the fixed-block baseline variant."""

import argparse
import json
import struct
import subprocess
from collections import deque
from pathlib import Path

RECORD = struct.Struct("<QQIB")


def keys_from_trace(path: Path):
    data = path.read_bytes()
    if len(data) % RECORD.size:
        raise ValueError("truncated trace")
    return [record[1] for record in RECORD.iter_unpack(data)]


def sieve_reference(keys, capacity):
    newest_first = []
    resident = set()
    visited = set()
    hand = None
    misses = 0
    for key in keys:
        if key in resident:
            visited.add(key)
            continue
        misses += 1
        if len(newest_first) == capacity:
            if hand is None:
                hand = newest_first[-1]
            while hand in visited:
                visited.remove(hand)
                position = newest_first.index(hand)
                hand = newest_first[position - 1] if position else newest_first[-1]
            position = newest_first.index(hand)
            hand = newest_first[position - 1] if position else None
            resident.remove(newest_first.pop(position))
        newest_first.insert(0, key)
        resident.add(key)
    return misses


def s3fifo_reference(keys, capacity):
    small_limit = max(1, capacity // 10)
    main_limit = capacity - small_limit
    small = deque()
    main = deque()
    ghost = deque()
    resident = {}
    frequency = {}
    misses = 0

    def evict_main():
        while True:
            old = main.popleft()
            if frequency[old] > 0:
                frequency[old] -= 1
                main.append(old)
            else:
                del resident[old]
                del frequency[old]
                return

    for key in keys:
        if key in resident:
            frequency[key] = min(3, frequency[key] + 1)
            continue
        misses += 1
        ghost_hit = key in ghost
        if ghost_hit:
            ghost.remove(key)
        full = len(small) + len(main) == capacity
        while len(small) + len(main) == capacity:
            if small and len(main) <= main_limit:
                while small:
                    old = small.popleft()
                    if frequency[old] >= 2 and main_limit:
                        main.append(old)
                        resident[old] = "main"
                        frequency[old] = 0
                    else:
                        del resident[old]
                        del frequency[old]
                        if old not in ghost:
                            if len(ghost) == capacity:
                                ghost.popleft()
                            ghost.append(old)
                        break
            else:
                evict_main()
        if ghost_hit and main_limit:
            main.append(key)
            resident[key] = "main"
        elif not full and len(small) >= small_limit and main_limit:
            main.append(key)
            resident[key] = "main"
        else:
            small.append(key)
            resident[key] = "small"
        frequency[key] = 0
    return misses


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("trace", type=Path)
    parser.add_argument("verifier", type=Path)
    args = parser.parse_args()
    keys = keys_from_trace(args.trace)
    output = subprocess.check_output([args.verifier, "baseline", args.trace], text=True)
    cells = {(cell["policy"], cell["percent"]): cell for cell in json.loads(output)["cells"]}
    for percent in (1, 5, 15):
        capacity = max(1, len(set(keys)) * percent // 100)
        for name, reference in (("sieve", sieve_reference), ("s3fifo", s3fifo_reference)):
            expected = reference(keys, capacity)
            actual = cells[name, percent]["misses"]
            print(f"{name} {percent}% capacity={capacity} reference={expected} rust={actual}")
            if expected != actual:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
