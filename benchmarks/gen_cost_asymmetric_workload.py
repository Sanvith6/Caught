"""Generate a deterministic 200-request cost-asymmetric workload (target/cost_asymmetric_200.kvbin)."""

from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    out = ROOT / "target" / "cost_asymmetric_200.kvbin"
    out.parent.mkdir(parents=True, exist_ok=True)

    # 4 recurring deep codebase/agent prefixes: 16, 18, 20, 22 blocks each (76 hot deep blocks = 304 16-tok blocks)
    deep_lengths = [16, 18, 20, 22]
    deep_prefixes: list[list[int]] = []
    cur = 0
    for dlen in deep_lengths:
        deep_prefixes.append(list(range(cur, cur + dlen)))
        cur += dlen

    # 20 recurring shallow chatter prefixes: 4-5 blocks each (400 16-tok blocks; fills ARC T2)
    shallow_prefixes: list[list[int]] = []
    for s in range(20):
        slen = 4 + (s % 2)
        shallow_prefixes.append(list(range(cur, cur + slen)))
        cur += slen

    next_cold = 10000
    requests: list[list[int]] = []

    for i in range(200):
        if i % 2 == 0:
            # High-value deep prefix turn: 16-22 block shared prefix + 1-block suffix
            pref = deep_prefixes[(i // 2) % len(deep_prefixes)]
            req = pref + [next_cold]
            next_cold += 1
        elif i % 8 == 7:
            # One-shot RAG scan burst: 16 unique blocks
            req = list(range(next_cold, next_cold + 16))
            next_cold += 16
        else:
            # Frequent shallow chatter: 4-block shared prefix + 1-block suffix
            pref = shallow_prefixes[i % 12][:4]
            req = pref + [next_cold]
            next_cold += 1
        requests.append(req)

    unique = len({bid for r in requests for bid in r})
    with out.open("wb") as f:
        f.write(struct.pack("<4sII", b"CKV1", len(requests), unique))
        for ts, r in enumerate(requests):
            f.write(struct.pack("<QIII", ts * 10, len(r) * 64, 1, len(r)))
            f.write(struct.pack(f"<{len(r)}Q", *r))
    print(f"Generated {out}: requests={len(requests)} unique_blocks={unique}")


if __name__ == "__main__":
    main()
