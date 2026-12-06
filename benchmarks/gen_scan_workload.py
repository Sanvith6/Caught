"""Generate a deterministic 200-request scan-pollution workload (.kvbin)."""

from __future__ import annotations

import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    out = ROOT / "target/scan_pollution_200.kvbin"
    out.parent.mkdir(parents=True, exist_ok=True)

    # 8 hot recurring agent prefixes, each 14 blocks long (112 hot blocks total)
    hot_prefixes = [list(range(p * 14, (p + 1) * 14)) for p in range(8)]
    next_cold = 1000
    requests: list[list[int]] = []

    for i in range(200):
        if i % 3 != 2:
            # Recurring agent turn: 14-block shared prefix + 2-block unique suffix
            pref = hot_prefixes[i % len(hot_prefixes)]
            req = pref + [next_cold, next_cold + 1]
            next_cold += 2
        else:
            # One-shot scan burst: 20 unique blocks
            req = list(range(next_cold, next_cold + 20))
            next_cold += 20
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
