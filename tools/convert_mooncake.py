"""Convert Mooncake FAST'25 JSONL prefix traces into compact .kvbin splits."""

from __future__ import annotations

import json
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MOONCAKE_DIR = ROOT / "target" / "public" / "mooncake"
TRACES = ("toolagent_trace", "conversation_trace", "synthetic_trace")


def write_kvbin(path: Path, rows: list[tuple[int, int, int, list[int]]]) -> int:
    """Write a list of (timestamp, input_len, output_len, hash_ids) to .kvbin."""
    unique = len({bid for _, _, _, h in rows for bid in h})
    with path.open("wb") as f:
        f.write(struct.pack("<4sII", b"CKV1", len(rows), unique))
        for ts, inp, outp, h in rows:
            f.write(struct.pack("<QIII", ts, inp, outp, len(h)))
            if h:
                f.write(struct.pack(f"<{len(h)}Q", *h))
    return unique


def convert_one(name: str) -> None:
    """Load JSONL, split chronologically 60/20/20, and write .kvbin files."""
    src = MOONCAKE_DIR / f"{name}.jsonl"
    rows: list[tuple[int, int, int, list[int]]] = []
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            rows.append((
                int(obj["timestamp"]),
                int(obj["input_length"]),
                int(obj["output_length"]),
                [int(x) for x in obj["hash_ids"]],
            ))
    n = len(rows)
    t_end = int(n * 0.6)
    v_end = int(n * 0.8)
    splits = {
        "train": rows[:t_end],
        "val": rows[t_end:v_end],
        "holdout": rows[v_end:],
    }
    for split, part in splits.items():
        out = MOONCAKE_DIR / f"{name}_{split}.kvbin"
        unique = write_kvbin(out, part)
        print(f"{name}_{split}: requests={len(part)} unique_blocks={unique}")


def main() -> None:
    """Convert all Mooncake traces."""
    for name in TRACES:
        convert_one(name)


if __name__ == "__main__":
    main()
