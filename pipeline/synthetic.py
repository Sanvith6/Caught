"""Deterministic GET/SCAN block trace with recurring full-length scan sweeps."""

import argparse
import bisect
import random
import struct
from pathlib import Path

RECORD = struct.Struct("<QQIB")
PAGE_SIZE = 4096


def generate(
    seed: int,
    requests: int,
    output: Path,
    mode: str = "mixed",
    hot_keys: int = 600,
    warm_keys: int = 1_600,
    tail_keys: int = 8_400,
    scan_keys: int = 9_000,
    get_burst: int = 32_500,
    scan_burst: int = 6_000,
    interleave_every: int = 4,
    hot_probability: float = 0.8,
    warm_probability: float = 0.10,
) -> None:
    mode = {"pure_get": "pure-get", "mixed_get_scan": "mixed"}.get(mode, mode)
    if mode not in ("mixed", "pure-get", "mixed_correlated_scan", "mixed_cyclic_scan"):
        raise ValueError("invalid mode")
    if mode == "mixed_cyclic_scan":
        # 2,700 scan keys / floor(15% * (10,600 GET + 2,700 scan keys)) ~= 1.35.
        scan_keys, get_burst, scan_burst, interleave_every = 2_700, 9_900, 2_700, 3
    if min(requests, hot_keys, warm_keys, tail_keys, scan_keys, get_burst, scan_burst, interleave_every) <= 0:
        raise ValueError("all counts must be positive")
    if (
        not 0 < hot_probability < 1
        or not 0 < warm_probability
        or hot_probability + warm_probability >= 1
        or scan_burst > scan_keys
        or scan_burst % interleave_every != 0
    ):
        raise ValueError("invalid probability or scan burst")
    rng = random.Random(seed)
    zipf_cdf = None
    if mode == "mixed_cyclic_scan":
        zipf_cdf = []
        total = 0.0
        for rank in range(1, hot_keys + warm_keys + tail_keys + 1):
            total += rank ** -0.9
            zipf_cdf.append(total)
    output.parent.mkdir(parents=True, exist_ok=True)
    scan_position = 0
    # One GET after each group of scan reads; scan progress survives interleaving.
    scan_phase = scan_burst + scan_burst // interleave_every
    period = get_burst + scan_phase
    with output.open("wb") as handle:
        for timestamp in range(requests):
            offset = timestamp % period
            scan_offset = offset - get_burst
            in_scan = (
                mode in ("mixed", "mixed_correlated_scan", "mixed_cyclic_scan")
                and scan_offset >= 0
                and scan_offset % (interleave_every + 1) != interleave_every
            )
            if in_scan:
                if mode == "mixed_correlated_scan":
                    pair, within_pair = divmod(scan_position, 7)
                    key = hot_keys + warm_keys + tail_keys + 2 * pair + (within_pair >= 3)
                else:
                    key = hot_keys + warm_keys + tail_keys + scan_position % scan_keys
                scan_position += 1
                hint = 2
            else:
                if zipf_cdf is not None:
                    key = bisect.bisect_left(zipf_cdf, rng.random() * zipf_cdf[-1])
                else:
                    choice = rng.random()
                    if choice < hot_probability:
                        key = rng.randrange(hot_keys)
                    elif choice < hot_probability + warm_probability:
                        key = hot_keys + rng.randrange(warm_keys)
                    else:
                        key = hot_keys + warm_keys + rng.randrange(tail_keys)
                hint = 1
            handle.write(RECORD.pack(timestamp, key, PAGE_SIZE, hint))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--mode",
        choices=("mixed", "mixed_get_scan", "pure-get", "pure_get", "mixed_correlated_scan", "mixed_cyclic_scan"),
        default="mixed",
    )
    parser.add_argument("--hot-keys", type=int, default=600)
    parser.add_argument("--warm-keys", type=int, default=1_600)
    parser.add_argument("--tail-keys", type=int, default=8_400)
    parser.add_argument("--scan-keys", type=int, default=9_000)
    parser.add_argument("--get-burst", type=int, default=32_500)
    parser.add_argument("--scan-burst", type=int, default=6_000)
    parser.add_argument("--interleave-every", type=int, default=4)
    parser.add_argument("--hot-probability", type=float, default=0.8)
    parser.add_argument("--warm-probability", type=float, default=0.10)
    args = parser.parse_args()
    generate(
        args.seed,
        args.requests,
        args.out,
        args.mode,
        args.hot_keys,
        args.warm_keys,
        args.tail_keys,
        args.scan_keys,
        args.get_burst,
        args.scan_burst,
        args.interleave_every,
        args.hot_probability,
        args.warm_probability,
    )


if __name__ == "__main__":
    main()
