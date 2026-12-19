"""Streaming, fail-closed normalization of public block traces."""

import argparse
import csv
import hashlib
import json
import struct
from contextlib import contextmanager
from pathlib import Path

from pipeline.synthetic import PAGE_SIZE, RECORD

ORACLE = struct.Struct("<IQIq")  # time, id, size, future-reference; last field is discarded
READ_OPS = {"read", "r", "get", "scan", "28", "08", "88"}
WRITE_OPS = {"write", "w", "put", "0a", "2a", "8a"}


def digest(path: Path) -> str:
    hashed = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            hashed.update(chunk)
    return hashed.hexdigest()


@contextmanager
def input_stream(path: Path):
    with path.open("rb") as raw:
        if path.suffix == ".zst":
            import zstandard

            with zstandard.ZstdDecompressor().stream_reader(raw) as decoded:
                yield decoded
        else:
            yield raw


def records(path: Path, kind: str, columns: dict[str, str]):
    if kind == "oracle-general":
        with input_stream(path) as stream:
            while block := stream.read(ORACLE.size):
                while len(block) < ORACLE.size:
                    more = stream.read(ORACLE.size - len(block))
                    if not more:
                        raise ValueError("truncated oracleGeneral record")
                    block += more
                if len(block) != ORACLE.size:
                    raise ValueError("truncated oracleGeneral record")
                timestamp, key, size, _future = ORACLE.unpack(block)
                yield timestamp, key, size, "read", "default"
        return
    with input_stream(path) as stream:
        text = __import__("io").TextIOWrapper(stream, encoding="utf-8-sig", newline="")
        reader = csv.DictReader(text)
        needed = set(columns.values())
        if not needed.issubset(reader.fieldnames or []):
            raise ValueError(f"missing CSV columns: {sorted(needed - set(reader.fieldnames or []))}")
        for row in reader:
            try:
                yield (
                    int(row[columns["time"]]),
                    int(row[columns["key"]]),
                    int(row[columns["size"]]),
                    row[columns["op"]].strip().lower(),
                    row[columns["namespace"]] if "namespace" in columns else "default",
                )
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid CSV record at line {reader.line_num}") from exc


def ingest(
    source: Path,
    output: Path,
    *,
    kind: str,
    source_id: str,
    source_group: str,
    split: str,
    address_unit: str,
    expected_sha256: str | None = None,
    source_url: str = "",
    license_status: str = "unverified",
    columns: dict[str, str] | None = None,
) -> dict:
    if kind not in {"oracle-general", "libcachesim-csv", "cloudphysics-csv"}:
        raise ValueError("unsupported source format")
    if address_unit not in {"page", "sector", "byte"}:
        raise ValueError("address unit must be page, sector, or byte")
    if split not in {"train", "validation", "locked_holdout"}:
        raise ValueError("invalid split")
    raw_sha = digest(source)
    if expected_sha256 and raw_sha != expected_sha256.lower():
        raise ValueError("source SHA-256 mismatch")
    if kind == "cloudphysics-csv":
        columns = {"time": "time", "key": "lbn", "size": "size", "op": "op", **(columns or {})}
    elif kind == "libcachesim-csv":
        columns = {"time": "time", "key": "obj_id", "size": "obj_size", "op": "op", **(columns or {})}
    else:
        columns = {}
    counts = {"input_events": 0, "emitted_pages": 0, "dropped_write": 0, "dropped_zero_size": 0}
    namespaces: dict[str, int] = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    previous_time = 0
    with output.open("wb") as out:
        for timestamp, key, size, op, namespace in records(source, kind, columns):
            counts["input_events"] += 1
            if timestamp < previous_time or timestamp < 0 or timestamp >= 1 << 64:
                raise ValueError("timestamps must be nondecreasing unsigned u64")
            previous_time = timestamp
            if op in WRITE_OPS:
                counts["dropped_write"] += 1
                continue
            if op not in READ_OPS:
                raise ValueError(f"unsupported operation: {op}")
            if size == 0:
                counts["dropped_zero_size"] += 1
                continue
            if key < 0 or size < 0:
                raise ValueError("negative address or size")
            if address_unit == "page":
                if size != PAGE_SIZE:
                    raise ValueError("page-id sources require exactly 4096-byte objects")
                first = last = key
            else:
                start = key * (512 if address_unit == "sector" else 1)
                first, last = start // PAGE_SIZE, (start + size - 1) // PAGE_SIZE
            if last >= 1 << 48 or last - first > 1_000_000:
                raise ValueError("address or request expansion exceeds bound")
            namespace_id = namespaces.setdefault(namespace, len(namespaces))
            if namespace_id >= 1 << 16:
                raise ValueError("too many namespaces")
            hint = 2 if op == "scan" else 1
            for page in range(first, last + 1):
                out.write(RECORD.pack(timestamp, namespace_id << 48 | page, PAGE_SIZE, hint))
                counts["emitted_pages"] += 1
    if not counts["emitted_pages"]:
        raise ValueError("normalized trace is empty")
    report = {
        "schema_version": 1,
        "format": kind,
        "source_id": source_id,
        "source_group": source_group,
        "split": split,
        "source_url": source_url,
        "license_status": license_status,
        "source_path": str(source.resolve()),
        "source_sha256": raw_sha,
        "normalized_path": str(output.resolve()),
        "normalized_sha256": digest(output),
        "record_bytes": RECORD.size,
        "address_unit": address_unit,
        "operation_semantics": "read/write unavailable in oracleGeneral; treated as demand reads" if kind == "oracle-general" else "writes dropped; retained operations are demand reads",
        "stripped_fields": ["next_access_vtime"] if kind == "oracle-general" else [],
        "counts": counts,
    }
    output.with_suffix(output.suffix + ".json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--format", choices=("oracle-general", "libcachesim-csv", "cloudphysics-csv"), required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--split", choices=("train", "validation", "locked_holdout"), required=True)
    parser.add_argument("--address-unit", choices=("page", "sector", "byte"), required=True)
    parser.add_argument("--expected-sha256")
    parser.add_argument("--source-url", default="")
    parser.add_argument("--license-status", default="unverified")
    parser.add_argument("--time-col")
    parser.add_argument("--key-col")
    parser.add_argument("--size-col")
    parser.add_argument("--op-col")
    parser.add_argument("--namespace-col")
    args = parser.parse_args()
    columns = {k: value for k, value in (("time", args.time_col), ("key", args.key_col), ("size", args.size_col), ("op", args.op_col), ("namespace", args.namespace_col)) if value}
    report = ingest(args.input, args.out, kind=args.format, source_id=args.source_id, source_group=args.group, split=args.split, address_unit=args.address_unit, expected_sha256=args.expected_sha256, source_url=args.source_url, license_status=args.license_status, columns=columns)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
