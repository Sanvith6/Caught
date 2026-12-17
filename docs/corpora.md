# Corpus preparation and Tier 1

The two pinned CloudPhysics files in `manifests/sources.toml` are **format checks**, not a qualified GET-SCAN benchmark. The CSV retains SCSI reads (`28`, `08`, `88`) and drops writes (`2a`, `0a`, `8a`). The oracleGeneral file has no operation field, so its records are treated as demand reads; the `next_access_vtime` field is discarded. The two files share one source group and may never be assigned to different splits. Public dataset provenance and format are documented by [libCacheSim](https://github.com/1a1a11a/libCacheSim#traces) and the [cache dataset catalog](https://github.com/cacheMon/cache_dataset#cloudphysics-traces).

From the repository root, fetch and normalize the pinned samples:

```powershell
$env:UV_CACHE_DIR = 'C:\project\Caught\.uv-cache'
uv sync --frozen
New-Item -ItemType Directory -Force target/public | Out-Null
$base = 'https://raw.githubusercontent.com/1a1a11a/libCacheSim/9fb64effd98517b3939f64b1da806be0ade518fa/data'
Invoke-WebRequest "$base/cloudPhysicsIO.csv" -OutFile target/public/cloudPhysicsIO.csv
Invoke-WebRequest "$base/cloudPhysicsIO.oracleGeneral.bin" -OutFile target/public/cloudPhysicsIO.oracleGeneral.bin
if ((Get-FileHash target/public/cloudPhysicsIO.csv -Algorithm SHA256).Hash.ToLower() -ne '987ff2213050e47d24e8ba6e010d4b3127e51aafef6a76a8a6d43d13b9156fa1') { throw 'CSV checksum mismatch' }
if ((Get-FileHash target/public/cloudPhysicsIO.oracleGeneral.bin -Algorithm SHA256).Hash.ToLower() -ne '65438dd7b2d3dec7ffe8a5c9348045da92de3311f339b7b59c9a0a44e6050dea') { throw 'oracle checksum mismatch' }
uv run --frozen python -m pipeline.ingest --input target/public/cloudPhysicsIO.csv --out target/public/cloudphysics-reads.bin --format cloudphysics-csv --source-url "$base/cloudPhysicsIO.csv" --license-status redistribution-unverified --source-id libcachesim-cloudphysics-sample-csv --group cloudphysics/sample-vm --split train --address-unit sector --expected-sha256 987ff2213050e47d24e8ba6e010d4b3127e51aafef6a76a8a6d43d13b9156fa1
uv run --frozen python -m pipeline.ingest --input target/public/cloudPhysicsIO.oracleGeneral.bin --out target/public/cloudphysics-all.bin --format oracle-general --source-url "$base/cloudPhysicsIO.oracleGeneral.bin" --license-status redistribution-unverified --source-id libcachesim-cloudphysics-sample-oracle --group cloudphysics/sample-vm --split train --address-unit sector --expected-sha256 65438dd7b2d3dec7ffe8a5c9348045da92de3311f339b7b59c9a0a44e6050dea
```

Observed counts: each source has 113,872 input records; the CSV drops 66,898 writes and emits 485,700 normalized 4 KiB page requests; oracleGeneral emits 1,182,153 page requests because it cannot identify writes. The CSV output cannot be compared to oracleGeneral output as a read-only trace. The converter rejects unknown operations, ambiguous page IDs with variable sizes, timestamp regressions, oversized expansions, truncated oracle records, and source checksum mismatches. For a `*.zst` oracleGeneral download, pass the compressed filename directly; the converter streams decompression and hashes the compressed source bytes.

For a full public corpus, assign **at least five independent deployment/volume/capture groups** to Train, Validation, and Locked Holdout before ingesting. Use each source's actual format, checksum, and group in the same `pipeline.ingest` command; then run `uv run --frozen python -m pipeline.split --corpus sidecars --manifest manifests/splits.toml <five-or-more .bin.json sidecars>`. The splitter rejects source-group overlap, identical raw-source hashes across splits, identical normalized traces across splits, and digest mismatches. The converter does not infer that an opaque object ID is a block address; use `--address-unit page` only for documented fixed 4 KiB page IDs.

## Full CloudPhysics block-I/O proxy corpus

The qualified full-capture set uses five independent VM IDs from the [CMU CloudPhysics archive](https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/fast23_glcache/cloudphysics/): `w105`, `w86`, and `w87` in Train; `w89` in Validation; `w103` locked. Their compressed source SHA-256 values are pinned in `manifests/sources.toml`. The normalized traces and sidecars are local under `target/public/cloudphysics`. `oracleGeneral` omits read/write labels; these are block-I/O proxy traces, not proof of GET-SCAN behavior. The future-reference field is discarded by ingestion. Never run MIN, baseline, candidate evaluation, or CPU qualification on `w103` before a valid finalist freeze.

```powershell
$env:UV_CACHE_DIR = 'C:\project\Caught\.uv-cache'
$base = 'https://ftp.pdl.cmu.edu/pub/datasets/twemcacheWorkload/fast23_glcache/cloudphysics'
New-Item -ItemType Directory -Force target/public/cloudphysics | Out-Null
$rows = @(@('w105','train'),@('w86','train'),@('w87','train'),@('w89','validation'),@('w103','locked_holdout'))
foreach ($row in $rows) {
    $id = $row[0]; $split = $row[1]
    $file = "target/public/cloudphysics/$id.oracleGeneral.bin.zst"
    Invoke-WebRequest "$base/$id.oracleGeneral.bin.zst" -OutFile $file
    $expected = (uv run --frozen python -c "import tomllib; from pathlib import Path; s=tomllib.loads(Path('manifests/sources.toml').read_text()); print(next(x['sha256'] for x in s['source'] if x['id']=='cloudphysics-$id'))").Trim()
    if ((Get-FileHash $file -Algorithm SHA256).Hash.ToLower() -ne $expected) { throw "source checksum mismatch: $id" }
    uv run --frozen python -m pipeline.ingest --input $file --out "target/public/cloudphysics/$id.bin" --format oracle-general --source-id "cloudphysics-$id" --group "cloudphysics/$id" --split $split --address-unit sector --source-url "$base/$id.oracleGeneral.bin.zst" --license-status redistribution-unverified --expected-sha256 $expected
}
uv run --frozen python -m pipeline.split --corpus sidecars --manifest manifests/splits.toml target/public/cloudphysics/w105.bin.json target/public/cloudphysics/w86.bin.json target/public/cloudphysics/w87.bin.json target/public/cloudphysics/w89.bin.json target/public/cloudphysics/w103.bin.json
uv run --frozen python -m pipeline.headroom
uv run --frozen python -m pipeline.sample
```

`pipeline.headroom` evaluates full Train and Validation traces at 5% capacity and never opens Holdout. `pipeline.sample` creates three deterministic 100,000-request temporal windows per Train lineage in `manifests/inner-loop.toml`; these are the bounded Tier 1 search workload, while `manifests/splits.toml` remains the full corpus. To rehearse OpenEvolve against that Train sample, set `CAUGHT_SPLITS_MANIFEST` to the absolute `manifests/inner-loop.toml` path and run `uv run --frozen python -m pipeline.run_evolve --mock`. The initial seed must pass the same 2% per-cell regression gate as any mutation; a failure blocks a live run rather than silently admitting it.

For Tier 2, declare Validation finalists and their source digests in `manifests/shortlist.toml`, then run `uv run --frozen python -m pipeline.qualify qualify --repeats 128`. The qualification report records 20 paired CPU trials per Validation cell. `uv run --frozen python -m pipeline.qualify freeze` writes `target/finalist-freeze.json` only if every bootstrap upper bound is at most 1.2. `uv run --frozen python -m pipeline.qualify holdout` verifies the freeze and irreversibly writes `target/finalist-freeze.opened` before one holdout evaluation. Use the separate synthetic manifest for disposable rehearsal.

Immediate offline Train/Validation/Holdout smoke corpus and OpenEvolve dispatch:

```powershell
$env:RUSTUP_TOOLCHAIN = 'stable'
cargo build --locked --release --bin verifier --bin policy-build
uv run --frozen python -m pipeline.split --corpus synthetic-multi --out-root target/corpus --manifest manifests/splits.toml --requests 30000
uv run --frozen python -m pipeline.run_evolve --mock
```

The mock uses the pinned OpenEvolve evaluator and population admission hook. It performs no model call. An API-compatible model endpoint can be used with `uv run --frozen python -m pipeline.run_evolve --endpoint http://127.0.0.1:11434/v1 --model qwen2.5-coder:7b --iterations 100`; set `OPENAI_API_KEY` for an authenticated endpoint. Tier 1 scores only the three Train traces. Validation and Locked Holdout are not passed to `verifier eval` by `pipeline/evaluator.py`.
