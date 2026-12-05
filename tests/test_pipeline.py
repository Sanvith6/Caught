import asyncio
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.evaluator import ROOT, admit_candidate, strict_json
from pipeline.ingest import digest, ingest
from pipeline.split import make_synthetic, write_manifest
from pipeline.qualify import holdout, strict_bench, upper_bound


class CorpusPipelineTest(unittest.TestCase):
    def test_ingestion_future_field_and_split_isolation(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
            root = Path(directory)
            raw = root / "oracle.bin"
            raw.write_bytes(b"".join(struct.pack("<IQIq", *row) for row in [
                (1, 8, 4096, 777_777), (2, 16, 512, -1), (3, 24, 0, 999_999)
            ]))
            output = root / "normalized.bin"
            report = ingest(raw, output, kind="oracle-general", source_id="oracle-test",
                            source_group="test/oracle", split="train", address_unit="sector",
                            expected_sha256=digest(raw))
            self.assertEqual(report["counts"], {"input_events": 3, "emitted_pages": 2,
                                                "dropped_write": 0, "dropped_zero_size": 1})
            self.assertEqual([row[1] for row in struct.iter_unpack("<QQIB", output.read_bytes())], [1, 2])
            self.assertEqual(report["stripped_fields"], ["next_access_vtime"])
            self.assertNotIn(b"777777", output.read_bytes())
            csv_source = root / "cloud.csv"
            csv_source.write_text("version,time,op,size,lbn\n1,1,28,8192,0\n1,2,2a,4096,8\n", encoding="utf-8")
            cloud = ingest(csv_source, root / "cloud.bin", kind="cloudphysics-csv",
                           source_id="cloud-test", source_group="test/cloud", split="train",
                           address_unit="sector")
            self.assertEqual(cloud["counts"]["emitted_pages"], 2)
            self.assertEqual(cloud["counts"]["dropped_write"], 1)
            generic = root / "generic.csv"
            generic.write_text("time,obj_id,obj_size,op\n1,7,4096,get\n2,8,4096,write\n", encoding="utf-8")
            generic_report = ingest(generic, root / "generic.bin", kind="libcachesim-csv",
                                    source_id="generic-test", source_group="test/generic",
                                    split="train", address_unit="page")
            self.assertEqual(generic_report["counts"]["emitted_pages"], 1)
            self.assertEqual(generic_report["counts"]["dropped_write"], 1)
            import zstandard
            compressed = root / "oracle.zst"
            compressed.write_bytes(zstandard.ZstdCompressor().compress(raw.read_bytes()))
            compressed_report = ingest(compressed, root / "decompressed.bin", kind="oracle-general",
                                       source_id="compressed-test", source_group="test/compressed",
                                       split="train", address_unit="sector")
            self.assertEqual(compressed_report["counts"]["emitted_pages"], 2)

            sidecars = make_synthetic(root / "families", 1_000)
            manifest = write_manifest(sidecars, root / "splits.toml")
            self.assertEqual([manifest[name]["group_count"] for name in ("train", "validation", "locked_holdout")], [3, 1, 1])
            bad = json.loads(sidecars[-1].read_text(encoding="utf-8"))
            bad["source_group"] = "synthetic/get-skew"
            sidecars[-1].write_text(json.dumps(bad), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "source-group overlap"):
                write_manifest(sidecars, root / "bad.toml")

    def test_strict_report_rejects_duplicate_and_nonfinite(self):
        for source in ['{"schema_version":2,"schema_version":2,"unique_pages":1,"cells":[]}',
                       '{"schema_version":2,"unique_pages":1,"cells":[NaN]}']:
            with self.assertRaises(ValueError):
                strict_json(source)
        forged = {"schema_version": 2, "unique_pages": 100, "cells": [{
            "policy": "candidate", "percent": 1, "capacity": 1,
            "requests": 10, "hits": 0, "misses": 10, "evictions": 9,
            "max_probes": 16, "hot_path_allocations": 1,
        }]}
        with self.assertRaisesRegex(ValueError, "allocation"):
            strict_json(json.dumps(forged))

    def test_cpu_qualification_parser_and_fixed_bootstrap(self):
        sample = {"schema_version": 1, "policy": "candidate", "lookup": "resident",
                  "percent": 5, "capacity": 10, "requests": 1_000_000, "repeats": 1,
                  "misses": 300_000, "cpu_ns": 250_000_000,
                  "ns_per_request": 250.0, "max_probes": 16, "hot_path_allocations": 0}
        self.assertEqual(strict_bench(json.dumps(sample), "candidate", 5, 1)["misses"], 300_000)
        self.assertEqual(upper_bound([1.1] * 20), 1.1)
        for key, value in (("hot_path_allocations", 1), ("max_probes", 17), ("cpu_ns", 0)):
            bad = dict(sample, **{key: value})
            with self.assertRaises(ValueError):
                strict_bench(json.dumps(bad), "candidate", 5, 1)
        with self.assertRaises(ValueError):
            strict_bench(json.dumps(sample)[:-1] + ',"misses":2}', "candidate", 5, 1)

    def test_holdout_requires_matching_freeze_before_open_marker(self):
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
            path = Path(directory) / "freeze.json"
            path.write_text(json.dumps({"status": "qualified", "splits_path": "wrong"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                holdout(path, ROOT / "manifests/splits.toml", Path(directory) / "holdout.json")
            self.assertFalse(path.with_suffix(".opened").exists())

    def test_pinned_openevolve_entrypoint_and_population_exclusion(self):
        from openevolve.config import Config
        from openevolve.database import Program, ProgramDatabase
        from openevolve.evaluator import Evaluator
        from openevolve.population import PopulationStrategy

        suffix = ".exe" if os.name == "nt" else ""
        debug = ROOT / "target/debug"
        self.assertTrue((debug / ("verifier" + suffix)).exists(), "run cargo test --locked first")
        with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
            root = Path(directory)
            manifest = root / "splits.toml"
            splits = write_manifest(make_synthetic(root / "families", 30_000), manifest)
            for split in ("validation", "locked_holdout"):
                (ROOT / splits[split]["traces"][0]["path"]).unlink()
            with patch.dict(os.environ, {"OPENAI_API_KEY": "offline-test"}):
                config = Config.from_yaml(ROOT / "config/evolve.yaml")
            evaluator = Evaluator(config.evaluator, str(ROOT / "pipeline/evaluator.py"), suffix=".rs")
            database = ProgramDatabase(config.database, population_strategy=PopulationStrategy(admit=admit_candidate))
            seed = (ROOT / "policies/seed.rs").read_text(encoding="utf-8")
            accepted_code = seed.replace("state.regs[0].wrapping_add(1)", "state.regs[0].wrapping_add(2)", 1)
            penalized_code = seed.replace("ctx.is_sequential && ctx.stride_run >= 12", "ctx.fill_ratio_pct >= 90")
            invalid = seed.replace("*meta = 0;", "loop {}\n    *meta = 0;")
            environment = {"CAUGHT_SPLITS_MANIFEST": str(manifest),
                           "CAUGHT_VERIFIER": str(debug / ("verifier" + suffix)),
                           "CAUGHT_POLICY_BUILD": str(debug / ("policy-build" + suffix)),
                           "CAUGHT_EVAL_CACHE": str(root / "cache")}
            try:
                with patch.dict(os.environ, environment):
                    accepted = asyncio.run(evaluator.evaluate_program(accepted_code, "accepted"))
                    penalized = asyncio.run(evaluator.evaluate_program(penalized_code, "penalized"))
                    rejected = asyncio.run(evaluator.evaluate_program(invalid, "rejected"))
            finally:
                evaluator._executor.shutdown(wait=True)
            self.assertIn("combined_score", accepted)
            self.assertIn("eligible_for_promotion", accepted)
            self.assertLess(penalized["combined_score"], -1.0)
            self.assertFalse(penalized["eligible_for_promotion"])
            self.assertEqual(rejected["failure_category"], "ast_rejected")
            self.assertIn("positive AST whitelist", rejected["error_message"])
            self.assertIsNotNone(database.add(Program(id="accepted", code=accepted_code, metrics=accepted), iteration=0))
            self.assertIsNotNone(database.add(Program(id="penalized", code=penalized_code, metrics=penalized), iteration=1))
            self.assertIsNone(database.add(Program(id="rejected", code=invalid, metrics=rejected), iteration=2))
            self.assertEqual(set(database.programs), {"accepted", "penalized"})
            self.assertNotIn("rejected", database.archive)
            self.assertNotEqual(database.best_program_id, "rejected")


if __name__ == "__main__":
    unittest.main()
