"""Pinned OpenEvolve runner with explicit failure admission and CI mock mode."""

import argparse
import asyncio
import json
import os
import tempfile
from pathlib import Path

from openevolve.api import run_evolution
from openevolve.config import Config
from openevolve.database import Program, ProgramDatabase
from openevolve.evaluator import Evaluator
from openevolve.population import PopulationStrategy

from pipeline.evaluator import ROOT, admit_candidate


def mock_run(config: Config) -> dict:
    evaluator = Evaluator(config.evaluator, str(ROOT / "pipeline/evaluator.py"), suffix=".rs")
    database = ProgramDatabase(config.database, population_strategy=PopulationStrategy(admit=admit_candidate))
    seed = (ROOT / "policies/seed.rs").read_text(encoding="utf-8")
    accepted_code = seed.replace("state.regs[0].wrapping_add(1)", "state.regs[0].wrapping_add(2)", 1)
    with tempfile.TemporaryDirectory(dir=ROOT / "target") as directory:
        accepted_path = Path(directory) / "accepted.rs"
        rejected_path = Path(directory) / "rejected.rs"
        accepted_path.write_text(accepted_code, encoding="utf-8")
        rejected_path.write_text(seed.replace("*meta = 0;", "loop {}\n    *meta = 0;"), encoding="utf-8")
        accepted = asyncio.run(evaluator.evaluate_program(accepted_code, "mock-accepted"))
        rejected = asyncio.run(evaluator.evaluate_program(rejected_path.read_text(), "mock-rejected"))
        accepted_id = database.add(Program(id="mock-accepted", code=accepted_code, metrics=accepted), iteration=0)
        rejected_id = database.add(Program(id="mock-rejected", code=rejected_path.read_text(), metrics=rejected), iteration=1)
    evaluator._executor.shutdown(wait=True)
    return {"accepted": accepted_id is not None, "rejected_excluded": rejected_id is None,
            "population": len(database.programs), "metrics": accepted}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--endpoint")
    parser.add_argument("--model")
    parser.add_argument("--api-key-env", default="GEMINI_API_KEY")
    parser.add_argument("--base-url-env", default="GEMINI_BASE_URL")
    parser.add_argument("--iterations", type=int, default=100)
    args = parser.parse_args()
    config = Config.from_yaml(ROOT / "config/evolve.yaml")
    if args.mock:
        config.llm.api_key = "offline-mock"
        print(json.dumps(mock_run(config), sort_keys=True))
        return
    endpoint = args.endpoint or os.getenv(args.base_url_env)
    if endpoint:
        config.llm.api_base = endpoint
    if args.model:
        config.llm.primary_model = args.model
    api_key = os.getenv(args.api_key_env) or os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(f"set {args.api_key_env} or OPENAI_API_KEY")
    config.llm.api_key = api_key
    config.llm.update_model_params({"api_base": config.llm.api_base, "api_key": config.llm.api_key,
                                    "name": config.llm.primary_model}, overwrite=True)
    result = run_evolution(initial_program=ROOT / "policies/seed.rs",
                           evaluator=ROOT / "pipeline/evaluator.py", config=config,
                           iterations=args.iterations, output_dir=str(ROOT / "target/evolve-frontier"),
                           cleanup=False, population_strategy=PopulationStrategy(admit=admit_candidate))
    best_path = ROOT / "target/evolve-frontier/best.rs"
    if result.best_code:
        best_path.parent.mkdir(parents=True, exist_ok=True)
        best_path.write_text(result.best_code, encoding="utf-8")
    print(json.dumps({"best_score": result.best_score,
                      "best_path": str(best_path) if result.best_code else None,
                      "best_metrics": result.metrics}, sort_keys=True))


if __name__ == "__main__":
    main()
