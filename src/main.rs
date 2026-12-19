use caught_verifier::cpu::thread_cpu_ns;
use caught_verifier::lookup::LookupMode;
use caught_verifier::policy::candidate::{replay_with_diagnostics, replay_with_lookup, ScanGuard};
use caught_verifier::policy::dynamic::DynamicPolicy;
use caught_verifier::policy::oracle::belady;
use caught_verifier::policy::s3fifo::s3fifo;
use caught_verifier::policy::sieve::{sieve, sieve_with_lookup};
use caught_verifier::replay::lru;
use caught_verifier::trace::Trace;
use std::env;
use std::path::Path;

fn ratio_json(numerator: usize, denominator: usize) -> String {
    if denominator == 0 {
        "null".to_owned()
    } else {
        format!("{:.12}", numerator as f64 / denominator as f64)
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    if args.get(1).is_some_and(|arg| arg == "bench") {
        return bench(&args);
    }
    if args.len() == 3 && args[1] == "kv-baseline" {
        let trace = caught_verifier::kv::KvTrace::load(Path::new(&args[2]))
            .unwrap_or_else(|e| panic!("{e}"));
        let mut cells = Vec::new();
        for pct in [5usize, 10, 20] {
            for res in [
                caught_verifier::kv::replay_vllm_lru(&trace, pct),
                caught_verifier::kv::replay_s3fifo(&trace, pct),
                caught_verifier::kv::replay_oracle_min(&trace, pct),
            ] {
                cells.push(format!(
                    "{{\"policy\":\"{}\",\"percent\":{},\"capacity\":{},\"requests\":{},\"total_blocks\":{},\"block_hits\":{},\"block_hit_rate_pct\":{:.4},\"prefill_cost_saved_pct\":{:.4}}}",
                    res.policy, res.percent, res.capacity, res.requests, res.total_blocks, res.block_hits, res.block_hit_rate_pct, res.prefill_cost_saved_pct
                ));
            }
        }
        println!(
            "{{\"unique_blocks\":{},\"cells\":[{}]}}",
            trace.unique_blocks,
            cells.join(",")
        );
        return Ok(());
    }
    if args.len() >= 5 && args[1] == "kv-bench" {
        let mut pol = DynamicPolicy::load(Path::new(&args[2]))?;
        let trace = caught_verifier::kv::KvTrace::load(Path::new(&args[3]))?;
        let pct: usize = args[4].parse().map_err(|_| "bad percent".to_string())?;
        let trials: usize = if args.len() >= 6 {
            args[5].parse().map_err(|_| "bad trials".to_string())?
        } else {
            20
        };
        let _ = caught_verifier::kv::replay_kv_candidate(&trace, pct, &mut pol);
        let _ = caught_verifier::kv::replay_vllm_lru(&trace, pct);
        let _ = caught_verifier::kv::replay_s3fifo(&trace, pct);
        let mut cand_ns = Vec::with_capacity(trials);
        let mut lru_ns = Vec::with_capacity(trials);
        let mut s3_ns = Vec::with_capacity(trials);
        for t in 0..trials {
            if t % 2 == 0 {
                let t0 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_kv_candidate(&trace, pct, &mut pol);
                cand_ns.push(t0.elapsed().as_nanos() as f64);
                let t1 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_vllm_lru(&trace, pct);
                lru_ns.push(t1.elapsed().as_nanos() as f64);
                let t2 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_s3fifo(&trace, pct);
                s3_ns.push(t2.elapsed().as_nanos() as f64);
            } else {
                let t2 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_s3fifo(&trace, pct);
                s3_ns.push(t2.elapsed().as_nanos() as f64);
                let t1 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_vllm_lru(&trace, pct);
                lru_ns.push(t1.elapsed().as_nanos() as f64);
                let t0 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_kv_candidate(&trace, pct, &mut pol);
                cand_ns.push(t0.elapsed().as_nanos() as f64);
            }
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let cm = median(&mut cand_ns);
        let lm = median(&mut lru_ns);
        let sm = median(&mut s3_ns);
        let tb = trace.total_blocks.max(1) as f64;
        println!(
            "{{\"trials\":{},\"total_blocks\":{},\"cand_ms\":{:.3},\"lru_ms\":{:.3},\"s3fifo_ms\":{:.3},\"cand_ns_per_block\":{:.2},\"lru_ns_per_block\":{:.2},\"s3fifo_ns_per_block\":{:.2},\"ratio_vs_lru\":{:.4},\"ratio_vs_s3fifo\":{:.4}}}",
            trials,
            trace.total_blocks,
            cm / 1e6,
            lm / 1e6,
            sm / 1e6,
            cm / tb,
            lm / tb,
            sm / tb,
            cm / lm.max(1.0),
            cm / sm.max(1.0)
        );
        return Ok(());
    }
    if args.len() >= 4 && args[1] == "kv-eval" {
        let mut pol = DynamicPolicy::load(Path::new(&args[2]))?;
        let trace = caught_verifier::kv::KvTrace::load(Path::new(&args[3]))?;
        let percents: Vec<usize> = if args.len() == 5 {
            vec![args[4].parse().map_err(|_| "bad percent".to_string())?]
        } else {
            vec![5, 10, 20]
        };
        let mut cells = Vec::new();
        for pct in percents {
            let (res, allocs) = caught_verifier::kv::replay_kv_candidate(&trace, pct, &mut pol);
            cells.push(format!(
                "{{\"policy\":\"{}\",\"percent\":{},\"capacity\":{},\"requests\":{},\"total_blocks\":{},\"block_hits\":{},\"block_hit_rate_pct\":{:.4},\"prefill_cost_saved_pct\":{:.4},\"hot_path_allocations\":{}}}",
                res.policy, res.percent, res.capacity, res.requests, res.total_blocks, res.block_hits, res.block_hit_rate_pct, res.prefill_cost_saved_pct, allocs
            ));
        }
        println!(
            "{{\"unique_blocks\":{},\"cells\":[{}]}}",
            trace.unique_blocks,
            cells.join(",")
        );
        return Ok(());
    }
    if args.len() >= 5 && args[1] == "kv-bench" {
        let mut pol = DynamicPolicy::load(Path::new(&args[2]))?;
        let trace = caught_verifier::kv::KvTrace::load(Path::new(&args[3]))?;
        let pct: usize = args[4].parse().map_err(|_| "bad percent".to_string())?;
        let trials: usize = if args.len() >= 6 {
            args[5].parse().map_err(|_| "bad trials".to_string())?
        } else {
            20
        };
        let _ = caught_verifier::kv::replay_kv_candidate(&trace, pct, &mut pol);
        let _ = caught_verifier::kv::replay_vllm_lru(&trace, pct);
        let _ = caught_verifier::kv::replay_s3fifo(&trace, pct);
        let mut cand_ns = Vec::with_capacity(trials);
        let mut lru_ns = Vec::with_capacity(trials);
        let mut s3_ns = Vec::with_capacity(trials);
        for t in 0..trials {
            if t % 2 == 0 {
                let t0 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_kv_candidate(&trace, pct, &mut pol);
                cand_ns.push(t0.elapsed().as_nanos() as f64);
                let t1 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_vllm_lru(&trace, pct);
                lru_ns.push(t1.elapsed().as_nanos() as f64);
                let t2 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_s3fifo(&trace, pct);
                s3_ns.push(t2.elapsed().as_nanos() as f64);
            } else {
                let t2 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_s3fifo(&trace, pct);
                s3_ns.push(t2.elapsed().as_nanos() as f64);
                let t1 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_vllm_lru(&trace, pct);
                lru_ns.push(t1.elapsed().as_nanos() as f64);
                let t0 = std::time::Instant::now();
                let _ = caught_verifier::kv::replay_kv_candidate(&trace, pct, &mut pol);
                cand_ns.push(t0.elapsed().as_nanos() as f64);
            }
        }
        let median = |v: &mut Vec<f64>| {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[v.len() / 2]
        };
        let cm = median(&mut cand_ns);
        let lm = median(&mut lru_ns);
        let sm = median(&mut s3_ns);
        let tb = trace.total_blocks.max(1) as f64;
        println!(
            "{{\"trials\":{},\"total_blocks\":{},\"cand_ms\":{:.3},\"lru_ms\":{:.3},\"s3fifo_ms\":{:.3},\"cand_ns_per_block\":{:.2},\"lru_ns_per_block\":{:.2},\"s3fifo_ns_per_block\":{:.2},\"ratio_vs_lru\":{:.4},\"ratio_vs_s3fifo\":{:.4}}}",
            trials,
            trace.total_blocks,
            cm / 1e6,
            lm / 1e6,
            sm / 1e6,
            cm / tb,
            lm / tb,
            sm / tb,
            cm / lm.max(1.0),
            cm / sm.max(1.0)
        );
        return Ok(());
    }
    let (trace_path, mut dynamic, policies): (&str, Option<DynamicPolicy>, &[&str]) = if (args
        .len()
        == 3
        || (args.len() == 5 && args[3] == "--percent"))
        && args[1] == "baseline"
    {
        (
            &args[2],
            None,
            &["belady", "lru", "sieve", "s3fifo", "scanguard"],
        )
    } else if args.len() == 6 && args[1] == "eval" && args[2] == "--policy" && args[4] == "--trace"
    {
        (
            &args[5],
            Some(DynamicPolicy::load(Path::new(&args[3]))?),
            &["candidate"],
        )
    } else {
        return Err("usage: verifier baseline TRACE.bin | verifier eval --policy POLICY.dll|POLICY.so --trace TRACE.bin".into());
    };
    let trace = Trace::read(Path::new(trace_path))?;
    print!(
        "{{\"schema_version\":2,\"unique_pages\":{},\"cells\":[",
        trace.unique_pages
    );
    let mut first = true;
    let percents: Vec<usize> = if args.len() == 5 && args[1] == "baseline" {
        let percent = args[4].parse().map_err(|_| "invalid percent")?;
        if ![1, 5, 15].contains(&percent) {
            return Err("percent must be 1, 5, or 15".into());
        }
        vec![percent]
    } else {
        vec![1, 5, 15]
    };
    for percent in percents {
        let capacity = trace.capacity(percent);
        for &name in policies {
            let (counts, diagnostics) = match name {
                "belady" => (belady(&trace, capacity), None),
                "lru" => (lru(&trace, capacity), None),
                "sieve" => (sieve(&trace, capacity), None),
                "s3fifo" => (s3fifo(&trace, capacity), None),
                "candidate" => {
                    let (counts, diagnostics) = replay_with_diagnostics(
                        &trace,
                        capacity,
                        dynamic.as_mut().expect("eval policy loaded"),
                    )?;
                    (counts, Some(diagnostics))
                }
                _ => {
                    let (counts, diagnostics) =
                        replay_with_diagnostics(&trace, capacity, &mut ScanGuard)?;
                    (counts, Some(diagnostics))
                }
            };
            if !first {
                print!(",");
            }
            first = false;
            print!("{{\"policy\":\"{name}\",\"percent\":{percent},\"capacity\":{capacity},\"requests\":{},\"hits\":{},\"misses\":{},\"evictions\":{}", counts.requests, counts.hits, counts.misses, counts.evictions);
            print!(
                ",\"get_requests\":{},\"get_misses\":{},\"scan_requests\":{},\"scan_misses\":{},\"overall_miss_ratio\":{},\"get_miss_ratio\":{},\"scan_miss_ratio\":{}",
                counts.ops.get_requests,
                counts.ops.get_misses,
                counts.ops.scan_requests,
                counts.ops.scan_misses,
                ratio_json(counts.misses, counts.requests),
                ratio_json(counts.ops.get_misses, counts.ops.get_requests),
                ratio_json(counts.ops.scan_misses, counts.ops.scan_requests),
            );
            if let Some(diagnostics) = diagnostics {
                print!(
                    ",\"bypasses\":{},\"scan_bypasses\":{},\"get_bypasses\":{},\"scan_bypass_rate_on_scan\":{},\"scan_bypass_rate_on_get\":{},\"forced_evictions\":{},\"max_probes\":{},\"hot_path_allocations\":{}",
                    diagnostics.bypasses,
                    diagnostics.scan_bypasses,
                    diagnostics.get_bypasses,
                    ratio_json(diagnostics.scan_bypasses, counts.ops.scan_requests),
                    ratio_json(diagnostics.get_bypasses, counts.ops.get_requests),
                    diagnostics.forced_evictions,
                    diagnostics.max_probes,
                    diagnostics.hot_path_allocations,
                );
            }
            print!("}}");
        }
    }
    println!("]}}");
    Ok(())
}

fn bench(args: &[String]) -> Result<(), String> {
    if ![12, 14].contains(&args.len())
        || args[2] != "--policy"
        || args[4] != "--trace"
        || args[6] != "--percent"
        || args[8] != "--lookup"
        || args[10] != "--library"
        || (args.len() == 14 && args[12] != "--repeats")
    {
        return Err("usage: verifier bench --policy sieve|candidate --trace TRACE --percent 1|5|15 --lookup dense|resident --library POLICY.dll|POLICY.so|- [--repeats N]".into());
    }
    let percent: usize = args[7].parse().map_err(|_| "invalid percent")?;
    if ![1, 5, 15].contains(&percent) {
        return Err("percent must be 1, 5, or 15".into());
    }
    let lookup = match args[9].as_str() {
        "dense" => LookupMode::Dense,
        "resident" => LookupMode::Resident,
        _ => return Err("lookup must be dense or resident".into()),
    };
    let trace = Trace::read(Path::new(&args[5]))?;
    let capacity = trace.capacity(percent);
    let repeats: usize = if args.len() == 14 {
        args[13].parse().map_err(|_| "invalid repeats")?
    } else {
        1
    };
    if !(1..=10_000).contains(&repeats) {
        return Err("repeats out of bounds".into());
    }
    let mut dynamic = if args[3] == "candidate" {
        Some(DynamicPolicy::load(Path::new(&args[11]))?)
    } else {
        None
    };
    let start = thread_cpu_ns()?;
    let mut misses = 0;
    let mut probes = 0;
    let mut allocations = 0;
    for _ in 0..repeats {
        let (counts, trial_probes, trial_allocations) = match args[3].as_str() {
            "sieve" => (sieve_with_lookup(&trace, capacity, lookup), 0, 0),
            "candidate" => {
                let (counts, diagnostics) = replay_with_lookup(
                    &trace,
                    capacity,
                    dynamic.as_mut().expect("candidate loaded"),
                    lookup,
                )?;
                (
                    counts,
                    diagnostics.max_probes,
                    diagnostics.hot_path_allocations,
                )
            }
            _ => return Err("policy must be sieve or candidate".into()),
        };
        misses = counts.misses;
        probes = probes.max(trial_probes);
        allocations += trial_allocations;
    }
    let elapsed = thread_cpu_ns()?
        .checked_sub(start)
        .ok_or("CPU clock moved backward")?;
    println!(
        "{{\"schema_version\":1,\"policy\":\"{}\",\"lookup\":\"{}\",\"percent\":{},\"capacity\":{},\"requests\":{},\"repeats\":{},\"misses\":{},\"cpu_ns\":{},\"ns_per_request\":{:.9},\"max_probes\":{},\"hot_path_allocations\":{}}}",
        args[3], args[9], percent, capacity, trace.requests.len(), repeats, misses, elapsed,
        elapsed as f64 / (trace.requests.len() * repeats) as f64, probes, allocations
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
