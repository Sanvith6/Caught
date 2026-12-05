use caught_verifier::builder::build;
use std::path::Path;

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 5 || args[1] != "--source" || args[3] != "--out" {
        return Err("usage: policy-build --source POLICY.rs --out POLICY.dll|POLICY.so".into());
    }
    let elapsed = build(Path::new(&args[2]), Path::new(&args[4]))?;
    println!(
        "{{\"compile_ms\":{:.3},\"output\":\"{}\"}}",
        elapsed.as_secs_f64() * 1000.0,
        args[4].replace('\\', "/")
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(2);
    }
}
