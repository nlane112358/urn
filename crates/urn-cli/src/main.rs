// crates/urn-cli/src/main.rs
use std::env;
use std::fs;
use std::io::{self, Read};
use std::process;
use urn::Mlp;

fn main() {
    if let Err(msg) = run() {
        eprintln!("urn: {msg}");
        process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let mut weights_path: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "-w" | "--weights" => {
                i += 1;
                weights_path = args.get(i).cloned();
            }
            "-h" | "--help" => {
                eprintln!("usage: urn -w <model.safetensors> < input.txt");
                return Ok(());
            }
            other => return Err(format!("unknown argument: {other}")),
        }
        i += 1;
    }

    let path = weights_path.ok_or("missing -w <model.safetensors>")?;
    let bytes = fs::read(&path).map_err(|e| format!("read {path}: {e}"))?;
    let model = Mlp::from_bytes(&bytes).map_err(|e| format!("load weights: {e:?}"))?;

    let mut raw = String::new();
    io::stdin()
        .read_to_string(&mut raw)
        .map_err(|e| format!("read stdin: {e}"))?;

    let input: Vec<f32> = raw
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|s| !s.is_empty())
        .map(|s| s.parse::<f32>().map_err(|e| format!("bad float '{s}': {e}")))
        .collect::<Result<_, _>>()?;

    if input.is_empty() {
        return Err("empty input on stdin".into());
    }

    let out = model
        .forward(&input)
        .map_err(|e| format!("inference failed: {e:?}"))?;

    let line = out
        .iter()
        .map(|v| format!("{v:.6}"))
        .collect::<Vec<_>>()
        .join(" ");
    println!("{line}");
    Ok(())
}
