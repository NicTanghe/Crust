mod gradient;
mod intervals;
mod renderer;
mod scene;
#[cfg(test)]
mod tests;

use crust_gpu::{BLOCK_SIZE, Result, Rgba, preview, ray, vec3};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut preview = false;
    let mut intervals = false;
    let mut input = None;
    let mut output = None;
    let mut spp = None;
    let mut bounded = None;
    let mut builder = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--intervals" => intervals = true,
            "-i" | "--input" => input = Some(args.next().ok_or("missing USD path")?),
            "--spp" => spp = Some(args.next().ok_or("missing sample count")?.parse::<u32>()?),
            "--vndf" => {
                bounded = Some(match args.next().as_deref() {
                    Some("bounded") => true,
                    Some("cap") => false,
                    _ => return Err("--vndf expects bounded or cap".into()),
                })
            }
            "--bvh" => {
                builder = Some(match args.next().as_deref() {
                    Some("msah") => renderer::Builder::Msah,
                    Some("greedy") => renderer::Builder::Greedy,
                    Some("unmerged") => renderer::Builder::Unmerged,
                    _ => return Err("--bvh expects msah, greedy or unmerged".into()),
                })
            }
            "--preview" => preview = true,
            "-o" | "--output" => output = Some(args.next().ok_or("missing PNG path")?),
            "--help" | "-h" => {
                println!(
                    "cargo oxide run -- -i scene.usda [--preview] [--vndf bounded|cap] [--bvh msah|greedy|unmerged] [--spp N] [-o image.png]\nPreview continues until closed. --spp sets the PNG snapshot or headless render count.\nWithout -i, run the gradient or select --intervals."
                );
                return Ok(());
            }
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    match (input, intervals) {
        (Some(_), true) => Err("choose --intervals or -i".into()),
        (Some(path), false) => renderer::run(
            std::path::Path::new(&path),
            preview,
            output.as_deref(),
            spp,
            builder.unwrap_or_default(),
            bounded.unwrap_or(true),
        ),
        _ if bounded.is_some() => Err("--vndf requires -i".into()),
        _ if builder.is_some() => Err("--bvh requires -i".into()),
        _ if output.is_some() || spp.is_some() => Err("--spp and --output require -i".into()),
        (_, true) => intervals::run(preview),
        _ => gradient::run(preview),
    }
}
