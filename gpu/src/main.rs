mod examples;
mod gradient;
mod intervals;
#[cfg(test)]
mod tests;

use crust_gpu::{BLOCK_SIZE, Result, Rgba, preview, ray, vec3};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut preview = false;
    let mut intervals = false;
    let mut example = None;
    let mut output = None;
    let mut spp = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--intervals" => intervals = true,
            "--example" => example = Some(args.next().ok_or("missing example name")?),
            "--spp" => spp = Some(args.next().ok_or("missing sample count")?.parse::<u32>()?),
            "--preview" => preview = true,
            "--output" => output = Some(args.next().ok_or("missing PNG path")?),
            "--help" | "-h" => {
                println!(
                    "cargo oxide run -- [--intervals | --example cornell] [--preview] [--spp N] [--output image.png]\nDefault: gradient. --spp and --output are for Cornell only.\nCornell preview runs until closed. --spp sets the PNG snapshot or headless render count."
                );
                return Ok(());
            }
            _ => return Err(format!("unknown argument {arg}").into()),
        }
    }
    match (example.as_deref(), intervals) {
        (Some(_), true) => Err("choose --intervals or --example".into()),
        (Some("cornell"), _) => examples::cornell(preview, output.as_deref(), spp),
        (Some(name), _) => Err(format!("unknown example {name}").into()),
        _ if output.is_some() || spp.is_some() => {
            Err("--spp and --output require --example cornell".into())
        }
        (_, true) => intervals::run(preview),
        _ => gradient::run(preview),
    }
}
