mod gradient;
mod intervals;
mod renderer;
mod scene;
#[cfg(test)]
mod tests;

use crust_gpu::{BLOCK_SIZE, Result, Rgba, preview, ray, vec3};

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut portals = Vec::new();
    let mut preview = false;
    let mut profile = false;
    let mut profile_json = None;
    let mut intervals = false;
    let mut input = None;
    let mut output = None;
    let mut adaptive = renderer::adaptive::Options::default();
    let mut rr = None;
    let mut rr_depth = None;
    let mut spp = None;
    let mut sampler = None;
    let mut sampling = None;
    let mut split = None;
    let mut bounded = None;
    let mut aov = None;
    let mut mtlx_kernel = None;
    let mut bake = None;
    let mut builder = None;
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--portal" => portals.push(
                args.next()
                    .ok_or("missing portal coordinates")?
                    .parse::<renderer::Portal>()?,
            ),
            "--intervals" => intervals = true,
            "-i" | "--input" => input = Some(args.next().ok_or("missing USD path")?),
            "--spp" => spp = Some(args.next().ok_or("missing sample count")?.parse::<u32>()?),
            "--rr" => {
                rr = Some(match args.next().as_deref() {
                    Some("off") => renderer::roulette::OFF,
                    Some("throughput") => renderer::roulette::THROUGHPUT,
                    Some("variance") => renderer::roulette::VARIANCE,
                    _ => return Err("--rr expects off, throughput or variance".into()),
                })
            }
            "--rr-depth" => {
                let n = args
                    .next()
                    .ok_or("missing roulette depth")?
                    .parse::<u32>()?;
                if !(1..=32).contains(&n) {
                    return Err("--rr-depth expects 1..=32".into());
                }
                rr_depth = Some(n);
            }
            "--adaptive" => adaptive.enabled = true,
            "--min-spp" => {
                adaptive.enabled = true;
                adaptive.min = Some(args.next().ok_or("missing minimum sample count")?.parse()?);
            }
            "--threshold" => {
                adaptive.enabled = true;
                adaptive.threshold = Some(args.next().ok_or("missing relative error")?.parse()?);
            }
            "--split" => {
                let n = args.next().ok_or("missing split count")?.parse::<u32>()?;
                if !(1..=renderer::MAX_SPLIT).contains(&n) {
                    return Err(format!("--split expects 1..={}", renderer::MAX_SPLIT).into());
                }
                split = Some(n);
            }
            "--sampler" => {
                sampler = Some(renderer::sampler::parse(
                    &args.next().ok_or("missing sampler")?,
                )?)
            }
            "--sampling" => {
                sampling = Some(match args.next().as_deref() {
                    Some("mis") => renderer::MIS,
                    Some("light") => renderer::LIGHT,
                    Some("bsdf") => renderer::BSDF,
                    _ => return Err("--sampling expects mis, light or bsdf".into()),
                })
            }
            "--vndf" => {
                bounded = Some(match args.next().as_deref() {
                    Some("bounded") => true,
                    Some("cap") => false,
                    _ => return Err("--vndf expects bounded or cap".into()),
                })
            }
            "--aov" => {
                aov =
                    Some(match args.next().as_deref() {
                        Some("beauty") => 0,
                        Some("albedo") => 1,
                        Some("normal") => 2,
                        Some("uv") => 3,
                        Some("diffuse") => 4,
                        Some("specular") => 5,
                        Some("direct") => 6,
                        _ => return Err(
                            "--aov expects beauty, albedo, normal, uv, diffuse, specular or direct"
                                .into(),
                        ),
                    })
            }
            "--mtlx-kernel" => {
                use renderer::MtlxMode;
                mtlx_kernel = Some(match args.next().as_deref() {
                    Some("auto") => MtlxMode::Auto,
                    Some("retune") => MtlxMode::Retune,
                    Some("default") => MtlxMode::Default,
                    Some("128") => MtlxMode::TwoBlocks,
                    _ => return Err("--mtlx-kernel expects auto, retune, default or 128".into()),
                });
            }
            "--bake-size" => {
                let n = args.next().ok_or("missing bake size")?.parse::<u32>()?;
                if !(2..=4096).contains(&n) {
                    return Err("--bake-size expects 2..4096".into());
                }
                bake = Some(n);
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
            "--profile" => profile = true,
            "--profile-json" => {
                let file = args.next().ok_or("missing profile JSON path")?;
                if !file.to_ascii_lowercase().ends_with(".json") {
                    return Err("--profile-json expects a .json path".into());
                }
                profile_json = Some(file);
                profile = true;
            }
            "-o" | "--output" => output = Some(args.next().ok_or("missing PNG or EXR path")?),
            "--help" | "-h" => {
                println!(
                    "cargo oxide run -- -i scene.usda [--preview] [--profile] [--profile-json timings.json] [--mtlx-kernel auto|retune|default|128] [--bake-size N] [--aov beauty|albedo|normal|uv|diffuse|specular|direct] [--portal x,y,z,ux,uy,uz,vx,vy,vz] [--split 1..8] [--sampler pcg|sobol|sobolBn] [--sampling mis|light|bsdf] [--vndf bounded|cap] [--bvh msah|greedy|unmerged] [--spp N] [--rr off|throughput|variance] [--rr-depth N] [--adaptive] [--min-spp N] [--threshold R] [-o image.png|image.exr]\nPreview continues until closed. --spp sets the snapshot or headless render count.\nRussian roulette defaults to off for max depth 1–8 and throughput after 8 bounces for max depth 9+.\nAdaptive sampling uses USD defaults. Either override enables it. Threshold 0 disables it.\nWithout -i, run the gradient or select --intervals."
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
            profile,
            profile_json.as_deref(),
            output.as_deref(),
            spp,
            adaptive,
            rr,
            rr_depth,
            builder.unwrap_or_default(),
            bounded.unwrap_or(true),
            sampler,
            sampling.unwrap_or(renderer::MIS),
            split.unwrap_or(1),
            aov.unwrap_or(0),
            bake.unwrap_or(128),
            &portals,
            mtlx_kernel.unwrap_or_default(),
        ),
        _ if profile => Err("--profile and --profile-json require -i".into()),
        _ if rr.is_some() || rr_depth.is_some() => Err("--rr and --rr-depth require -i".into()),
        _ if adaptive.enabled => Err("--adaptive, --min-spp and --threshold require -i".into()),
        _ if !portals.is_empty() => Err("--portal requires -i".into()),
        _ if aov.is_some() || bake.is_some() => Err("--aov and --bake-size require -i".into()),
        _ if split.is_some() => Err("--split requires -i".into()),
        _ if sampler.is_some() => Err("--sampler requires -i".into()),
        _ if sampling.is_some() => Err("--sampling requires -i".into()),
        _ if bounded.is_some() => Err("--vndf requires -i".into()),
        _ if builder.is_some() => Err("--bvh requires -i".into()),
        _ if output.is_some() || spp.is_some() => Err("--spp and --output require -i".into()),
        (_, true) => intervals::run(preview),
        _ => gradient::run(preview),
    }
}
