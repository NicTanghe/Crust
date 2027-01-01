use super::*;
use crate::Result;
use crust_core::{
    Vec3A,
    mtlx::{
        Bsdf, Closure, Closures, Op, Program, ScatterMode, ShadeCtx, Val, reflectivity_from_ior,
    },
    snapshot::Shape,
};

fn vec(v: Vec3A) -> Vec3 {
    Vec3::new(v.x, v.y, v.z)
}

fn parameter(node: &Closure, slots: &[Val]) -> Result<Param> {
    let get = |i: u32| slots[i as usize];
    let scalar = |i| get(i).x();
    let rgb = |i| vec(get(i).rgb());
    let mut p = Param {
        color: WHITE,
        normal: Vec3::Z,
        weight: 1.,
        ior: 0.,
        alpha: 0.,
        alpha_y: 0.,
        rotation: 0.,
        tangent: Vec3::ZERO,
        f82: Vec3::ZERO,
    };
    match node {
        Closure::Leaf(l) => {
            p.weight = scalar(l.weight).clamp(0., 1.);
            if let Some(i) = l.normal {
                p.normal = rgb(i);
            }
            p.tangent = l.tangent.map_or(Vec3::ZERO, rgb);
            p.rotation = l.rotation.map_or(0., scalar);
            let rough = |i| {
                let r = get(i);
                (
                    r.x().clamp(0., 1.),
                    if r.arity > 1 { r.v[1] } else { r.x() }.clamp(0., 1.),
                )
            };
            match l.bsdf {
                Bsdf::Diffuse {
                    color, roughness, ..
                } => {
                    p.color = rgb(color);
                    p.alpha = scalar(roughness).clamp(0., 1.);
                }
                Bsdf::Dielectric {
                    tint,
                    ior,
                    roughness,
                    thin_film: None,
                    ..
                } => {
                    p.ior = scalar(ior);
                    (p.alpha, p.alpha_y) = rough(roughness);
                    p.color = rgb(tint);
                    if !p.ior.is_finite() || p.ior < 1. {
                        return Err("Unsupported MaterialX dielectric IOR".into());
                    }
                }
                Bsdf::Conductor {
                    ior,
                    extinction,
                    roughness,
                    thin_film: None,
                } => {
                    let n = get(ior).rgb();
                    let k = get(extinction).rgb();
                    let f0 = reflectivity_from_ior(n, k);
                    // Match complex-IOR Fresnel at the peak of the F82 correction.
                    let edge = crust_core::closure::bsdl::conductor_fresnel(1. / 7., n, k);
                    let x = 6.0_f32 / 7.;
                    let schlick = f0 + (Vec3A::ONE - f0) * x.powi(5);
                    p.color = vec(f0);
                    p.f82 = vec((schlick - edge) * (7. / x.powi(6)));
                    (p.alpha, p.alpha_y) = rough(roughness);
                }
                Bsdf::Schlick {
                    color0,
                    color82,
                    color90,
                    exponent,
                    roughness,
                    thin_film: None,
                    mode: ScatterMode::R,
                } => {
                    if rgb(color90) != WHITE || scalar(exponent) != 5. {
                        return Err("MaterialX requires Schlick F90=white and exponent 5".into());
                    }
                    p.color = rgb(color0);
                    (p.alpha, p.alpha_y) = rough(roughness);
                    p.f82 = super::super::fresnel::coefficient(p.color, rgb(color82));
                }
                _ => {
                    return Err(format!(
                        "Unsupported MaterialX closure or thin film: {}",
                        l.bsdf.category()
                    )
                    .into());
                }
            }
        }
        Closure::Multiply { weight, .. } => {
            p.color = vec(get(*weight).rgb().clamp(Vec3A::ZERO, Vec3A::ONE))
        }
        Closure::Mix { mix, .. } => p.weight = scalar(*mix).clamp(0., 1.),
        _ => {}
    }
    Ok(p)
}

impl Atlas {
    /// Compile the closure tree and device program. Only unsupported static
    /// patterns require sampling a parameter grid.
    pub(crate) fn bake(
        &mut self,
        program: &Program,
        closures: &Closures,
        shape: &Shape,
        size: u32,
    ) -> Result<Chart> {
        if closures.volume.is_some() {
            return Err("MaterialX volumes are unsupported".into());
        }
        for op in &program.ops {
            match op {
                Op::Texture { tex: None, .. } => {
                    return Err("MaterialX image asset unavailable".into());
                }
                Op::Curve { .. } | Op::Primvar { .. } => {
                    return Err(
                        format!("MaterialX operation cannot be baked in UV space: {op:?}").into(),
                    );
                }
                _ => {}
            }
        }
        let edf = self.edf(program, closures)?;
        let coverage = self.coverage(program, closures.opacity)?;
        let reads_chart = program.reads_chart();
        // Keep visibility operations out of the BSDF evaluator.
        let mut shading = closures.clone();
        shading.opacity = None;
        if shading.root.is_none() && !shading.emission.is_empty() {
            shading.root = Some(shading.nodes.len() as u32);
            shading.nodes.push(Closure::Empty);
        }
        shading.emission.clear();
        // Flattening can leave the unselected branches of a constant mix.
        let mut live = vec![false; shading.nodes.len()];
        live[shading.root.ok_or("Missing MaterialX BSDF")? as usize] = true;
        for (i, node) in shading.nodes.iter().enumerate().rev() {
            if !live[i] {
                continue;
            }
            match *node {
                Closure::Layer { top: a, base: b }
                | Closure::Mix { fg: a, bg: b, .. }
                | Closure::Add { a, b } => {
                    live[a as usize] = true;
                    live[b as usize] = true;
                }
                Closure::Multiply { input, .. } => live[input as usize] = true,
                _ => {}
            }
        }
        for (node, used) in shading.nodes.iter_mut().zip(live) {
            if !used {
                *node = Closure::Empty;
            }
        }
        let mut roots = Vec::new();
        shading.for_each_slot(|s| roots.push(*s));
        let (shading_program, remap) = program.optimize(&roots);
        shading.for_each_slot(|s| *s = remap[*s as usize].expect("shading root survives"));
        let (program, closures) = (&shading_program, &shading);
        let (first, instructions, registers) = self.compile(program, closures, &[])?;
        let native = instructions != 0;
        let resolution = if !native && program.reads_chart() {
            size
        } else {
            1
        };
        let (mut lo, mut hi) = ([0., 0.], [1., 1.]);
        if reads_chart && let Shape::Mesh { uvs, .. } = shape {
            let corners = uvs
                .as_ref()
                .ok_or("MaterialX texture requires mesh primvars:st")?;
            if corners.iter().flatten().flatten().any(|v| !v.is_finite()) {
                return Err("Invalid mesh UV".into());
            }
            if !native {
                lo = [f32::INFINITY; 2];
                hi = [f32::NEG_INFINITY; 2];
                for uv in corners.iter().flatten() {
                    for i in 0..2 {
                        lo[i] = lo[i].min(uv[i].floor());
                        hi[i] = hi[i].max(uv[i].ceil());
                    }
                }
            }
        }
        let width = ((hi[0] - lo[0]).max(1.) as u32)
            .checked_mul(resolution)
            .ok_or("MaterialX U range too large")?;
        let height = ((hi[1] - lo[1]).max(1.) as u32)
            .checked_mul(resolution)
            .ok_or("MaterialX V range too large")?;
        let count = width
            .checked_mul(height)
            .ok_or("MaterialX texture too large")? as usize;
        let base = self.nodes.len() as u32;
        let root = base + closures.root.ok_or("Missing MaterialX BSDF")?;
        let mut active = Vec::new();
        let mut coats = vec![None; closures.nodes.len()];
        for (i, node) in closures.nodes.iter().enumerate() {
            let (kind, a, b) = match node {
                Closure::Leaf(l) => (
                    match l.bsdf {
                        Bsdf::Diffuse { model, .. } => match model {
                            crust_core::mtlx::DiffuseModel::OrenNayar => {
                                super::super::material::OREN
                            }
                            crust_core::mtlx::DiffuseModel::Burley => {
                                super::super::material::BURLEY
                            }
                            crust_core::mtlx::DiffuseModel::Eon => MATTE,
                        },
                        Bsdf::Conductor { .. } | Bsdf::Schlick { .. } => METAL,
                        Bsdf::Dielectric {
                            mode: ScatterMode::R,
                            ..
                        } => DIELECTRIC,
                        Bsdf::Dielectric {
                            mode: ScatterMode::RT,
                            ..
                        } => GLASS,
                        Bsdf::Dielectric {
                            mode: ScatterMode::T,
                            ..
                        } => return Err("MaterialX transmission-only lobes are unsupported".into()),
                        _ => {
                            return Err(format!(
                                "Unsupported MaterialX BSDF {}",
                                l.bsdf.category()
                            )
                            .into());
                        }
                    },
                    0,
                    0,
                ),
                Closure::Layer { top, base: lower } => {
                    if self.nodes[(base + *top) as usize].kind != DIELECTRIC {
                        // glTF expresses its dielectric coating as neutral F0.
                        let Closure::Leaf(l) = &closures.nodes[*top as usize] else {
                            return Err("Expected dielectric coating".into());
                        };
                        let Bsdf::Schlick {
                            color0, color82, ..
                        } = l.bsdf
                        else {
                            return Err("Expected dielectric coating".into());
                        };
                        let constant = |s: u32| {
                            program
                                .consts
                                .get(s as usize)
                                .map(|v| v.rgb())
                                .ok_or("Varying glTF coating F0")
                        };
                        let f = constant(color0)?;
                        if f.x != f.y
                            || f.y != f.z
                            || !(0.0..1.).contains(&f.x)
                            || constant(color82)? != Vec3A::ONE
                        {
                            return Err("Expected neutral dielectric F0 and white edge tint".into());
                        }
                        let r = f.x.sqrt();
                        coats[*top as usize] = Some((1. + r) / (1. - r));
                    }
                    (LAYER, base + *top, base + *lower)
                }
                Closure::Mix { fg, bg, .. } => (MIX, base + *fg, base + *bg),
                Closure::Multiply { input, .. } => (MULTIPLY, base + *input, 0),
                Closure::Add { a, b } => (ADD, base + *a, base + *b),
                Closure::Empty => (EMPTY, 0, 0),
            };
            let offset = self.values.len();
            if !matches!(kind, LAYER | ADD | EMPTY) {
                if count > u32::MAX as usize - offset {
                    return Err(
                        "MaterialX atlas exceeds 32-bit parameter offsets. Lower --bake-size"
                            .into(),
                    );
                }
                self.values.try_reserve(count)?;
                active.push((i, offset));
                self.values
                    .resize(offset + count, parameter(&Closure::Empty, &[])?);
            }
            let mut bindings = compile::bindings(node, program.consts.len());
            if native {
                bindings.visit(|r| *r = 1 + registers[(*r - 1) as usize]);
            }
            self.nodes.push(Node {
                kind,
                a,
                b,
                offset: offset as u32,
                bindings,
            });
        }
        let mut slots = Vec::new();
        for j in 0..count {
            let uv = (
                lo[0] + ((j % width as usize) as f32 + 0.5) / resolution as f32,
                lo[1] + ((j / width as usize) as f32 + 0.5) / resolution as f32,
            );
            if native {
                // Only constants are consumed on the host. Dynamic bindings
                // overwrite their fields before shading on the device.
                slots.extend_from_slice(&program.consts);
                slots.resize(program.len(), Val::float(1.));
            } else {
                program.eval(
                    &ShadeCtx {
                        uv,
                        normal: Vec3A::Z,
                        tangent: Vec3A::X,
                        view: -Vec3A::Z,
                        position: Vec3A::ZERO,
                        uv_width: 1. / resolution as f32,
                        curve: None,
                        primvars: &[],
                    },
                    &mut slots,
                );
            }
            if closures
                .thin_walled
                .is_some_and(|slot| slots[slot as usize].x() != 0.)
            {
                return Err("MaterialX thin-walled surfaces are unsupported".into());
            }
            for &(i, offset) in &active {
                let mut p = parameter(&closures.nodes[i], &slots)?;
                if let Some(ior) = coats[i] {
                    p.ior = ior;
                }
                self.values[offset + j] = p;
            }
        }
        Ok(Chart {
            coverage,
            edf,
            source: u32::MAX,
            origin: Vec3::ZERO,
            du: Vec3::ZERO,
            dv: Vec3::ZERO,
            tangent: Vec3::ZERO,
            u: 0.,
            v: 0.,
            start_u: lo[0],
            start_v: lo[1],
            width,
            height,
            resolution,
            root,
            first,
            count: instructions,
            radius: match shape {
                Shape::Sphere { radius, .. } => *radius,
                _ => 0.,
            },
        })
    }

    pub(crate) fn bind(
        &mut self,
        mut chart: Chart,
        triangle: Option<([Vec3; 3], [[f32; 2]; 3])>,
    ) -> Material {
        if let Some(([a, b, c], [uv, x, y])) = triangle {
            chart.origin = a;
            chart.u = uv[0];
            chart.v = uv[1];
            let e = b - a;
            let f = c - a;
            let n = e.cross(f);
            let area = n.length_squared();
            if area > 0. {
                let b1 = f.cross(n) * (1. / area);
                let b2 = n.cross(e) * (1. / area);
                chart.du = b1 * (x[0] - uv[0]) + b2 * (y[0] - uv[0]);
                chart.dv = b1 * (x[1] - uv[1]) + b2 * (y[1] - uv[1]);
                let det = (x[0] - uv[0]) * (y[1] - uv[1]) - (y[0] - uv[0]) * (x[1] - uv[1]);
                if det.abs() > 1e-12 {
                    chart.tangent = ((e * (y[1] - uv[1]) - f * (x[1] - uv[1])) * det.signum())
                        .try_normalize()
                        .unwrap_or(Vec3::ZERO);
                }
            }
        }
        let kind = GRAPH + self.charts.len() as u32;
        self.charts.push(chart);
        Material {
            kind,
            color: WHITE,
            alpha: 0.,
            ior: 0.,
            diffuse_roughness: 0.,
            f82: Vec3::ZERO,
        }
    }
}
