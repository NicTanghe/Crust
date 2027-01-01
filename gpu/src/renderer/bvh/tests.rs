use super::*;

fn tri(x: f32, y: f32, z: f32) -> Surface {
    let a = Vec3::new(x, y, z);
    Surface {
        a,
        b: a + Vec3::X,
        c: a + Vec3::Y,
        radius: 0.,
        material: super::super::Material {
            color: a,
            ior: 0.,
            f82: Vec3::ZERO,
            kind: super::super::material::MATTE,
            diffuse_roughness: 0.,
            alpha: 0.,
        },
    }
}

#[test]
fn packed_corners_survive_a_full_leaf() {
    let point = |i: usize| Vec3::new(i as f32, (i * i) as f32, -1.);
    let mut block = Block::EMPTY;
    for i in 0..8 {
        assert!(block.push(Surface {
            a: point(i),
            b: point(i + 1),
            c: point((i + 2) % 9),
            ..tri(0., 0., 0.)
        }));
    }
    // Check after all writes so overwrites of earlier triangles are visible.
    for i in 0..8 {
        for corner in 0..3 {
            assert_eq!(
                block.triangle(block.indices, i as u32)[corner],
                point((i + corner) % 9)
            );
        }
    }
}

#[test]
fn local_index_capacity_and_sphere_isolation() {
    let mut block = Block::EMPTY;
    for i in 0..8 {
        let mut s = tri(0., 0., 0.);
        s.c = Vec3::new(0., (i % 7 + 1) as f32, 0.);
        assert!(block.push(s));
        assert_eq!(block.triangle(block.indices, i), [s.a, s.b, s.c]);
    }
    assert_eq!(block.count >> 4, 9);
    assert!(!block.push(tri(0., 0., 0.)));
    let mut block = Block::EMPTY;
    for i in 0..3 {
        assert!(block.push(tri(0., 0., i as f32)));
    }
    assert!(!block.push(tri(0., 0., 3.)));
    let mut sphere = Block::EMPTY;
    assert!(sphere.push(Surface {
        radius: 1.,
        ..tri(0., 0., 0.)
    }));
    assert!(!sphere.push(tri(0., 0., 0.)));
}

#[test]
fn distant_leaves_share_one_block_without_losing_either_box() {
    let input = [tri(-20., 0., -2.), tri(20., 0., -2.)];
    let compact = build(&input, Builder::Msah).unwrap();
    let separate = build(&input, Builder::Unmerged).unwrap();
    assert_eq!(separate.blocks.len(), 2);
    assert_eq!(compact.blocks.len(), 1);
    assert_eq!(compact.nodes[0].merged, 2);
    for s in input {
        let mut ray = Ray::new(s.a + Vec3::new(0.25, 0.25, 1.), -Vec3::Z, 0., 10.);
        let mut n = Vec3::ZERO;
        let hit = trace(&mut ray, &compact.nodes, &compact.blocks, &mut n, false);
        assert_eq!(compact.materials[hit as usize], s.material);
        assert_eq!(ray.t_max, 1.);
    }
}

#[test]
fn synthetic_scene_matches_independent_linear_search() -> crate::Result<()> {
    let mut input = Vec::new();
    for i in 0..251 {
        let mut s = tri(
            (i % 13) as f32 * 1.25 - 8.,
            (i / 13) as f32 * 1.5 - 14.,
            -(i % 7) as f32,
        );
        if i % 5 == 1 {
            s.radius = 0.46;
        }
        input.push(s);
    }
    let mut seed = 123;
    let mut rand = || super::super::random(&mut seed);
    let mut rays = vec![];
    for i in 0..2000 {
        let eye = Vec3::new(rand() * 18. - 9., rand() * 30. - 15., 5.);
        let mut dir = Vec3::new(rand() - 0.5, rand() - 0.5, -1.).normalize();
        if i % 3 == 0 {
            dir = -Vec3::Z;
        }
        if i % 7 == 0 {
            dir = -dir;
        }
        let ray = Ray::new(eye, dir, 0.001, rand() * 20.);
        let mut expected = ray.t_max;
        let mut color = None;
        for s in &input {
            let t = if s.radius > 0. {
                sphere_distance(ray, s.a, s.radius)
            } else {
                ray.triangle_distance(s.a, s.b - s.a, s.c - s.a)
            };
            if t >= ray.t_min && t < expected {
                expected = t;
                color = Some(s.material);
            }
        }
        rays.push((ray, expected, color));
    }
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let input_rays: Vec<_> = rays.iter().map(|r| r.0).collect();
    let device = DeviceBuffer::from_host(&stream, &input_rays)?;
    let mut out = DeviceBuffer::<Vec3>::zeroed(&stream, rays.len())?;
    // SAFETY: the test binary embeds the probes kernel module.
    let module = unsafe { probes::load(&ctx)? };
    let launch = module.prepare_query(LaunchConfig1D::new(
        (rays.len() as u32).div_ceil(BLOCK_SIZE),
        BLOCK_SIZE,
        0,
    ))?;
    let mut merged_interiors = 0;
    for mode in [Builder::Greedy, Builder::Msah, Builder::Unmerged] {
        let tree = build(&input, mode).unwrap();
        merged_interiors += tree
            .nodes
            .iter()
            .filter(|n| n.interior & n.merged != 0)
            .count();
        let nodes = DeviceBuffer::from_host(&stream, &tree.nodes)?;
        let blocks = DeviceBuffer::from_host(&stream, &tree.blocks)?;
        module.query(&stream, &launch, &device, &nodes, &blocks, &mut out)?;
        let gpu = out.to_host_vec(&stream)?;
        for (&(ray, expected, color), g) in rays.iter().zip(gpu) {
            let actual = if g.y < 0. {
                None
            } else {
                Some(tree.materials[g.y as usize])
            };
            assert_eq!(actual, color, "device {mode:?} {ray:?}");
            assert_eq!(g.z != 0., color.is_some());
            assert!((g.x - expected).abs() < 0.0001, "{g:?} {expected}");
            let mut r = ray;
            let mut n = Vec3::ZERO;
            let hit = trace(&mut r, &tree.nodes, &tree.blocks, &mut n, false);
            assert_eq!(r.t_max, expected, "{mode:?} {ray:?}");
            assert_eq!(tree.materials.get(hit as usize).copied(), color);
            let mut shadow = ray;
            assert_eq!(
                trace(&mut shadow, &tree.nodes, &tree.blocks, &mut n, true) != u32::MAX,
                color.is_some()
            );
        }
    }
    assert!(merged_interiors > 0);
    Ok(())
}

use crate::BLOCK_SIZE;
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

#[cuda_module]
mod probes {
    use super::*;
    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain=1,block=(256,1,1))]
    pub fn query(rays: &[Ray], nodes: &[Node], blocks: &[Block], mut output: DisjointSlice<Vec3>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(result) = output.get_mut(idx) {
            let mut r = rays[i];
            let mut n = Vec3::ZERO;
            let hit = trace(&mut r, nodes, blocks, &mut n, false);
            let mut shadow = rays[i];
            let blocked = trace(&mut shadow, nodes, blocks, &mut n, true) != u32::MAX;
            *result = Vec3::new(
                r.t_max,
                if hit == u32::MAX { -1. } else { hit as f32 },
                blocked as u32 as f32,
            );
        }
    }
}
