use super::*;

#[test]
fn gradient_matches_reference() -> Result<(), Box<dyn std::error::Error>> {
    let Gradient { colors, coords } = render_gradient()?;
    assert_eq!(colors.len(), PIXEL_COUNT as usize);
    assert_eq!(coords.len(), PIXEL_COUNT as usize);

    // Visit rows independently of the kernel's linear thread indexing.
    // The final nine pixels exercise the partially occupied fourth block.
    for y in 0..HEIGHT {
        for x in 0..WIDTH {
            let i = (y * WIDTH + x) as usize;
            assert_eq!(coords[i], PixelCoord { x, y }, "pixel {i}");
            let pixel = colors[i];
            let red = f64::from(x) / f64::from(WIDTH - 1);
            let green = f64::from(y) / f64::from(HEIGHT - 1);
            assert!(
                (f64::from(pixel.r) - red).abs() <= 1e-6
                    && (f64::from(pixel.g) - green).abs() <= 1e-6
                    && pixel.b == 0.25
                    && pixel.a == 1.0,
                "pixel {i} ({x}, {y}): expected ({red}, {green}, 0.25, 1.0), got {pixel:?}"
            );
        }
    }
    Ok(())
}

use crate::vec3::Vec3;

#[cuda_module]
mod vector_tests {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn evaluate(input: &[Vec3], mut output: DisjointSlice<Vec3>) {
        let idx = thread::index_1d();
        let i = idx.get();
        if let Some(out) = output.get_mut(idx) {
            let v = input[i];
            *out = match i {
                0 => v.normalize(),
                1 => v.cross(input[2]),
                2 => v + (input[0] - v) * 0.5,
                3 => Vec3::new(v.dot(input[0]), v.length_squared(), v.length()),
                _ => v.try_normalize().unwrap_or(-Vec3::Z),
            };
        }
    }
}

#[test]
fn vector_math_on_gpu() -> Result<(), Box<dyn std::error::Error>> {
    let v = Vec3::new(3.0, 4.0, 0.0);
    let input = [
        v,
        Vec3::X,
        Vec3::Y,
        v,
        Vec3::ZERO,
        v,
        Vec3::new(f32::NAN, 0.0, 0.0),
    ];
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();
    let src = DeviceBuffer::from_host(&stream, &input)?;
    let mut dst = DeviceBuffer::<Vec3>::zeroed(&stream, input.len())?;
    // SAFETY: this test binary embeds the vector_tests kernel bundle.
    let module = unsafe { vector_tests::load(&ctx)? };
    let launch = module.prepare_evaluate(LaunchConfig1D::new(1, BLOCK_SIZE, 0))?;
    module.evaluate(&stream, &launch, &src, &mut dst)?;
    let result = dst.to_host_vec(&stream)?;
    let unit = Vec3::new(0.6, 0.8, 0.0);
    let expected = [
        unit,
        Vec3::Z,
        Vec3::new(1.5, 2.5, 0.0),
        Vec3::new(25.0, 25.0, 5.0),
        -Vec3::Z,
        unit,
        -Vec3::Z,
    ];
    assert_eq!(result.len(), expected.len());
    for (got, want) in result.iter().zip(expected) {
        assert!(
            (got.x - want.x).abs() < 1e-6
                && (got.y - want.y).abs() < 1e-6
                && (got.z - want.z).abs() < 1e-6,
            "got {got:?}, expected {want:?}"
        );
    }
    Ok(())
}
