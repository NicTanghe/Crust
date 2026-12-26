use crate::{BLOCK_SIZE, Rgba};
use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

const WIDTH: u32 = 37;
const HEIGHT: u32 = 21;
const PIXEL_COUNT: u32 = WIDTH * HEIGHT;
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, cuda_core::DeviceCopy)]
pub struct PixelCoord {
    pub x: u32,
    pub y: u32,
}

const _: () = {
    assert!(size_of::<PixelCoord>() == 8);
    assert!(align_of::<PixelCoord>() == 4);
};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn gradient(mut colors: DisjointSlice<Rgba>, mut coords: DisjointSlice<PixelCoord>) {
        let idx = thread::index_1d();
        let index = idx.get() as u32;

        if let Some(color) = colors.get_mut(idx) {
            let x = index % WIDTH;
            let y = index / WIDTH;

            *color = Rgba {
                r: x as f32 / (WIDTH - 1) as f32,
                g: y as f32 / (HEIGHT - 1) as f32,
                b: 0.25,
                a: 1.0,
            };

            if let Some(coord) = coords.get_mut(thread::index_1d()) {
                *coord = PixelCoord { x, y };
            }
        }
    }
}

struct Gradient {
    colors: Vec<Rgba>,
    coords: Vec<PixelCoord>,
}

fn render_gradient() -> Result<Gradient, Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    let mut colors = DeviceBuffer::<Rgba>::zeroed(&stream, PIXEL_COUNT as usize)?;

    let mut coords = DeviceBuffer::<PixelCoord>::zeroed(&stream, PIXEL_COUNT as usize)?;

    let grid_size = PIXEL_COUNT.div_ceil(BLOCK_SIZE);

    let config = LaunchConfig1D::new(grid_size, BLOCK_SIZE, 0);

    // SAFETY: this package owns the embedded device bundle
    // produced for the kernels module above.
    let module = unsafe { kernels::load(&ctx)? };

    let prepared = module.prepare_gradient(config)?;

    module.gradient(&stream, &prepared, &mut colors, &mut coords)?;

    Ok(Gradient {
        colors: colors.to_host_vec(&stream)?,
        coords: coords.to_host_vec(&stream)?,
    })
}

pub fn run(preview: bool) -> super::Result<()> {
    let Gradient { colors, coords } = render_gradient()?;

    for i in [0, 36, 388, 740, 776] {
        println!("Pixel {}: {:?} -> {:?}", i, coords[i], colors[i]);
    }

    if preview {
        crate::preview::show(&colors, WIDTH as usize, HEIGHT as usize)?;
    }

    Ok(())
}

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
