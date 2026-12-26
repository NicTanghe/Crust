mod intervals;
mod preview;

pub mod ray;
pub mod vec3;

#[cfg(test)]
mod tests;

use cuda_core::{CudaContext, DeviceBuffer, LaunchConfig1D};
use cuda_device::{DisjointSlice, kernel, launch_bounds, launch_contract, thread};
use cuda_host::cuda_module;

const WIDTH: u32 = 37;
const HEIGHT: u32 = 21;
const PIXEL_COUNT: u32 = WIDTH * HEIGHT;
const BLOCK_SIZE: u32 = 256;

#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, cuda_core::DeviceCopy)]
pub struct Rgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, cuda_core::DeviceCopy)]
pub struct PixelCoord {
    pub x: u32,
    pub y: u32,
}

const _: () = {
    assert!(size_of::<Rgba>() == 16);
    assert!(align_of::<Rgba>() == 16);

    assert!(size_of::<PixelCoord>() == 8);
    assert!(align_of::<PixelCoord>() == 4);
};

#[cuda_module]
mod kernels {
    use super::*;

    #[kernel]
    #[launch_bounds(256)]
    #[launch_contract(domain = 1, block = (256, 1, 1))]
    pub fn vecadd(a: &[f32], b: &[f32], mut c: DisjointSlice<f32>) {
        let idx = thread::index_1d();
        let idx_raw = idx.get();
        if let Some(c_elem) = c.get_mut(idx) {
            *c_elem = a[idx_raw] + b[idx_raw];
        }
    }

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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::args_os().any(|arg| arg == "--intervals") {
        return intervals::run(std::env::args_os().any(|arg| arg == "--preview"));
    }
    let Gradient { colors, coords } = render_gradient()?;

    for i in [0, 36, 388, 740, 776] {
        println!("Pixel {}: {:?} -> {:?}", i, coords[i], colors[i]);
    }

    if std::env::args_os().any(|arg| arg == "--preview") {
        preview::show(&colors)?;
    }

    Ok(())
}
