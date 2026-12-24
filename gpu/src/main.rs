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
            let x = index % WIDTH; // TODO: column from index
            let y = index / WIDTH; // TODO: row from index

            *color = Rgba {
                r: x as f32 / (WIDTH - 1) as f32,  // TODO: normalize x
                g: y as f32 / (HEIGHT - 1) as f32, // TODO: normalize y
                b: 0.25,
                a: 1.0,
            };

            if let Some(coord) = coords.get_mut(thread::index_1d()) {
                *coord = PixelCoord { x, y };
            }
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let ctx = CudaContext::new(0)?;
    let stream = ctx.default_stream();

    const N: usize = 1024;
    let a_host: Vec<f32> = (0..N).map(|i| i as f32).collect();
    let b_host: Vec<f32> = (0..N).map(|i| (i * 2) as f32).collect();

    let a_dev = DeviceBuffer::from_host(&stream, &a_host)?;
    let b_dev = DeviceBuffer::from_host(&stream, &b_host)?;
    let mut c_dev = DeviceBuffer::<f32>::zeroed(&stream, N)?;

    // SAFETY: this package owns the embedded device bundle produced for the
    // kernels module above.
    let module = unsafe { kernels::load(&ctx)? };
    let prepared = module.prepare_vecadd(LaunchConfig1D::new((N as u32).div_ceil(256), 256, 0))?;
    module.vecadd(&stream, &prepared, &a_dev, &b_dev, &mut c_dev)?;

    let c_host = c_dev.to_host_vec(&stream)?;
    let errors = (0..N)
        .filter(|&i| (c_host[i] - (a_host[i] + b_host[i])).abs() > 1e-5)
        .count();

    if errors == 0 {
        println!("PASSED: all {} elements correct", N);
    } else {
        eprintln!("FAILED: {} errors", errors);
        std::process::exit(1);
    }
    Ok(())
}
