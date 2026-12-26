pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub mod preview;
pub mod ray;
pub mod vec3;

pub const BLOCK_SIZE: u32 = 256;
#[repr(C, align(16))]
#[derive(Debug, Clone, Copy, PartialEq, cuda_core::DeviceCopy)]
pub struct Rgba {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

const _: () = {
    assert!(size_of::<Rgba>() == 16);
    assert!(align_of::<Rgba>() == 16);
};
