//! OpenQMC two-dimensional domains for CUDA. Keep table decoding on the
//! host and index by original pixel, never by compacted job or worker.
use super::transport::random;
use openqmc::{bntables, float::uint_to_float, owen, pcg, permute};

pub(crate) const PCG: u32 = 0;
pub(crate) const SOBOL: u32 = 1;
pub(crate) const BLUE: u32 = 2;

pub(crate) fn parse(name: &str) -> crate::Result<u32> {
    match name {
        "pcg" => Ok(PCG),
        "sobol" => Ok(SOBOL),
        "sobolBn" => Ok(BLUE),
        _ => Err(
            format!("unsupported GPU sampler {name}, choose --sampler pcg, sobol or sobolBn")
                .into(),
        ),
    }
}

pub(super) fn tables(mode: u32) -> Vec<u32> {
    if mode == PCG {
        return Vec::new();
    }
    // The second Sobol dimension is linear over XOR. Split its 16-bit
    // input into two byte lookups, as in OpenQMC's CPU implementation.
    let mut data = Vec::with_capacity(512 + if mode == BLUE { 2 * bntables::SIZE } else { 0 });
    for shift in [0, 8] {
        for byte in 0u16..256 {
            data.push(owen::sobol_reversed_index(byte << shift, 1) as u32);
        }
    }
    if mode == BLUE {
        for (&key, &rank) in bntables::sobol::key_table()
            .iter()
            .zip(bntables::sobol::rank_table())
        {
            data.extend([key, rank]);
        }
    }
    data
}

#[derive(Clone, Copy, Default)]
pub(super) struct Sequence<'a> {
    data: &'a [u32],
    pixel: u32,
    pattern: u32,
    index: u32,
}

impl<'a> Sequence<'a> {
    #[inline]
    pub fn new(data: &'a [u32], x: u32, y: u32, frame: u32, k: u64, branch: u32) -> Self {
        let pixel = (x & 255) | ((y & 255) << 8);
        let epoch = (k >> 16) as u32 ^ ((k >> 48) as u32).wrapping_mul(0x9e3779b9);
        let mut pattern = pcg::init_seed(frame.wrapping_add(epoch));
        if data.len() == 512 {
            pattern = pcg::state_transition(pattern.wrapping_add(pixel));
        }
        // Separate continuation patterns without expanding the ray queue.
        if branch != 0 {
            pattern = pcg::state_transition(pattern.wrapping_add(branch));
        }
        Self {
            data,
            pixel,
            pattern,
            index: k as u32 & 65535,
        }
    }

    #[inline]
    pub fn pair(self, domain: u32, seed: &mut u32) -> (f32, f32) {
        if self.data.is_empty() {
            return (random(seed), random(seed));
        }
        let shift = pcg::hash(self.pattern.wrapping_add(domain));
        let (key, rank) = if self.data.len() > 512 {
            let x = (self.pixel + (shift & 255)) & 255;
            let y = ((self.pixel & 0xff00) + (shift & 0xff00)) & 0xff00;
            let slot = 512 + 2 * (x | y) as usize;
            (self.data[slot], self.data[slot + 1])
        } else {
            (shift, 0)
        };
        let shuffled = permute::reverse_and_shuffle(self.index ^ rank, key);
        let u = shuffled.reverse_bits() & 65535;
        let v = self.data[((shuffled >> 16) & 255) as usize]
            ^ self.data[256 + (shuffled >> 24) as usize];
        (
            uint_to_float(owen::scramble_and_reverse(u, key)),
            uint_to_float(owen::scramble_and_reverse(v, key.rotate_right(8))),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn matches_openqmc_across_tiles_domains_and_epochs() {
        for mode in [SOBOL, BLUE] {
            let data = tables(mode);
            for (x, y) in [(0, 0), (255, 255), (321, 554)] {
                for k in [0, 1, 7, 128, 65535, 65536, 70001] {
                    for d in [0, 1, 5, 21] {
                        let seq = Sequence::new(&data, x, y, 7, k, 0);
                        let (u, v) = seq.pair(d, &mut 0);
                        let expected = if mode == BLUE {
                            openqmc::SobolBnSampler::new(x as i32, y as i32, 7, k as i32)
                                .new_domain(d as i32)
                                .draw_sample_f32::<2>()
                        } else {
                            openqmc::SobolSampler::new(x as i32, y as i32, 7, k as i32)
                                .new_domain(d as i32)
                                .draw_sample_f32::<2>()
                        };
                        assert_eq!([u, v], expected);
                    }
                }
            }
        }
    }
}
