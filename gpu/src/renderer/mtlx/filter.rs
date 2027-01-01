//! Linear-light mip construction and footprint filtering for MaterialX images.
use super::{Chart, Maps, Tile, Value, Vec3};
use crate::Result;
use crate::{BLOCK_SIZE, renderer::kernels};
use cuda_core::LaunchConfig1D;
use cuda_core::{CudaStream, DeviceBuffer};

impl Tile {
    #[inline]
    fn smaller(self) -> Self {
        Self {
            offset: self.next,
            width: (self.width + 1) / 2,
            height: (self.height + 1) / 2,
            next: self.next + ((self.width + 1) / 2) * ((self.height + 1) / 2),
            number: self.number,
        }
    }
}

/// Keep level zero contiguous for a single upload. Append each tile's
/// reductions in order so all launches can share the render stream.
pub(crate) fn upload(
    stream: &CudaStream,
    module: &kernels::LoadedModule,
    base: &[Value],
    tiles: &[Tile],
    enabled: bool,
    profile: &crate::renderer::profile::Profile,
) -> Result<(DeviceBuffer<Value>, DeviceBuffer<Tile>)> {
    if !enabled || base.is_empty() {
        return Ok((
            profile.upload(stream, base)?,
            profile.upload(stream, tiles)?,
        ));
    }
    let mut layout = tiles.to_vec();
    let mut count = base.len() as u32;
    for tile in &mut layout {
        tile.next = count;
        let mut src = *tile;
        while src.width > 1 || src.height > 1 {
            src = src.smaller();
            count = src.next;
            if count as usize > 512 * 1024 * 1024 / size_of::<Value>() {
                return Err(
                    "CUDA textures including mipmaps exceed 512 MiB. Lower CRUST_TEX_MAX".into(),
                );
            }
        }
    }
    let data = DeviceBuffer::<Value>::zeroed(stream, count as usize)?;
    let region = |start: u32, len: u32| -> Result<DeviceBuffer<Value>> {
        let bytes = size_of::<Value>();
        let storage = data
            .storage()
            .slice_bytes(start as usize * bytes, len as usize * bytes)?;
        // SAFETY: zero-initialized Value allocation, with exclusively Value
        // aliases. Each launch reads and writes disjoint ranges on one stream.
        Ok(unsafe { DeviceBuffer::from_storage_copy(storage, len as usize)? })
    };
    let t = profile.stamp();
    region(0, base.len() as u32)?.copy_from_host(stream, base)?;
    profile.finish("scene_upload", t, size_of_val(base));
    let descriptors = profile.upload(stream, &layout)?;
    for &tile in &layout {
        let mut src = tile;
        while src.width > 1 || src.height > 1 {
            let dst = src.smaller();
            let input = region(src.offset, src.width * src.height)?;
            let mut output = region(dst.offset, dst.width * dst.height)?;
            let launch = module.prepare_reduce(LaunchConfig1D::new(
                (dst.width * dst.height).div_ceil(BLOCK_SIZE),
                BLOCK_SIZE,
                0,
            ))?;
            profile.kernel(stream, "mipmap", || {
                module.reduce(stream, &launch, &input, src.width, src.height, &mut output)?;
                Ok(())
            })?;
            src = dst;
        }
    }
    Ok((data, descriptors))
}

/// Integrate the exact source area of a destination pixel. Odd axes can
/// overlap three cells. Integer bounds avoid floating point edge overreads.
#[inline]
pub(crate) fn reduce_pixel(src: &[Value], w: u32, h: u32, i: u32) -> Value {
    let (w, h, i) = (w as u64, h as u64, i as u64);
    let (dw, dh) = ((w + 1) / 2, (h + 1) / 2);
    let (x, y) = (i % dw, i / dw);
    let (x0, y0) = (x * w, y * h);
    let (x1, y1) = (x0 + w, y0 + h);
    let mut out = Value([0.; 4]);
    for row in y0 / dh..(y1 + dh - 1) / dh {
        let wy = y1.min((row + 1) * dh) - y0.max(row * dh);
        for col in x0 / dw..(x1 + dw - 1) / dw {
            let wx = x1.min((col + 1) * dw) - x0.max(col * dw);
            let weight = (wx * wy) as f32 / (w * h) as f32;
            let p = src[(row * w + col) as usize];
            for lane in 0..4 {
                out.0[lane] += p.0[lane] * weight;
            }
        }
    }
    out
}

/// Covariance of the cone projected into UV. The grazing stretch applies
/// only to the current lookup, never to the cone passed to the next ray.
#[derive(Clone, Copy)]
pub(super) struct Footprint {
    uu: f32,
    uv: f32,
    vv: f32,
}
impl Footprint {
    #[inline]
    pub(super) fn level_zero(self, edge: f32) -> bool {
        edge == 0. || (self.uu + self.vv) * edge * edge < 0.999
    }
}

impl Chart {
    #[inline]
    pub(super) fn footprint(self, n: Vec3, t: Vec3, view: Vec3, diameter: f32) -> Footprint {
        let (du, dv) = if self.radius > 0. {
            let lat = (n.x * n.x + n.z * n.z).max(1e-12).sqrt();
            let scale = 1. / (self.radius * core::f32::consts::PI);
            (t * (0.5 * scale / lat), t.cross(n) * scale)
        } else {
            (self.du, self.dv)
        };
        let inv = 1. / n.dot(view).abs().max(1e-4);
        let x = du.dot(view) * inv;
        let y = dv.dot(view) * inv;
        let d2 = diameter * diameter;
        Footprint {
            uu: d2 * (du.dot(du) + x * x),
            uv: d2 * (du.dot(dv) + x * y),
            vv: d2 * (dv.dot(dv) + y * y),
        }
    }
}

/// A periodic image blends across its seam. UDIM tiles clamp independently.
#[inline]
fn axis(u: f32, size: u32, wrap: bool) -> (u32, u32, f32) {
    let x = u.max(0.).min(1.) * size as f32 - 0.5;
    let i = x.floor();
    let last = size - 1;
    let a = if i < 0. && wrap {
        last
    } else {
        i.max(0.) as u32
    };
    let b = if i < 0. {
        0
    } else if a >= last && wrap {
        0
    } else {
        (a + 1).min(last)
    };
    (a.min(last), b, x - i)
}

impl Maps<'_> {
    #[inline]
    fn bilinear(self, tile: Tile, u: f32, v: f32) -> Value {
        let w = tile.width;
        let h = tile.height;
        let wrap = tile.number == 0;
        let (j, k, t) = axis(u, w, wrap);
        let (row, next, ty) = axis(v, h, wrap);
        let a = tile.offset + row * w;
        let b = tile.offset + next * w;
        let p = self.texels;
        let low = p[(a + j) as usize].blend(p[(a + k) as usize], t);
        let high = p[(b + j) as usize].blend(p[(b + k) as usize], t);
        low.blend(high, ty)
    }

    #[inline]
    pub(super) fn filtered(
        self,
        tile: Tile,
        u: f32,
        v: f32,
        f: Footprint,
        sx: f32,
        sy: f32,
    ) -> Value {
        if tile.next == 0 {
            return self.bilinear(tile, u, v);
        }
        let (w, h) = (tile.width as f32, tile.height as f32);
        let (x, y) = (w * sx, h * sy);
        let (a, b, c) = (f.uu * x * x, f.uv * x * y, f.vv * y * y);
        // Principal diameters of the projected ellipse in texels.
        let delta = ((a - c) * (a - c) + 4. * b * b).sqrt();
        let major = (0.5 * (a + c + delta)).sqrt();
        if major <= 1. || !major.is_finite() {
            return self.bilinear(tile, u, v);
        }
        let minor = (0.5 * (a + c - delta)).max(1.).sqrt().max(major / 8.);
        let taps = (major / minor).ceil().min(8.) as u32;
        let lod = minor.log2();
        let mut low = tile;
        let mut level = 0;
        while level < lod as u32 && (low.width > 1 || low.height > 1) {
            low = low.smaller();
            level += 1;
        }
        if low.width == 1 && low.height == 1 {
            return self.texels[low.offset as usize];
        }
        let frac = lod - level as f32;
        let mut dx = 0.;
        let mut dy = 0.;
        if taps > 1 {
            let (ex, ey) = if a >= c {
                (a - c + delta, 2. * b)
            } else {
                (2. * b, c - a + delta)
            };
            let s = major / ((ex * ex + ey * ey).sqrt().max(1e-20) * taps as f32);
            dx = ex * s / w;
            dy = ey * s / h;
        }
        let mut result = Value([0.; 4]);
        for i in 0..taps {
            let off = i as f32 - 0.5 * (taps - 1) as f32;
            let mut p = u + off * dx;
            let mut q = v + off * dy;
            if tile.number == 0 {
                p -= p.floor();
                q -= q.floor();
            }
            let mut sample = self.bilinear(low, p, q);
            if frac > 0. {
                sample = sample.blend(self.bilinear(low.smaller(), p, q), frac);
            }
            for j in 0..4 {
                result.0[j] += sample.0[j];
            }
        }
        for j in 0..4 {
            result.0[j] /= taps as f32;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use cuda_core::CudaContext;

    #[test]
    fn cuda_odd_tiles_keep_independent_linear_averages() -> Result<()> {
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        // SAFETY: this test binary embeds the kernel bundle.
        let module = unsafe { kernels::load(&ctx)? };
        let mut tiles = Vec::new();
        let mut pixels = Vec::new();
        for (i, (width, height)) in [(5, 3), (1, 7), (8, 1), (1, 1), (4, 4)]
            .into_iter()
            .enumerate()
        {
            tiles.push(Tile {
                number: 1001 + i as u32,
                width,
                height,
                offset: pixels.len() as u32,
                next: 0,
            });
            for j in 0..width * height {
                pixels.push(Value([j as f32, i as f32, 2., (j == 0) as u32 as f32]));
            }
        }
        let (data, desc) = upload(&stream, &module, &pixels, &tiles, true, &Default::default())?;
        let values = data.to_host_vec(&stream)?;
        for (i, tile) in desc.to_host_vec(&stream)?.into_iter().enumerate() {
            let count = (tile.width * tile.height) as f32;
            let mut last = tile;
            while last.width > 1 || last.height > 1 {
                last = last.smaller();
            }
            let expected = [(count - 1.) * 0.5, i as f32, 2., 1. / count];
            for (a, b) in values[last.offset as usize].0.into_iter().zip(expected) {
                assert!((a - b).abs() < 2e-6, "tile {i}: {a} vs {b}");
            }
        }
        Ok(())
    }

    #[test]
    fn fractional_lod_and_anisotropic_detail() {
        let tile = Tile {
            number: 0,
            width: 4,
            height: 4,
            offset: 0,
            next: 16,
        };
        // Horizontal stripes. A long footprint along U should retain their
        // contrast while a long footprint along V integrates the stripes.
        let mut texels = [Value([0.5; 4]); 21];
        for i in 0..16 {
            texels[i] = Value([((i / 4) % 2) as f32; 4]);
        }
        let maps = Maps {
            charts: &[],
            terms: &[],
            nodes: &[],
            values: &[],
            code: &[],
            tiles: &[],
            cells: &[],
            spill: Default::default(),
            texels: &texels,
        };
        let sample = |uu, vv| {
            maps.filtered(tile, 0.375, 0.125, Footprint { uu, uv: 0., vv }, 1., 1.)
                .0[0]
        };
        assert_eq!(sample(0., 0.), 0.);
        assert!((sample(0.125, 0.125) - 0.25).abs() < 1e-6);
        assert_eq!(sample(1., 1.), 0.5);
        assert_eq!(sample(1., 0.), 0.);
        assert_eq!(sample(0., 1.), 0.5);
    }
}
