//! Linear-light mip construction and footprint filtering for MaterialX images.
use super::{Atlas, Chart, Maps, Tile, Value, Vec3};
use crate::Result;
use crate::{BLOCK_SIZE, renderer::kernels};
use cuda_core::LaunchConfig1D;
use cuda_core::{CudaStream, DeviceBuffer};

// Offsets are 16-byte slots throughout. Each packed level rounds its tail
// to one slot so the next level can change format without misalignment.
const FLOAT: u32 = 0;
const HALF: u32 = 1;
const BYTE: u32 = 2;
const TABLE: u32 = 3;
const LUT_SLOTS: u32 = 64;

#[inline]
fn slots(texels: u32, format: u32) -> u32 {
    match format {
        HALF => texels.div_ceil(2),
        BYTE => texels.div_ceil(4),
        TABLE => LUT_SLOTS + texels.div_ceil(4),
        _ => texels,
    }
}
impl Tile {
    #[inline]
    fn lower_format(self) -> u32 {
        // Generated levels stay linear float to preserve filter precision.
        if self.format == TABLE {
            FLOAT
        } else {
            self.format
        }
    }
    #[inline]
    fn smaller(self) -> Self {
        let width = (self.width + 1) / 2;
        let height = (self.height + 1) / 2;
        let format = self.lower_format();
        Self {
            offset: self.next,
            width,
            height,
            format,
            next: self.next + slots(width * height, format),
            number: self.number,
        }
    }
}

// Decode before interpolation, including the per-source RGB transfer curve.
// Alpha is always linear coverage.
#[inline]
fn fetch(data: &[Value], offset: u32, format: u32, i: u32) -> Value {
    if format == FLOAT {
        return data[(offset + i) as usize];
    }
    // SAFETY: Value is repr(C) containing exactly four f32 lanes. All bit
    // patterns are valid and this view is read-only for the slice lifetime.
    let words = unsafe { core::slice::from_raw_parts(data.as_ptr().cast::<u32>(), data.len() * 4) };
    let start = offset as usize * 4;
    if format == HALF {
        let p = start + i as usize * 2;
        let (r, g) = cuda_device::convert::cvt_f32x2_f16x2(words[p]);
        let (b, a) = cuda_device::convert::cvt_f32x2_f16x2(words[p + 1]);
        return Value([r, g, b, a]);
    }
    let table = format == TABLE;
    let bits = words[start + if table { 256 } else { 0 } + i as usize];
    let (r, g, b, a) = (
        bits & 255,
        (bits >> 8) & 255,
        (bits >> 16) & 255,
        (bits >> 24) as f32 / 255.,
    );
    if table {
        Value([
            f32::from_bits(words[start + r as usize]),
            f32::from_bits(words[start + g as usize]),
            f32::from_bits(words[start + b as usize]),
            a,
        ])
    } else {
        Value([r as f32 / 255., g as f32 / 255., b as f32 / 255., a])
    }
}

// Validate the full chain on the host before Tile::smaller uses u32 offsets
// on the GPU. Each tile's level zero already lives in the contiguous prefix.
fn mip_layout(base: usize, layout: &mut [Tile]) -> Result<u32> {
    let mut count = u32::try_from(base)?;
    for tile in layout {
        tile.next = count;
        let (mut w, mut h) = (tile.width, tile.height);
        while w > 1 || h > 1 {
            w = w.div_ceil(2);
            h = h.div_ceil(2);
            count = w
                .checked_mul(h)
                .and_then(|n| count.checked_add(slots(n, tile.lower_format())))
                .ok_or("Mipmaps exceed 32-bit texel offsets. Lower CRUST_TEX_MAX")?;
        }
    }
    Ok(count)
}

fn texture_budget(free: usize, pending: usize) -> usize {
    // Leave room for the display and driver after reserving the frame buffers.
    let available = free.saturating_sub(pending);
    available - available / 50
}

fn check_vram(stream: &CudaStream, required: usize, pending: usize) -> Result<()> {
    stream.context().bind_to_thread()?;
    let (mut free, mut total) = (0usize, 0usize);
    // SAFETY: the stream's context is current and both size_t outputs are writable.
    let status = unsafe { cuda_core::sys::cuMemGetInfo_v2(&mut free, &mut total) };
    if status != 0 {
        return Err(format!("cuMemGetInfo failed with CUDA status {status}").into());
    }
    let budget = texture_budget(free, pending);
    let mib = |n: usize| n as f64 / 1048576.;
    if required > budget {
        return Err(format!(
            "MaterialX needs {:.1} MiB, {:.1} MiB available after reserving frame buffers and 2% headroom. Reduce CRUST_TEX_MAX or --bake-size",
            mib(required), mib(budget)
        ).into());
    }
    println!(
        "MaterialX VRAM | {:.1} MiB required | {:.1} MiB available | {:.1} MiB total",
        mib(required),
        mib(budget),
        mib(total)
    );
    Ok(())
}

// Upload a bounded number of rows at once, even for an 8K float image.
const CHUNK_PIXELS: usize = 1 << 20;

// The device computes the next dimensions without a lookup table. Files
// rounded down on odd axes need a fresh chain from level zero.
fn compatible_chain(texture: &crust_core::TextureRef, mut tile: Tile) -> bool {
    let mut level = 0;
    while tile.width > 1 || tile.height > 1 {
        level += 1;
        tile = tile.smaller();
        if texture.0.mip_size(tile.number, level)
            != Some((tile.width as usize, tile.height as usize))
        {
            return false;
        }
    }
    true
}

/// Keep level zero contiguous for device lookups. Append each tile's
/// reductions in order so all launches can share the render stream.
pub(crate) fn upload(
    stream: &CudaStream,
    module: &kernels::LoadedModule,
    atlas: &Atlas,
    enabled: bool,
    frame_bytes: usize,
    profile: &crate::renderer::profile::Profile,
) -> Result<(DeviceBuffer<Value>, DeviceBuffer<Tile>)> {
    let base = atlas.texels.as_slice();
    let tiles = atlas.tiles.as_slice();
    let mut layout = tiles.to_vec();
    let mut total = u32::try_from(base.len())?;
    let mut imported = vec![false; layout.len()];
    for (&index, texture) in &atlas.native {
        use crust_core::mtlx::{ImagePixels, MipFormat};
        let tile = &mut layout[index];
        tile.offset = total;
        let file =
            texture.0.mip_size(tile.number, 0) == Some((tile.width as usize, tile.height as usize));
        imported[index] = file && enabled && compatible_chain(texture, *tile);
        tile.format = if file && (!enabled || imported[index]) {
            match texture.0.mip_format() {
                MipFormat::Float => FLOAT,
                MipFormat::Half => HALF,
                MipFormat::Unorm8 => BYTE,
            }
        } else if matches!(
            texture.0.image_pixels(tile.number),
            Some(ImagePixels::Bytes { .. })
        ) {
            TABLE
        } else {
            FLOAT
        };
        total = total
            .checked_add(slots(tile.width * tile.height, tile.format))
            .ok_or("Texture base offsets overflow")?;
    }
    let count = if enabled {
        mip_layout(total as usize, &mut layout)? as usize
    } else {
        total as usize
    };
    let staging = atlas
        .native
        .iter()
        .map(|(&i, texture)| {
            use crust_core::mtlx::ImagePixels;
            let tile = tiles[i];
            let n = (tile.width * tile.height) as usize;
            let n = n.min(CHUNK_PIXELS.max(tile.width as usize));
            match texture.0.image_pixels(tile.number) {
                Some(ImagePixels::Bytes { alpha, linear, .. }) => {
                    n * (3 + alpha as usize) + size_of_val(linear)
                }
                Some(ImagePixels::Linear { alpha, .. }) => {
                    n * (3 + alpha as usize) * size_of::<f32>()
                }
                None => 0,
            }
        })
        .max()
        .unwrap_or(0);
    let required =
        size_of_val(atlas.values.as_slice()) + count * size_of::<Value>() + size_of_val(tiles);
    if required > 0 {
        check_vram(stream, required + staging, frame_bytes)?;
    }
    if atlas.native.is_empty() && (!enabled || base.is_empty()) {
        return Ok((
            profile.upload(stream, base)?,
            profile.upload(stream, tiles)?,
        ));
    }
    let data = DeviceBuffer::<Value>::zeroed(stream, count)?;
    let region = |start: u32, len: u32| -> Result<DeviceBuffer<Value>> {
        let bytes = size_of::<Value>();
        let storage = data
            .storage()
            .slice_bytes(start as usize * bytes, len as usize * bytes)?;
        // SAFETY: zero-initialized Value allocation, with exclusively Value
        // aliases. Each launch reads and writes disjoint ranges on one stream.
        Ok(unsafe { DeviceBuffer::from_storage_copy(storage, len as usize)? })
    };
    let words = |offset: usize, len: usize| -> Result<DeviceBuffer<u32>> {
        let storage = data.storage().slice_bytes(offset, len * 4)?;
        // SAFETY: a packed slot holds four aligned u32 words. Batch ranges are
        // disjoint and no render accesses this allocation during upload.
        Ok(unsafe { DeviceBuffer::from_storage_copy(storage, len)? })
    };
    if !base.is_empty() {
        let t = profile.stamp();
        region(0, base.len() as u32)?.copy_from_host(stream, base)?;
        profile.finish("scene_upload", t, size_of_val(base));
    }
    let mut packed = Vec::<u32>::new();
    let mut rows = Vec::new();
    for (&index, texture) in &atlas.native {
        use crust_core::mtlx::ImagePixels;
        let tile = layout[index];
        let width = tile.width as usize;
        let height = tile.height as usize;
        if texture.0.mip_size(tile.number, 0) == Some((width, height)) {
            let full = imported[index];
            let mut dst = tile;
            let mut level = 0;
            loop {
                let (w, h) = (dst.width as usize, dst.height as usize);
                let batch = (CHUNK_PIXELS / w).max(1);
                for first in (0..h).step_by(batch) {
                    let len = w * batch.min(h - first);
                    rows.resize(len, [0.; 4]);
                    let t = profile.stamp();
                    texture
                        .0
                        .read_mip_rows(tile.number, level, first, &mut rows)?;
                    let bytes = size_of_val(rows.as_slice());
                    profile.finish(
                        if level == 0 {
                            "texture_base_read"
                        } else {
                            "texture_mip_read"
                        },
                        t,
                        bytes,
                    );
                    let start = dst.offset as usize * size_of::<Value>();
                    if dst.format == FLOAT {
                        let storage = data.storage().slice_bytes(start + first * w * 16, bytes)?;
                        // SAFETY: Value is repr(C) with one [f32;4] field. The batch is disjoint.
                        let mut target =
                            unsafe { DeviceBuffer::<[f32; 4]>::from_storage_copy(storage, len)? };
                        let t = profile.stamp();
                        target.copy_from_host(stream, &rows)?;
                        profile.finish("scene_upload", t, bytes);
                    } else {
                        let t = profile.stamp();
                        packed.clear();
                        let stride = if dst.format == HALF {
                            use exr::prelude::f16;
                            packed.extend(rows.iter().flat_map(|rgba| {
                                let [r, g, b, a] = rgba.map(|v| f16::from_f32(v).to_bits() as u32);
                                [r | (g << 16), b | (a << 16)]
                            }));
                            8
                        } else {
                            packed.extend(rows.iter().map(|rgba| {
                                u32::from_le_bytes(rgba.map(|v| (v * 255. + 0.5) as u8))
                            }));
                            4
                        };
                        profile.finish("texture_pack", t, len * stride);
                        let mut target = words(start + first * w * stride, packed.len())?;
                        let t = profile.stamp();
                        target.copy_from_host(stream, &packed)?;
                        profile.finish("scene_upload", t, len * stride);
                    }
                }
                if !full || (w == 1 && h == 1) {
                    break;
                }
                dst = dst.smaller();
                level += 1;
            }
            continue;
        }
        let pixels = texture
            .0
            .image_pixels(tile.number)
            .ok_or("Missing resident texture tile")?;
        let (bytes, floats, alpha, len) = match pixels {
            ImagePixels::Bytes {
                pixels,
                linear,
                alpha,
            } => (pixels, linear.as_slice(), alpha, pixels.len()),
            ImagePixels::Linear { pixels, alpha } => (&[][..], pixels, alpha, pixels.len()),
        };
        let channels = if alpha { 4 } else { 3 };
        let stride = width * channels;
        if len != height * stride {
            return Err("Inconsistent texture tile shape".into());
        }
        let chunk = (CHUNK_PIXELS / width).max(1);
        if tile.format == TABLE {
            let t = profile.stamp();
            let lut: [u32; 256] = std::array::from_fn(|i| floats[i].to_bits());
            words(tile.offset as usize * 16, 256)?.copy_from_host(stream, &lut)?;
            profile.finish("scene_upload", t, 1024);
        }
        for y in (0..height).step_by(chunk) {
            let end = (y + chunk).min(height);
            let range = y * stride..end * stride;
            let rows = (end - y) as u32;
            let n = rows * tile.width;
            let config = LaunchConfig1D::new(n.div_ceil(BLOCK_SIZE), BLOCK_SIZE, 0);
            let first = (height - end) * width;
            if tile.format == TABLE {
                let source = profile.upload(stream, &bytes[range])?;
                let mut output = words(
                    (tile.offset + LUT_SLOTS) as usize * 16 + first * 4,
                    n as usize,
                )?;
                let launch = module.prepare_pack_texture(config)?;
                profile.kernel(stream, "texture_pack", || {
                    module.pack_texture(
                        stream,
                        &launch,
                        &source,
                        tile.width,
                        rows,
                        channels as u32,
                        &mut output,
                    )?;
                    Ok(())
                })?;
            } else {
                let source = profile.upload(stream, &floats[range])?;
                let mut output = region(tile.offset + first as u32, n)?;
                let launch = module.prepare_unpack_texture(config)?;
                profile.kernel(stream, "texture_unpack", || {
                    module.unpack_texture(
                        stream,
                        &launch,
                        &source,
                        tile.width,
                        rows,
                        channels as u32,
                        &mut output,
                    )?;
                    Ok(())
                })?;
            }
        }
    }
    let descriptors = profile.upload(stream, &layout)?;
    if !enabled {
        return Ok((data, descriptors));
    }
    for (&tile, from_file) in layout.iter().zip(imported) {
        if from_file {
            continue;
        }
        let mut src = tile;
        while src.width > 1 || src.height > 1 {
            let dst = src.smaller();
            let input = region(src.offset, slots(src.width * src.height, src.format))?;
            let mut output = region(dst.offset, dst.width * dst.height)?;
            let launch = module.prepare_reduce(LaunchConfig1D::new(
                (dst.width * dst.height).div_ceil(BLOCK_SIZE),
                BLOCK_SIZE,
                0,
            ))?;
            profile.kernel(stream, "mipmap", || {
                module.reduce(
                    stream,
                    &launch,
                    &input,
                    src.width,
                    src.height,
                    src.format,
                    &mut output,
                )?;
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
pub(crate) fn reduce_pixel(src: &[Value], w: u32, h: u32, format: u32, i: u32) -> Value {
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
            let p = fetch(src, 0, format, (row * w + col) as u32);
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
        let a = row * w;
        let b = next * w;
        let read = |i| fetch(self.texels, tile.offset, tile.format, i);
        let low = read(a + j).blend(read(a + k), t);
        let high = read(b + j).blend(read(b + k), t);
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
            return fetch(self.texels, low.offset, low.format, 0);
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
    fn packed_levels_align_odd_tails_and_decode_before_filtering() {
        let mut tiles = [
            Tile {
                format: HALF,
                number: 1001,
                width: 5,
                height: 3,
                offset: 0,
                next: 0,
            },
            Tile {
                format: BYTE,
                number: 1002,
                width: 5,
                height: 3,
                offset: 8,
                next: 0,
            },
        ];
        let end = mip_layout(12, &mut tiles).unwrap();
        assert_eq!(tiles[0].next, 12);
        assert_eq!(tiles[1].next, 17);
        assert_eq!(end, 21);
        let half = Value([
            f32::from_bits(0xc0003c00),
            f32::from_bits(0x38004400),
            0.,
            0.,
        ]);
        assert_eq!(fetch(&[half], 0, HALF, 0).0, [1., -2., 4., 0.5]);
        let byte = Value([0., 0., 0., f32::from_bits(0xff0080ff)]);
        assert_eq!(fetch(&[byte], 0, BYTE, 3).0, [1., 128. / 255., 0., 1.]);
    }

    #[test]
    fn large_atlas_uses_available_vram_and_checks_offsets() {
        let mut tiles = [Tile {
            format: 0,
            number: 1001,
            width: 4096,
            height: 4096,
            offset: 0,
            next: 0,
        }; 5];
        let base = 5 * 4096 * 4096;
        let count = mip_layout(base, &mut tiles).unwrap();
        assert_eq!(count, 111_848_105);
        assert_eq!(tiles[0].next, base as u32);
        assert!(mip_layout(u32::MAX as usize - 1, &mut tiles).is_err());
        let mib = 1024 * 1024;
        let needed = count as usize * size_of::<Value>();
        assert!(needed < texture_budget(2048 * mib, 128 * mib));
        assert!(needed > texture_budget(2048 * mib, 512 * mib));
        assert_eq!(texture_budget(10, 11), 0);
    }

    #[test]
    fn cuda_authored_mips_and_incompatible_chain_fallback() -> Result<()> {
        use crust_core::mtlx::{Texture, TextureRef};
        struct Pyramid;
        impl Texture for Pyramid {
            fn image_tiles(&self) -> Vec<(u32, usize, usize)> {
                vec![(1001, 4, 4), (1002, 3, 3)]
            }
            fn mip_size(&self, n: u32, l: usize) -> Option<(usize, usize)> {
                let w = if n == 1001 { 4usize } else { 3 };
                let d = w >> l;
                (d > 0).then_some((d, d))
            }
            fn read_mip_rows(
                &self,
                n: u32,
                l: usize,
                _: usize,
                out: &mut [[f32; 4]],
            ) -> std::io::Result<()> {
                assert!(n == 1001 || l == 0);
                // Authored mips are deliberately different from a box average.
                out.fill([n as f32, l as f32, 3., 0.5]);
                Ok(())
            }
            fn eval(&self, _: f32, _: f32, _: f32) -> [f32; 4] {
                panic!("unexpected point sampling")
            }
        }
        let mut atlas = Atlas::default();
        atlas.upload_image(&TextureRef(std::sync::Arc::new(Pyramid)))?;
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        // SAFETY: the test binary embeds this module.
        let module = unsafe { kernels::load(&ctx)? };
        for enabled in [false, true] {
            let (data, desc) = upload(&stream, &module, &atlas, enabled, 0, &Default::default())?;
            let values = data.to_host_vec(&stream)?;
            assert_eq!(values.len(), if enabled { 35 } else { 25 });
            for mut tile in desc.to_host_vec(&stream)? {
                let mut level = 0;
                loop {
                    let expected = if tile.number == 1001 {
                        level as f32
                    } else {
                        0.
                    };
                    for i in tile.offset..tile.offset + tile.width * tile.height {
                        assert_eq!(
                            values[i as usize].0,
                            [tile.number as f32, expected, 3., 0.5]
                        );
                    }
                    if !enabled || tile.width == 1 {
                        break;
                    }
                    tile = tile.smaller();
                    level += 1;
                }
            }
        }
        Ok(())
    }

    #[test]
    fn cuda_mixed_texture_rows_and_alpha() -> Result<()> {
        use crust_core::mtlx::{ImagePixels, Texture, TextureRef};
        struct Fixture {
            bytes: Vec<u8>,
            linear: [f32; 256],
            floats: Vec<f32>,
        }
        impl Texture for Fixture {
            fn image_tiles(&self) -> Vec<(u32, usize, usize)> {
                vec![(1001, 128, 128), (1002, 1, 1), (1003, 128, 128)]
            }
            fn image_pixels(&self, number: u32) -> Option<ImagePixels<'_>> {
                match number {
                    1001 => Some(ImagePixels::Bytes {
                        pixels: &self.bytes,
                        linear: &self.linear,
                        alpha: true,
                    }),
                    1003 => Some(ImagePixels::Linear {
                        pixels: &self.floats,
                        alpha: false,
                    }),
                    _ => None,
                }
            }
            fn eval(&self, _: f32, _: f32, _: f32) -> [f32; 4] {
                [7.; 4]
            }
        }
        let source = TextureRef(std::sync::Arc::new(Fixture {
            bytes: (0..128 * 128)
                .flat_map(|i| [(i / 128) as u8, (i % 128) as u8, 0, 128])
                .collect(),
            linear: std::array::from_fn(|i| i as f32 * 0.125),
            floats: [4., 0.25, -0.5].repeat(128 * 128),
        }));
        let mut atlas = Atlas::default();
        assert_eq!(atlas.upload_image(&source)?, (0, 3));
        assert_eq!(atlas.upload_image(&source)?, (0, 3));
        assert_eq!(atlas.texels.len(), 1);
        let ctx = CudaContext::new(0)?;
        let stream = ctx.default_stream();
        // SAFETY: this test binary embeds the kernel bundle.
        let module = unsafe { kernels::load(&ctx)? };
        for enabled in [false, true] {
            let (data, desc) = upload(&stream, &module, &atlas, enabled, 0, &Default::default())?;
            let tiles = desc.to_host_vec(&stream)?;
            let values = data.to_host_vec(&stream)?;
            assert_eq!(tiles[0].format, TABLE);
            let at = |i: usize, j: u32| fetch(&values, tiles[i].offset, tiles[i].format, j).0;
            assert_eq!(at(0, 2), [127. * 0.125, 0.25, 0., 128. / 255.]);
            assert_eq!(at(0, 127 * 128), [0., 0., 0., 128. / 255.]);
            assert_eq!(at(1, 0), [7.; 4]);
            assert_eq!(at(2, 0), [4., 0.25, -0.5, 1.]);
        }
        Ok(())
    }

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
                format: 0,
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
        let atlas = Atlas {
            texels: pixels,
            tiles,
            ..Atlas::default()
        };
        let (data, desc) = upload(&stream, &module, &atlas, true, 0, &Default::default())?;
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
            format: 0,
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
