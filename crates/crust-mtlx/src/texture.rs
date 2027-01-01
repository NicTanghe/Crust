//! The one thing this crate asks of its host: a way to sample an image.
//!
//! An `image` node names a file; this crate never opens it. Decoding, UDIM
//! expansion, resolution policy and colour-space handling are all the host's
//! (a production UDIM set is fourteen 4K images per map, and how many of them
//! to hold is not a MaterialX question). What the compiled program needs is a
//! value at `(u, v)` over a given filter width, and that is the whole trait.

use std::sync::Arc;

/// Borrowed level-zero rows in raster order (top first). RGB or RGBA with
/// associated alpha. Decode byte RGB through the supplied table and alpha
/// as coverage. Floating point pixels are already in working space.
pub enum ImagePixels<'a> {
    Bytes {
        pixels: &'a [u8],
        linear: &'a [f32; 256],
        alpha: bool,
    },
    Linear {
        pixels: &'a [f32],
        alpha: bool,
    },
}

/// Narrowest lossless representation of the decoded, working-space mip rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MipFormat {
    Unorm8,
    Half,
    Float,
}

/// Layout after decoding. A grey channel is replicated to RGB at lookup.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MipChannels {
    Grey,
    GreyAlpha,
    #[default]
    Rgba,
}

/// Per-file hints. External metadata may be stale or describe only level zero.
/// Verify decoded rows before dropping a tile or sharing storage.
#[derive(Clone, Copy, Debug, Default)]
pub struct MipHints {
    pub oiio_sha1: Option<[u8; 20]>,
    pub constant: bool,
    pub channels: MipChannels,
}

/// A UV-addressed texture the host has opened and can sample.
///
/// The compiled [`crate::Program`] holds `Arc<dyn Texture>` handles and calls
/// [`Texture::eval`] from every render thread, so implementations are shared
/// immutably — a host that caches lazily needs its own synchronisation.
pub trait Texture: Send + Sync {
    /// Resident image layouts for device upload. Each entry gives the UDIM
    /// number (zero for periodic images), width and height at level zero.
    /// Hosts without a discrete image representation leave this empty.
    fn image_tiles(&self) -> Vec<(u32, usize, usize)> {
        Vec::new()
    }

    /// Optional bulk access for device upload. The tile number and dimensions
    /// come from `image_tiles`. Return None when sampling is required.
    fn image_pixels(&self, _number: u32) -> Option<ImagePixels<'_>> {
        None
    }

    /// Optional file-backed pyramid for device upload. Level zero must
    /// match image_tiles. Only offer levels filtered in linear light.
    fn mip_size(&self, _number: u32, _level: usize) -> Option<(usize, usize)> {
        None
    }

    /// Keep transformed samples at full precision unless the reader can
    /// guarantee every channel survives a narrower representation.
    fn mip_format(&self) -> MipFormat {
        MipFormat::Float
    }

    /// Optional per-UDIM metadata for resident texture storage.
    fn mip_hints(&self, _number: u32) -> MipHints {
        MipHints::default()
    }

    /// Fill complete rows in increasing V order with working-space RGBA.
    /// The caller supplies the first row and storage for a whole number of rows.
    fn read_mip_rows(
        &self,
        _number: u32,
        _level: usize,
        _first: usize,
        _out: &mut [[f32; 4]],
    ) -> std::io::Result<()> {
        Err(std::io::ErrorKind::Unsupported.into())
    }

    /// Samples at `(u, v)` over a footprint `width` wide, returning linear
    /// RGBA.
    ///
    /// `u`/`v` arrive **unwrapped** — `u = 3.4` is the fourth UDIM tile, not
    /// `0.4` of the first — because tile selection is the host's addressing
    /// job. A non-UDIM texture wraps them itself (MaterialX's default address
    /// mode is `periodic`).
    ///
    /// `width` is the **diameter** of that footprint in the same UV units, so
    /// one unit is one UDIM tile. It is a request, not a promise: how (or
    /// whether) to filter over it is the host's resolution policy, exactly as
    /// the decode is. **`0.0` means point-sample the finest detail the host
    /// holds**, and is what a caller with no derivatives must pass — a
    /// renderer that tracks no footprint therefore gets the unfiltered
    /// behaviour rather than a wrong one.
    ///
    /// Must not panic: a non-finite coordinate or width is the caller's bug,
    /// but this is consulted from inside a renderer's inner loop where a
    /// panic takes down a worker thread. Return a fallback instead.
    fn eval(&self, u: f32, v: f32, width: f32) -> [f32; 4];
}

/// A shared handle to a [`Texture`], carryable inside an [`crate::Op`].
///
/// A newtype rather than a bare `Arc<dyn Texture>` so that `Debug` can be
/// implemented for it: `Op` derives `Debug`, and a trait object has none.
#[derive(Clone)]
pub struct TextureRef(pub Arc<dyn Texture>);

impl TextureRef {
    /// Samples the texture — see [`Texture::eval`].
    #[inline]
    pub fn eval(&self, u: f32, v: f32, width: f32) -> [f32; 4] {
        self.0.eval(u, v, width)
    }
}

impl std::fmt::Debug for TextureRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Texture")
    }
}
