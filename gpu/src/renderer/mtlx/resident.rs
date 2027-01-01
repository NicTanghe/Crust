//! Host-only storage decisions. OIIO hashes may cover just the base level,
//! and metadata may have survived an edit. Compare the actual working-space
//! samples, including every mip that the renderer will use.
use super::{Atlas, Tile, Value};
use crate::Result;
use std::collections::HashMap;

#[derive(Clone, Copy, Default)]
pub(super) enum Source {
    #[default]
    Original,
    Alias(usize),
    Constant(Value),
}

fn bits(pixel: &[f32; 4]) -> [u32; 4] {
    pixel.map(f32::to_bits)
}

struct Pyramid<'a> {
    tex: &'a crust_core::TextureRef,
    tile: Tile,
    full: bool,
}

impl Pyramid<'_> {
    fn scan(
        &self,
        mut visit: impl FnMut(usize, usize, &[[f32; 4]]) -> Result<bool>,
    ) -> Result<bool> {
        let (mut width, mut height) = (self.tile.width as usize, self.tile.height as usize);
        let mut rows = Vec::new();
        let mut level = 0;
        loop {
            let batch = (65536 / width).max(1);
            for first in (0..height).step_by(batch) {
                rows.resize(width * batch.min(height - first), [0.; 4]);
                self.tex
                    .0
                    .read_mip_rows(self.tile.number, level, first, &mut rows)?;
                if !visit(level, first, &rows)? {
                    return Ok(false);
                }
            }
            if !self.full || (width == 1 && height == 1) {
                return Ok(true);
            }
            level += 1;
            width = width.div_ceil(2);
            height = height.div_ceil(2);
        }
    }

    fn constant(&self) -> Result<Option<Value>> {
        let mut first = None;
        let uniform = self.scan(|_, _, rows| {
            let pixel = first.get_or_insert(rows[0]);
            Ok(rows.iter().all(|v| bits(v) == bits(pixel)))
        })?;
        Ok(first.filter(|_| uniform).map(Value))
    }

    fn matches(&self, other: &Self) -> Result<bool> {
        if self.full != other.full
            || self.tile.width != other.tile.width
            || self.tile.height != other.tile.height
        {
            return Ok(false);
        }
        let mut compare = Vec::new();
        self.scan(|level, first, rows| {
            compare.resize(rows.len(), [0.; 4]);
            other
                .tex
                .0
                .read_mip_rows(other.tile.number, level, first, &mut compare)?;
            Ok(rows.iter().zip(&compare).all(|(a, b)| bits(a) == bits(b)))
        })
    }
}

pub(super) fn plan(atlas: &Atlas, imported: &[bool]) -> Result<Vec<Source>> {
    let mut sources = vec![Source::Original; atlas.tiles.len()];
    let mut by_hash = HashMap::<[u8; 20], Vec<usize>>::new();
    let mut constants = HashMap::<[u32; 4], usize>::new();
    let pyramid = |i: usize| Pyramid {
        tex: &atlas.native[&i],
        tile: atlas.tiles[i],
        full: imported[i],
    };
    for (&i, texture) in &atlas.native {
        let number = atlas.tiles[i].number;
        let hints = texture.0.mip_hints(number);
        if texture.0.mip_size(number, 0).is_none() {
            continue;
        }
        let current = pyramid(i);
        if hints.constant
            && let Some(value) = current.constant()?
        {
            let original = *constants.entry(bits(&value.0)).or_insert(i);
            sources[i] = if original == i {
                Source::Constant(value)
            } else {
                Source::Alias(original)
            };
            continue;
        }
        if let Some(hash) = hints.oiio_sha1 {
            let candidates = by_hash.entry(hash).or_default();
            for &j in candidates.iter() {
                if current.matches(&pyramid(j))? {
                    sources[i] = Source::Alias(j);
                    break;
                }
            }
            if matches!(sources[i], Source::Original) {
                candidates.push(i);
            }
        }
    }
    Ok(sources)
}
