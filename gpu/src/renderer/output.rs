//! Host-side snapshots. Both formats resolve the same exposed linear pixels.
use crate::{Result, preview, vec3::Vec3};
use exr::prelude::{
    Blocks, Compression, Encoding, Image, Layer, LayerAttributes, LineOrder, SpecificChannels,
    Vec2, WritableImage,
};
use std::path::Path;

#[derive(Clone, Copy)]
pub(super) enum Output<'a> {
    Png(&'a str),
    Exr(&'a str),
}

impl<'a> Output<'a> {
    pub fn parse(path: &'a str) -> Result<Self> {
        match Path::new(path).extension().and_then(|s| s.to_str()) {
            Some(ext) if ext.eq_ignore_ascii_case("exr") => Ok(Self::Exr(path)),
            Some(ext) if ext.eq_ignore_ascii_case("png") => Ok(Self::Png(path)),
            _ => Err(format!("Expected a .png or .exr output path, got {path}").into()),
        }
    }

    pub fn save(
        self,
        width: u32,
        height: u32,
        pass: u32,
        pixel: impl Fn(usize) -> Vec3 + Sync,
    ) -> Result<()> {
        let path = match self {
            Self::Png(path) => {
                return preview::save_png(
                    (0..(width * height) as usize).map(pixel),
                    width,
                    height,
                    path,
                    pass,
                );
            }
            Self::Exr(path) => path,
        };
        // Match Crust's scanline products. Read directly from the accumulator
        // so an HDR snapshot needs no extra image-sized staging allocation.
        let channels = SpecificChannels::rgb(|Vec2(x, y)| {
            let p = pixel(y * width as usize + x);
            (p.x, p.y, p.z)
        });
        let layer = Layer::new(
            (width as usize, height as usize),
            LayerAttributes::default(),
            Encoding {
                compression: Compression::ZIP16,
                blocks: Blocks::ScanLines,
                line_order: LineOrder::Increasing,
            },
            channels,
        );
        Image::from_layer(layer)
            .write()
            .to_file(path)
            .map_err(|e| std::io::Error::other(format!("{path}: {e}")))?;
        println!("Saved {path}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exr_preserves_full_precision_hdr_and_scanline_order() -> Result<()> {
        let path = std::env::temp_dir().join(format!("crust-gpu-{}.EXR", std::process::id()));
        let pixels = [
            Vec3::new(1.00001, -0.125, 70000.),
            Vec3::new(0.5, 0.25, 0.75),
            Vec3::new(0., 0., 0.),
            Vec3::new(0.000001, 2., 4.),
        ];
        Output::parse(path.to_str().unwrap())?.save(2, 2, 0, |i| pixels[i])?;
        let decoded = crust_assets::read_exr_rgb(&path);
        std::fs::remove_file(&path)?;
        let (rgb, width, height) = decoded.expect("Crust must read the GPU snapshot");
        assert_eq!((width, height), (2, 2));
        assert_eq!(
            rgb,
            pixels
                .into_iter()
                .flat_map(|p| [p.x, p.y, p.z])
                .collect::<Vec<_>>()
        );
        Ok(())
    }

    #[test]
    fn png_still_uses_preview_encoding() -> Result<()> {
        let path = std::env::temp_dir().join(format!("crust-gpu-{}.png", std::process::id()));
        Output::parse(path.to_str().unwrap())?.save(1, 1, 0, |_| Vec3::new(0., 1., 3.))?;
        let bytes = std::fs::read(&path)?;
        std::fs::remove_file(&path)?;
        let mut reader = png::Decoder::new(std::io::Cursor::new(bytes)).read_info()?;
        let mut rgb = [0; 3];
        reader.next_frame(&mut rgb)?;
        // Reinhard maps 1 and 3 to 0.5 and 0.75 before sRGB encoding.
        assert_eq!(rgb, [0, 188, 225]);
        Ok(())
    }

    #[test]
    fn output_extension_selects_the_writer() {
        assert!(matches!(Output::parse("frame.png"), Ok(Output::Png(_))));
        assert!(matches!(Output::parse("frame.exr"), Ok(Output::Exr(_))));
        assert!(Output::parse("frame.jpg").is_err());
    }
}
