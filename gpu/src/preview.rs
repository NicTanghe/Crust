use super::Rgba;
use minifb::{Key, Scale, Window, WindowOptions};

// The gradient is opaque linear RGB. Encode only the display copy as sRGB.
fn srgb8(linear: f32) -> u32 {
    let v = linear.clamp(0.0, 1.0);
    let encoded = if v <= 0.0031308 {
        12.92 * v
    } else {
        1.055 * v.powf(1.0 / 2.4) - 0.055
    };
    (encoded * 255.0).round() as u32
}

fn encode(colors: &[Rgba]) -> Vec<u32> {
    colors
        .iter()
        .map(|p| (srgb8(p.r) << 16) | (srgb8(p.g) << 8) | srgb8(p.b))
        .collect()
}

pub fn show(colors: &[Rgba], width: usize, height: usize) -> Result<(), minifb::Error> {
    let pixels = encode(colors);

    let mut window = Window::new(
        &format!("Crust GPU | {width} x {height} | Esc to close"),
        width,
        height,
        WindowOptions {
            scale: Scale::X32,
            ..WindowOptions::default()
        },
    )?;
    window.set_target_fps(30);
    while window.is_open() && !window.is_key_down(Key::Escape) {
        window.update_with_buffer(&pixels, width, height)?;
    }
    Ok(())
}

pub fn show_intervals(
    frames: Vec<(String, [Vec<Rgba>; 2])>,
    width: usize,
    height: usize,
) -> Result<(), minifb::Error> {
    let frames: Vec<_> = frames
        .into_iter()
        .map(|(title, colors)| (title, colors.map(|view| encode(&view))))
        .collect();
    let title = |frame: usize, view: usize| {
        let mode = ["USD colour", "World normals"][view];
        format!(
            "Crust GPU | {mode} | N toggle | 1-4 interval | {} | Esc close",
            frames[frame].0
        )
    };
    let mut window = Window::new(
        &title(0, 0),
        width,
        height,
        WindowOptions {
            scale: Scale::X2,
            ..WindowOptions::default()
        },
    )?;
    window.set_target_fps(30);
    let mut current = 0;
    let mut view = 0;
    while window.is_open() && !window.is_key_down(Key::Escape) {
        if window.is_key_pressed(Key::N, minifb::KeyRepeat::No) {
            view = 1 - view;
            window.set_title(&title(current, view));
        }
        for (i, key) in [Key::Key1, Key::Key2, Key::Key3, Key::Key4]
            .into_iter()
            .enumerate()
        {
            if window.is_key_down(key) && current != i {
                current = i;
                window.set_title(&title(i, view));
            }
        }
        window.update_with_buffer(&frames[current].1[view], width, height)?;
    }
    Ok(())
}

fn encode_pass(p: crate::vec3::Vec3, pass: u32) -> u32 {
    let channel = |v: f32| match pass {
        1 => srgb8(v),
        2 | 3 => (v.clamp(0., 1.) * 255.).round() as u32,
        _ => srgb8(v / (1. + v)),
    };
    channel(p.x) << 16 | channel(p.y) << 8 | channel(p.z)
}

pub fn save_png(
    colors: impl Iterator<Item = crate::vec3::Vec3>,
    width: u32,
    height: u32,
    path: &str,
    pass: u32,
) -> crate::Result<()> {
    let file = std::fs::File::create(path)?;
    let mut png = png::Encoder::new(std::io::BufWriter::new(file), width, height);
    png.set_color(png::ColorType::Rgb);
    if pass != 2 && pass != 3 {
        png.set_source_srgb(png::SrgbRenderingIntent::Perceptual);
    }
    let mut writer = png.write_header()?;
    let bytes: Vec<_> = colors
        .map(|p| encode_pass(p, pass))
        .flat_map(|p| [(p >> 16) as u8, (p >> 8) as u8, p as u8])
        .collect();
    writer.write_image_data(&bytes)?;
    writer.finish()?;
    println!("Saved {path}");
    Ok(())
}

pub struct RenderWindow {
    window: Window,
    width: usize,
    height: usize,
    name: String,
    pixels: Vec<u32>,
    pub direct: bool,
    pass: u32,
}

impl RenderWindow {
    pub fn new(width: u32, height: u32, name: String, pass: u32) -> crate::Result<Self> {
        let (width, height) = (width as usize, height as usize);
        let mut window = Window::new(
            "Crust GPU | Starting…",
            width,
            height,
            WindowOptions {
                resize: true,
                scale_mode: minifb::ScaleMode::AspectRatioStretch,
                ..Default::default()
            },
        )?;
        window.set_target_fps(60);
        Ok(Self {
            window,
            width,
            height,
            name,
            pixels: Vec::with_capacity(width * height),
            direct: false,
            pass,
        })
    }

    pub fn update(
        &mut self,
        colors: impl Iterator<Item = crate::vec3::Vec3>,
        samples: impl std::fmt::Display,
    ) -> crate::Result<bool> {
        self.pixels.clear();
        self.pixels
            .extend(colors.map(|p| encode_pass(p, self.pass)));
        let mode = if self.pass != 0 {
            [
                "Beauty", "Albedo", "Normal", "UV", "Diffuse", "Specular", "Direct",
            ][self.pass as usize]
        } else if self.direct {
            "Direct only"
        } else {
            "Full RGB"
        };
        self.window.set_title(&format!(
            "Crust GPU | {} | {samples} spp | {mode} | Esc close",
            self.name
        ));
        self.window
            .update_with_buffer(&self.pixels, self.width, self.height)?;
        if self.pass == 0 && self.window.is_key_pressed(Key::D, minifb::KeyRepeat::No) {
            self.direct = !self.direct;
        }
        Ok(self.window.is_open() && !self.window.is_key_down(Key::Escape))
    }
}
