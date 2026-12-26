use super::{HEIGHT, Rgba, WIDTH};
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

pub fn show(colors: &[Rgba]) -> Result<(), minifb::Error> {
    let pixels = encode(colors);
    let (width, height) = (WIDTH as usize, HEIGHT as usize);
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
    frames: Vec<(String, Vec<Rgba>)>,
    width: usize,
    height: usize,
) -> Result<(), minifb::Error> {
    let frames: Vec<_> = frames
        .into_iter()
        .map(|(title, colors)| {
            (
                format!("Crust GPU | keys 1-4 | {title} | Esc to close"),
                encode(&colors),
            )
        })
        .collect();
    let mut window = Window::new(
        &frames[0].0,
        width,
        height,
        WindowOptions {
            scale: Scale::X2,
            ..WindowOptions::default()
        },
    )?;
    window.set_target_fps(30);
    let mut current = 0;
    while window.is_open() && !window.is_key_down(Key::Escape) {
        for (i, key) in [Key::Key1, Key::Key2, Key::Key3, Key::Key4]
            .into_iter()
            .enumerate()
        {
            if window.is_key_down(key) && current != i {
                current = i;
                window.set_title(&frames[i].0);
            }
        }
        window.update_with_buffer(&frames[current].1, width, height)?;
    }
    Ok(())
}
