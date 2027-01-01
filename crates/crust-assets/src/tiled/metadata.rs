//! OpenImageIO writes TIFF hints in ImageDescription and EXR hints as attributes.
use crust_core::mtlx::MipHints;

pub(super) fn description(text: &str) -> MipHints {
    let mut hints = MipHints::default();
    for token in text.split_ascii_whitespace() {
        if let Some((key, value)) = token.split_once('=') {
            attribute(&mut hints, key, value);
        }
    }
    hints
}

pub(super) fn attribute(hints: &mut MipHints, key: &str, value: &str) {
    if key.eq_ignore_ascii_case("oiio:SHA-1") {
        let value = value.trim();
        if value.len() == 40 && value.bytes().all(|b| b.is_ascii_hexdigit()) {
            hints.oiio_sha1 = Some(std::array::from_fn(|i| {
                u8::from_str_radix(&value[2 * i..2 * i + 2], 16).expect("validated hex")
            }));
        }
    } else if key.eq_ignore_ascii_case("oiio:ConstantColor") {
        // Use the decoded sample for the actual colour, avoiding rounding
        // in the writer's decimal representation.
        hints.constant = value
            .split(',')
            .next()
            .is_some_and(|v| v.trim().parse::<f32>().is_ok_and(f32::is_finite));
    }
}

#[test]
fn oiio_tags_are_optional_and_hex_is_case_independent() {
    let meta = description(
        "notes oiio:SHA-1=AbAbAbAbAbAbAbAbAbAbAbAbAbAbAbAbAbAbAbAb oiio:ConstantColor=0.1,0.2,0.3",
    );
    assert_eq!(meta.oiio_sha1, Some([0xab; 20]));
    assert!(meta.constant);
    let invalid = description("oiio:SHA-1=0 oiio:ConstantColor=NaN oiio:AverageColor=1");
    assert!(invalid.oiio_sha1.is_none() && !invalid.constant);
}
