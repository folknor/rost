//! For tests in a browser's kind of WebAssembly, which has no files, arguments or output of its own.
//! `.github/wasm-tests.mjs` runs them and is the other end of this.

use std::panic;

// Sound to call with anything: both take and give plain numbers, and neither is given a way to the
// memory of the tests.
#[link(wasm_import_module = "roest_tests")]
unsafe extern "C" {
    /// The byte of the Silero model at a position, or -1 after the last.
    safe fn model_byte(at: u32) -> i32;
    /// The next byte of the text that the tests write, in UTF-8 and in lines.
    safe fn write(byte: u32);
}

fn line(text: &str) {
    for byte in text.bytes().chain(*b"\n") {
        write(u32::from(byte));
    }
}

/// The Silero model. A panic after this says why, while an earlier one shows only where.
pub(crate) fn model() -> Vec<u8> {
    panic::set_hook(Box::new(|info| line(&info.to_string())));
    let bytes: Vec<u8> = (0..=crate::onnx::MAX_BYTES)
        .map(|at| model_byte(u32::try_from(at).expect("a position")))
        .take_while(|&byte| byte != -1)
        .map(|byte| u8::try_from(byte).expect("a byte"))
        .collect();
    assert!(
        bytes.len() <= crate::onnx::MAX_BYTES,
        "the model never ends"
    );
    bytes
}

/// Says that a test came to its end. Nothing else shows that it ran at all, so the runner knows the
/// tests that must say so.
pub(crate) fn passed(test: &str) {
    line(&format!("passed {test}"));
}
