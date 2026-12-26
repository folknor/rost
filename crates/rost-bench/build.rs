use std::env;
use std::fs;
use std::io;
use std::path::PathBuf;

#[allow(clippy::disallowed_methods)] // Cargo sets both, and there is no crate here to use.
fn main() -> io::Result<()> {
    // The process running a stored binary can have entirely different RUSTFLAGS.
    let out = env::var("OUT_DIR").map_err(io::Error::other)?;
    let flags = env::var("CARGO_ENCODED_RUSTFLAGS").map_err(io::Error::other)?;
    fs::write(PathBuf::from(out).join("rustflags"), flags)
}
