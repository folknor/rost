//! Bounded reads of local files.

use std::fs::{self, File};
use std::io::{self, Read};
use std::path::Path;

/// Read at most `limit` bytes from a regular file. A longer file is an error,
/// including one that grows during the read.
pub fn read(path: &Path, limit: usize) -> io::Result<Vec<u8>> {
    let (file, len) = open(path, limit as u64)?;
    collect(file, usize::try_from(len).map_err(io::Error::other)?, limit)
}

pub(crate) fn open(path: &Path, limit: u64) -> io::Result<(File, u64)> {
    // Opening a named pipe can already block. Check before opening, then
    // check the actual handle too. On Linux don't wait even if it changed.
    let check = |meta: fs::Metadata| {
        if !meta.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "expected a regular file",
            ));
        }
        if meta.len() > limit {
            return Err(too_long(limit));
        }
        Ok(meta.len())
    };
    check(fs::metadata(path)?)?;
    let mut options = File::options();
    options.read(true);
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(0o4000); // O_NONBLOCK on these Linux targets
    }
    let file = options.open(path)?;
    let len = check(file.metadata()?)?;
    Ok((file, len))
}

fn too_long(limit: u64) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("file exceeds {limit} bytes"),
    )
}

fn collect(mut source: impl Read, hint: usize, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(hint).map_err(io::Error::other)?;
    let mut block = [0; 8192];
    loop {
        let remaining = limit - bytes.len();
        let count = block.len().min(remaining.saturating_add(1));
        match source.read(&mut block[..count]) {
            Ok(0) => return Ok(bytes),
            Ok(n) if n > remaining => return Err(too_long(limit as u64)),
            Ok(n) => {
                if bytes.capacity() - bytes.len() < n {
                    let extra = remaining.min(bytes.capacity().max(n));
                    bytes.try_reserve_exact(extra).map_err(io::Error::other)?;
                }
                bytes.extend_from_slice(&block[..n]);
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(not(all(target_family = "wasm", target_os = "unknown")))] // It has no files.
    #[test]
    fn checks_before_open() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        assert_eq!(
            read(dir, 100).expect_err("directory").kind(),
            io::ErrorKind::InvalidInput
        );
        let large = read(&dir.join("Cargo.toml"), 1).expect_err("large");
        assert_eq!(large.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn checks_again_while_reading() {
        assert_eq!(collect(&b"abc"[..], 0, 3).expect("exact"), b"abc");
        let mut source = &b"abcde"[..];
        assert_eq!(
            collect(&mut source, 2, 3).expect_err("grew").kind(),
            io::ErrorKind::InvalidData
        );
        assert_eq!(source, b"e");
    }
}
