//! For tests: where the installed models are, and where to write.

#[cfg(any(
    feature = "wav",
    not(all(target_family = "wasm", target_os = "unknown"))
))]
use std::path::{Path, PathBuf};

#[cfg(all(feature = "vad", target_family = "wasm", target_os = "unknown"))]
pub(crate) mod host;

/// The folder that `variable` names, or `folder` among the models of a checkout.
#[cfg(all(
    any(feature = "wake", feature = "vad", feature = "transcribe"),
    not(all(target_family = "wasm", target_os = "unknown"))
))]
#[allow(clippy::disallowed_methods)] // This crate has no settings, so only tests read any.
pub(crate) fn model_dir(variable: &str, folder: &str) -> PathBuf {
    let dir = std::env::var_os(variable)
        .filter(|value| !value.is_empty())
        .map_or_else(
            || {
                Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../../models")
                    .join(folder)
            },
            PathBuf::from,
        );
    assert!(dir.is_dir(), "missing {dir:?}, set {variable}");
    dir
}

/// A new folder for one test, removed when it is dropped. A failure to remove it fails the test.
///
/// `test_folder` in `roest-dictation` has the same rule for that crate, and has `tempfile` for it.
#[cfg(feature = "wav")]
pub(crate) struct TestFolder(PathBuf);

#[cfg(feature = "wav")]
impl TestFolder {
    #[allow(clippy::disallowed_methods)] // As above.
    pub(crate) fn new(name: &str) -> std::io::Result<Self> {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let chosen = std::env::var_os("ROST_TEST_DIR").filter(|value| !value.is_empty());
        let base = if let Some(path) = chosen {
            PathBuf::from(path)
        } else if manifest.join("../../brokkr.toml").try_exists()? {
            manifest.join("../../target-tests")
        } else {
            // An unpacked crate has no workspace. Use the platform scratch directory.
            std::env::temp_dir()
        };
        std::fs::create_dir_all(&base)?;
        let mut attempt = 0_u64;
        loop {
            let folder = base.join(format!("roest-{name}-{}-{attempt}", std::process::id()));
            match std::fs::create_dir(&folder) {
                Ok(()) => return Ok(Self(folder)),
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => attempt += 1,
                Err(err) => return Err(err),
            }
        }
    }

    pub(crate) fn path(&self) -> &Path {
        &self.0
    }
}

#[cfg(feature = "wav")]
impl Drop for TestFolder {
    fn drop(&mut self) {
        if let Err(err) = std::fs::remove_dir_all(&self.0) {
            assert!(
                std::thread::panicking(),
                "cannot remove {:?}: {err}",
                self.0
            );
            eprintln!("cannot remove {:?}: {err}", self.0);
        }
    }
}
