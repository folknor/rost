use anyhow::Context;
use roest::diagnostic;
use roest::wav::{MAX_MONO_SAMPLES, Writer};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

/// Refuse a name that is taken before anything is loaded. Finding out at the
/// first sample would cost what was said meanwhile, and going on under another
/// name would leave the old recording where the new one is looked for.
pub(crate) fn check_dump_name(path: &Path) -> anyhow::Result<()> {
    match path.symlink_metadata() {
        Ok(_) => anyhow::bail!(
            "ROST_DUMP_WAV names {}, which exists. Remove it first or choose another name",
            diagnostic::path(path)
        ),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => {
            Err(e).with_context(|| format!("Cannot use ROST_DUMP_WAV {}", diagnostic::path(path)))
        }
    }
}

/// Keep file permissions and diagnostics in the program.
pub(super) struct WavDump {
    writer: Option<Writer>,
    pending: Option<tempfile::TempPath>,
    path: PathBuf,
}

impl WavDump {
    pub(super) fn open(path: &Path) -> Option<Self> {
        match Self::create(path) {
            Ok(dump) => Some(dump),
            Err(e) => {
                warn!(
                    "ROST_DUMP_WAV set but could not open {}: {}",
                    diagnostic::path(path),
                    diagnostic::chain(&e)
                );
                None
            }
        }
    }

    fn create(path: &Path) -> std::io::Result<Self> {
        let parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty());
        let private = tempfile::NamedTempFile::new_in(parent.unwrap_or(Path::new(".")))?;
        let (file, temporary) = private.into_parts();
        let writer = Writer::new(file)?;
        Ok(Self {
            writer: Some(writer),
            pending: Some(temporary),
            path: path.into(),
        })
    }

    pub(super) fn write_samples(&mut self, samples: &[f32]) {
        if samples.is_empty() {
            return;
        }
        let Some(writer) = &mut self.writer else {
            return;
        };
        // Only publish once the microphone delivers audio. Claim the name
        // without replacing anything, including links to inputs.
        if let Some(temporary) = self.pending.take() {
            let path = diagnostic::path(&self.path);
            if let Err(e) = temporary.persist_noclobber(&self.path) {
                warn!(
                    "Cannot create new WAV dump {path}: {}",
                    diagnostic::chain(&e.error)
                );
                self.writer = None;
                return;
            }
            info!("Dumping all microphone audio, including cancelled speech, to {path}");
        }
        match writer.write_samples(samples) {
            Ok(MAX_MONO_SAMPLES) => {
                warn!(
                    "Reached the RIFF size limit for WAV dump {}",
                    diagnostic::path(&self.path)
                );
            }
            Err(e) => warn!(
                "Disabled WAV dump {} after a write failure: {}",
                diagnostic::path(&self.path),
                diagnostic::chain(&e)
            ),
            Ok(_) => return,
        }
        self.writer = None;
    }
}

impl Drop for WavDump {
    fn drop(&mut self) {
        if self.pending.is_none()
            && let Some(writer) = self.writer.take()
        {
            let path = diagnostic::path(&self.path);
            match writer.finish() {
                Ok(count) => info!("Closed WAV dump {path} ({count} samples)"),
                Err(e) => warn!(
                    "Failed to finish WAV dump {path}: {}",
                    diagnostic::chain(&e)
                ),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::os::unix::fs::symlink;

    #[test]
    fn no_dump_until_the_first_samples() -> std::io::Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let path = folder.path().join("dump.wav");
        WavDump::create(&path)?.write_samples(&[]);
        assert_eq!(fs::read_dir(folder.path())?.count(), 0);
        WavDump::create(&path)?.write_samples(&[0.5]);
        assert_eq!(fs::metadata(path)?.len(), 46);
        Ok(())
    }

    #[test]
    fn a_dump_never_replaces_a_file_or_link() -> std::io::Result<()> {
        let folder = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR"))?;
        let input = folder.path().join("input");
        let alias = folder.path().join("alias");
        let mut dump = WavDump::create(&input)?;
        fs::write(&input, b"keep")?;
        symlink(&input, &alias)?;
        for taken in [&input, &alias] {
            assert!(check_dump_name(taken).is_err());
        }
        assert!(check_dump_name(&folder.path().join("new")).is_ok());
        dump.write_samples(&[0.5]);
        WavDump::create(&alias)?.write_samples(&[0.5]);
        assert_eq!(fs::read(&input)?, b"keep");
        assert_eq!(fs::read_link(&alias)?, input);
        fs::remove_file(&input)?;
        assert!(check_dump_name(&alias).is_err(), "a dangling link");
        dump.write_samples(&[0.5]);
        WavDump::create(&alias)?.write_samples(&[0.5]);
        assert_eq!(fs::read_link(&alias)?, input);
        assert_eq!(fs::read_dir(folder.path())?.count(), 1);
        Ok(())
    }
}
