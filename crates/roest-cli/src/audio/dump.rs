use roest::wav::{MAX_MONO_SAMPLES, Writer};
use std::path::{Path, PathBuf};
use tracing::{info, warn};

/// Keep file permissions, replacement and diagnostics in the program.
pub(super) struct WavDump {
    writer: Option<Writer>,
    path: PathBuf,
}

impl WavDump {
    pub(super) fn open(path: &Path) -> Option<Self> {
        match Self::create(path) {
            Ok(dump) => {
                info!("Dumping captured audio to {path:?}");
                Some(dump)
            }
            Err(e) => {
                warn!("ROST_DUMP_WAV set but could not open {path:?}: {e}");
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
        temporary.persist(path)?;
        Ok(Self {
            writer: Some(writer),
            path: path.into(),
        })
    }

    pub(super) fn write_samples(&mut self, samples: &[f32]) {
        let Some(writer) = &mut self.writer else {
            return;
        };
        match writer.write_samples(samples) {
            Ok(MAX_MONO_SAMPLES) => {
                warn!("Reached the RIFF size limit for WAV dump {:?}", self.path);
            }
            Err(e) => warn!(
                "Disabled WAV dump {:?} after a write failure: {e}",
                self.path
            ),
            Ok(_) => return,
        }
        self.writer = None;
    }
}

impl Drop for WavDump {
    fn drop(&mut self) {
        if let Some(writer) = self.writer.take() {
            match writer.finish() {
                Ok(count) => info!("Closed WAV dump {:?} ({count} samples)", self.path),
                Err(e) => warn!("Failed to finish WAV dump {:?}: {e}", self.path),
            }
        }
    }
}
