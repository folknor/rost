use std::path::{Path, PathBuf};

use super::error::{Context, Result};
use crate::Probability;

/// The detection threshold, independent of an ONNX verifier's internal cutoff.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ThresholdSource {
    Manifest(Probability),
    Configured(Probability),
    Default,
}

impl ThresholdSource {
    /// Read the optional JSON sidecar (up to 1 MiB) next to the classifier. The caller
    /// decodes its probability_cutoff field so wake needs no JSON dependency.
    /// Returns the winning source and the path checked, even if absent.
    pub fn load<E: std::error::Error + Send + Sync + 'static>(
        classifier: &Path,
        configured: Option<Probability>,
        parse: impl FnOnce(&[u8]) -> Result<Option<Probability>, E>,
    ) -> Result<(Self, PathBuf)> {
        let path = classifier.with_extension("json");
        let cutoff = match crate::input::read(&path, 1024 * 1024) {
            Ok(bytes) => parse(&bytes)
                .with_context(|| format!("Cannot parse {}", crate::diagnostic::path(&path)))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                return Err(e)
                    .with_context(|| format!("Cannot read {}", crate::diagnostic::path(&path)));
            }
        };
        Ok((Self::resolve(cutoff, configured), path))
    }

    /// An explicit sidecar cutoff takes precedence over local settings.
    pub fn resolve(manifest: Option<Probability>, configured: Option<Probability>) -> Self {
        manifest
            .map(Self::Manifest)
            .or_else(|| configured.map(Self::Configured))
            .unwrap_or(Self::Default)
    }

    pub fn value(self) -> Probability {
        match self {
            Self::Manifest(p) | Self::Configured(p) => p,
            Self::Default => Probability::new(0.5).expect("half is a probability"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ThresholdSource::*;
    use super::*;

    #[test]
    fn explicit_cutoffs_include_both_extremes() {
        let low = Probability::new(0.0).expect("zero");
        let high = Probability::new(1.0).expect("one");
        assert_eq!(
            ThresholdSource::resolve(Some(low), Some(high)),
            Manifest(low)
        );
        assert_eq!(ThresholdSource::resolve(Some(low), None), Manifest(low));
        assert_eq!(ThresholdSource::resolve(None, Some(high)), Configured(high));
        assert_eq!(ThresholdSource::resolve(None, None).value().get(), 0.5);
    }
}
