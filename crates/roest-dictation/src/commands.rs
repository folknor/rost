pub(crate) mod probe;
mod run;
pub(crate) mod transcribe;

pub(crate) use run::run;

/// A whole recording, however long. Our own dump can fill a WAV file, and the
/// commands that take one are run by hand to look into it. The library's
/// default limit would refuse that after a little over two hours.
fn read_wav(path: &std::path::Path) -> Result<Vec<f32>, roest::wav::ReadError> {
    roest::wav::read_with_limit(path, roest::wav::MAX_MONO_SAMPLES as usize)
}
