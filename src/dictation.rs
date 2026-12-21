pub use roest::segmentation::{AudioPiece as Piece, Recording as Dictation};

use crate::config::VadConfig;

/// The longest dictation, in seconds. Without a limit, a noise that the VAD
/// takes for speech would keep røst from ever hearing the wake word again.
pub(crate) const MAX_SECONDS: u32 = 300;

/// The recording between the wake word and the end of the dictation.
///
/// Whisper can lose sentences when it gets more than its window of 30s at once,
/// so a long dictation is cut into pieces that fit, at pauses if there are any.
pub fn new(config: &VadConfig, max_seconds: u32) -> Dictation {
    Dictation::new(config.speech_threshold, Some(&config.endpoint(max_seconds)))
}
