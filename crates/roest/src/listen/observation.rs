use super::{DictationId, Dropped, Error, Kept, Role, Score, SubmitWord};
use crate::Probability;
use crate::audio::StreamPosition;
use crate::vad::FrameError;

/// One classifier's result and the exclusive end sample of its embedding.
#[derive(Debug)]
pub struct Classification {
    pub at: StreamPosition,
    pub role: Role,
    pub result: Result<Score, Error>,
}

/// All word diagnostics for one stretch of audio. It ends where the front end
/// has heard enough for its next result or with the audio of the call. A sample that is
/// not audio is a stretch of its own. So one call can give several. Add up `samples` for a length.
#[derive(Debug, Clone, Copy)]
pub enum WordObservation<'a> {
    /// The next audio does not follow the last.
    Reset,
    /// Front end failure clears all classifier windows. A classifier failure
    /// clears only its own window. A warming window has no result yet.
    Chunk {
        samples: usize,
        /// Zero for a sample that is not audio.
        peak: f32,
        classifications: Result<&'a [Classification], &'a Error>,
    },
}

impl WordObservation<'_> {
    /// Each successful classification in time order.
    pub fn scores(self) -> impl Iterator<Item = (StreamPosition, Role, Score)> {
        let results = match self {
            Self::Chunk {
                classifications: Ok(results),
                ..
            } => results,
            Self::Chunk {
                classifications: Err(_),
                ..
            }
            | Self::Reset => &[],
        };
        results
            .iter()
            .filter_map(|c| Some((c.at, c.role, *c.result.as_ref().ok()?)))
    }
}

/// Diagnostics from a listener. Each comes with the exclusive end sample
/// of the audio it describes.
#[derive(Debug, Clone, Copy)]
pub enum Observation<'a> {
    Words(WordObservation<'a>),
    RecordingStarted {
        id: DictationId,
    },
    Vad {
        id: DictationId,
        result: Result<Probability, FrameError>,
    },
    /// No pause was available so the cut may go through a word.
    ForcedCut {
        id: DictationId,
    },
    /// Right before the [`Self::RecordingEnded`] of a recording that a submit
    /// word ended.
    SubmitWord {
        id: DictationId,
        word: SubmitWord,
    },
    RecordingEnded {
        id: DictationId,
        outcome: Result<Kept, Dropped>,
    },
}
