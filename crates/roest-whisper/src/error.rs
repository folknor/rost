use std::fmt;
use std::path::PathBuf;

use crate::{Frames, KernelLevel, Positions};

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// What can go wrong for a caller. Broken contracts between the crate's own modules, such as a
/// slice of the wrong length, panic instead.
///
/// An error that has a [`source`](std::error::Error::source) does not repeat it in its own text,
/// so print the whole chain. That goes for everything that can go wrong while loading a model.
#[derive(Debug)]
pub enum Error {
    /// An operation on a model file failed.
    Io {
        operation: String,
        path: PathBuf,
        source: std::io::Error,
    },
    /// The model file is damaged or of a kind the engine does not support.
    ModelFile { path: PathBuf, source: ModelError },
    /// Not a language code Whisper knows.
    UnknownLanguage(String),
    /// An option has a value that cannot work, alone or with this model.
    Options(OptionError),
    /// The threads of the pool could not be started.
    Threads {
        requested: usize,
        /// One-based worker number, or zero if the count itself was rejected.
        worker: usize,
        source: std::io::Error,
    },
    /// An encoder output was not finite.
    NonFiniteAudio,
    /// The final audio norm or projection produced nonfinite values.
    NonFiniteProjection,
    /// The scores after the start-of-transcript token gave no probability of silence.
    NoSpeechScores { window_start: Frames },
    /// Sampling failed. Attempts are numbered from one in ladder order, even across batches.
    /// The row is local to this step of the window and can change as earlier attempts finish.
    SamplingScores {
        window_start: Frames,
        step: usize,
        row: usize,
        attempt: usize,
        temperature: f32,
    },
    /// Greedy or beam ranking failed at temperature zero. Rows are local to this step.
    Scores {
        window_start: Frames,
        step: usize,
        row: usize,
    },
    /// The caller asked to stop.
    Cancelled,
}

// The engine has no dependencies. Keep foreign text on one line here too.
// Only an unexpected tensor name can come from outside the header's plan.
fn foreign(text: &str) -> String {
    let mut out = String::new();
    for c in text.chars() {
        let start = out.len();
        if c.is_control() {
            out.extend(c.escape_debug());
        } else if matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}') {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
        if out.len() > 256 {
            out.truncate(start);
            out.push_str("...");
            break;
        }
    }
    out
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                operation, path, ..
            } => write!(f, "cannot {operation} {}", foreign(&path.to_string_lossy())),
            Self::ModelFile { path, .. } => {
                write!(f, "unusable model {}", foreign(&path.to_string_lossy()))
            }
            Self::UnknownLanguage(code) => write!(f, "unknown language code {code:?}"),
            Self::Options(what) => write!(f, "invalid option: {what}"),
            Self::Threads {
                requested,
                worker: 0,
                ..
            } => write!(f, "cannot create a pool of {requested} threads"),
            Self::Threads {
                requested, worker, ..
            } => write!(
                f,
                "cannot start worker {worker} for a pool of {requested} threads"
            ),
            Self::NonFiniteAudio => f.write_str("nonfinite encoded audio"),
            Self::NonFiniteProjection => f.write_str("nonfinite projected audio"),
            Self::NoSpeechScores { window_start } => write!(
                f,
                "invalid decoder scores for no-speech probability at mel frame {window_start}, after the start-of-transcript token"
            ),
            Self::SamplingScores {
                window_start,
                step,
                row,
                attempt,
                temperature,
            } => write!(
                f,
                "invalid decoder scores for sampling at mel frame {window_start}, step {step}, row {row} (renumbered as attempts finish), fallback {attempt}, temperature {temperature}"
            ),
            Self::Scores {
                window_start,
                step,
                row,
            } => write!(
                f,
                "invalid decoder scores for ranking at mel frame {window_start}, step {step}, row {row} (local to step), temperature 0"
            ),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::Threads { source, .. } => Some(source),
            Self::ModelFile { source, .. } => Some(source),
            // The text of an option error is part of this one's.
            Self::Options(_)
            | Self::UnknownLanguage(_)
            | Self::NonFiniteAudio
            | Self::NonFiniteProjection
            | Self::NoSpeechScores { .. }
            | Self::SamplingScores { .. }
            | Self::Scores { .. }
            | Self::Cancelled => None,
        }
    }
}

/// Invalid input to model loading, option preparation or transcription.
#[derive(Debug)]
pub enum OptionError {
    UnsupportedLevel(KernelLevel),
    BeamWidth {
        width: usize,
        capacity: usize,
    },
    AudioContext {
        positions: Positions,
    },
    FallbackTemperature(f32),
    AverageLogProb(f32),
    NoSpeechProb(f32),
    Entropy(f32),
    LanguageUnavailable(crate::Language),
    /// A range of samples that a growing clip does not have.
    ClipRange {
        range: std::ops::Range<usize>,
        samples: usize,
    },
    PromptLength {
        /// Fewer than there are if the text was refused by its length alone, before it was split.
        tokens: usize,
        maximum: usize,
    },
    TextContext {
        required: usize,
        available: usize,
    },
    WrongEngine,
}

impl fmt::Display for OptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedLevel(level) => {
                write!(f, "this CPU does not support the {} kernels", level.name())
            }
            Self::BeamWidth { width, capacity } => {
                write!(f, "beam width {width}, expected 1 to {capacity}")
            }
            Self::AudioContext { positions } => write!(
                f,
                "an audio context of {positions}, expected 1 to {}",
                crate::WINDOW_POSITIONS
            ),
            Self::FallbackTemperature(t) => write!(
                f,
                "a fallback temperature of {t}, expected a positive finite number"
            ),
            Self::AverageLogProb(t) => write!(
                f,
                "average log-probability threshold {t}, expected a finite number at most zero"
            ),
            Self::NoSpeechProb(t) => {
                write!(f, "no-speech probability threshold {t}, expected 0 to 1")
            }
            Self::Entropy(t) => write!(
                f,
                "entropy threshold {t}, expected a nonnegative finite number"
            ),
            Self::LanguageUnavailable(language) => {
                write!(f, "language {language}, which the model does not know")
            }
            Self::ClipRange { range, samples } => {
                write!(f, "samples {range:?} of a clip of {samples}")
            }
            Self::PromptLength { tokens, maximum } => write!(
                f,
                "a prompt of at least {tokens} tokens, where the model takes at most {maximum}"
            ),
            Self::TextContext {
                required,
                available,
            } => write!(
                f,
                "the prompt and what starts a text without timestamps take {required} tokens, but the model text context holds {available}"
            ),
            Self::WrongEngine => f.write_str("options belong to another engine"),
        }
    }
}

impl std::error::Error for OptionError {}

/// Why a model file could not be loaded.
#[derive(Debug)]
pub enum ModelError {
    WeightBudget {
        required: u64,
        limit: u64,
    },
    Allocation,
    Gguf,
    Magic,
    Truncated(String),
    Vocabulary,
    TensorType {
        tensor: String,
        number: u32,
        name: &'static str,
    },
    MissingTensor(String),
    ExtraTensor(String),
    DuplicateTensor(String),
    TensorShape {
        tensor: String,
        found: Vec<usize>,
        expected: Vec<usize>,
    },
    QuantizationVersion {
        found: u32,
        expected: u32,
    },
    StateWidths {
        audio: usize,
        text: usize,
    },
    AudioContext {
        found: usize,
        expected: usize,
    },
    TextContext {
        available: usize,
        prompt: usize,
    },
    VocabularySize {
        size: usize,
    },
    VocabularyCount {
        count: usize,
        minimum: u32,
        maximum: usize,
    },
    MelShape {
        found: (usize, usize),
        expected: (usize, usize),
    },
    TensorAxes {
        axes: usize,
    },
    TensorName {
        source: std::string::FromUtf8Error,
    },
    TensorLayout {
        tensor: String,
        extents: Vec<usize>,
        number: u32,
        format: &'static str,
    },
    NegativeSize {
        section: &'static str,
        value: i32,
    },
    StringLength {
        section: &'static str,
        length: usize,
        maximum: usize,
    },
    QuantizedNonMatrix {
        tensor: String,
    },
    NonFiniteTensor {
        tensor: String,
    },
    MixedMatrixFormats {
        tensors: Vec<String>,
    },
    Dimension {
        field: &'static str,
        value: usize,
        maximum: usize,
    },
    HeadWidth {
        state: usize,
        heads: usize,
    },
    MelFilters(MelFilterError),
}

impl fmt::Display for ModelError {
    #[allow(clippy::too_many_lines)] // One message per variant.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::WeightBudget { required, limit } => write!(
                f,
                "loading the weights requires a budget of {required} bytes, maximum {limit}"
            ),
            Self::Allocation => f.write_str("cannot reserve memory for the model"),
            Self::Gguf => f.write_str("a GGUF file; only legacy GGML Whisper files are supported"),
            Self::Magic => f.write_str("not a legacy GGML Whisper file"),
            Self::Truncated(what) => write!(f, "the file is incomplete: it ends inside {what}"),
            Self::Vocabulary => f.write_str("a vocabulary that cannot encode text"),
            Self::TensorType {
                tensor,
                number,
                name,
            } => write!(
                f,
                "tensor {tensor} has type {number} ({name}); only f32, f16 and q5_0 are supported"
            ),
            Self::MissingTensor(name) => write!(f, "tensor {name} is missing"),
            Self::ExtraTensor(name) => write!(
                f,
                "tensor {} does not belong in a Whisper model of this size",
                foreign(name)
            ),
            Self::DuplicateTensor(name) => write!(f, "tensor {name} is there twice"),
            Self::TensorShape {
                tensor,
                found,
                expected,
            } => write!(
                f,
                "tensor {tensor} has shape {found:?} instead of {expected:?}"
            ),
            Self::QuantizationVersion { found, expected } => write!(
                f,
                "quantization format version {found}; only {expected} is supported"
            ),
            Self::StateWidths { audio, text } => {
                write!(f, "the encoder is {audio} wide but the decoder {text}")
            }
            Self::AudioContext { found, expected } => write!(
                f,
                "an audio context of {found} positions instead of {expected}"
            ),
            Self::TextContext { available, prompt } => write!(
                f,
                "a text context of {available} tokens, which cannot fit the {prompt}-token prompt"
            ),
            Self::VocabularySize { size } => write!(
                f,
                "a vocabulary of {size} tokens, which no Whisper model has"
            ),
            Self::VocabularyCount {
                count,
                minimum,
                maximum,
            } => write!(
                f,
                "the vocabulary has {count} entries instead of {minimum} to {maximum}"
            ),
            Self::MelShape { found, expected } => write!(
                f,
                "the mel filter bank is {} by {} instead of {} by {}",
                found.0, found.1, expected.0, expected.1
            ),
            Self::TensorAxes { axes } => write!(f, "a tensor with {axes} axes"),
            Self::TensorName { .. } => f.write_str("a tensor with a damaged name"),
            Self::TensorLayout {
                tensor,
                extents,
                number,
                format,
            } => write!(
                f,
                "tensor {tensor} cannot have shape {extents:?} as {format} (type {number})"
            ),
            Self::NegativeSize { section, value } => {
                write!(f, "{section} contains a size of {value}")
            }
            Self::StringLength {
                section,
                length,
                maximum,
            } => write!(
                f,
                "{section} contains a string of {length} bytes, maximum {maximum}"
            ),
            Self::QuantizedNonMatrix { tensor } => write!(
                f,
                "tensor {tensor} is q5_0, which is only supported for matrices"
            ),
            Self::NonFiniteTensor { tensor } => {
                write!(f, "{tensor} contains values that are not finite numbers")
            }
            Self::MixedMatrixFormats { tensors } => write!(
                f,
                "only some of the tensors {} are q5_0",
                tensors.join(", ")
            ),
            Self::Dimension {
                field,
                value,
                maximum,
            } => write!(f, "{field} {value}, expected 1 to {maximum}"),
            Self::HeadWidth { state, heads } => {
                write!(f, "state width {state} does not divide into {heads} heads")
            }
            Self::MelFilters(error) => error.fmt(f),
        }
    }
}

impl std::error::Error for ModelError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        // A filter bank's error is shown in full as this one's text.
        match self {
            Self::TensorName { source } => Some(source),
            _ => None,
        }
    }
}

/// Why a filter bank cannot be used for mel processing.
#[derive(Debug)]
pub enum MelFilterError {
    Shape {
        bins: usize,
        frequencies: usize,
        weights: usize,
    },
    Weight {
        index: usize,
        weight: f32,
    },
}

impl fmt::Display for MelFilterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shape {
                bins,
                frequencies,
                weights,
            } => write!(
                f,
                "{weights} mel filter weights for {bins} bins of {frequencies} frequencies"
            ),
            Self::Weight { index, weight } => write!(
                f,
                "mel filter weight {index} is {weight}, which is negative or not finite"
            ),
        }
    }
}

impl std::error::Error for MelFilterError {}

/// What `error` and each of its sources say, outermost first.
#[cfg(test)]
pub(crate) fn chain(error: &dyn std::error::Error) -> Vec<String> {
    std::iter::successors(Some(error), |error| error.source())
        .map(ToString::to_string)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_cause_is_told_once() {
        let cause = || std::io::Error::other("the cause");
        let threads = Error::Threads {
            requested: 4,
            worker: 2,
            source: cause(),
        };
        assert_eq!(
            chain(&threads),
            ["cannot start worker 2 for a pool of 4 threads", "the cause"]
        );
        let rejected = Error::Threads {
            requested: usize::MAX,
            worker: 0,
            source: cause(),
        };
        assert_eq!(
            chain(&rejected),
            [
                format!("cannot create a pool of {} threads", usize::MAX),
                "the cause".to_owned(),
            ]
        );
        let io = Error::Io {
            operation: "open".into(),
            path: "model.bin".into(),
            source: cause(),
        };
        assert_eq!(chain(&io), ["cannot open model.bin", "the cause"]);
        let level = Error::Options(OptionError::UnsupportedLevel(KernelLevel::Avx2));
        assert_eq!(
            chain(&level),
            ["invalid option: this CPU does not support the avx2 kernels"]
        );
    }
}
