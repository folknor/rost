use std::fmt;
use std::path::PathBuf;

pub type Result<T> = std::result::Result<T, Error>;

/// What can go wrong for a caller. Broken contracts between the crate's own modules, such as a
/// slice of the wrong length, panic instead.
#[derive(Debug)]
pub enum Error {
    /// An operation on a model file failed.
    Io {
        operation: String,
        path: PathBuf,
        source: std::io::Error,
    },
    /// The model file is damaged or of a kind the engine does not support.
    Model(String),
    /// The model file failed validation.
    ModelFile { path: PathBuf, kind: ModelError },
    /// Not a language code Whisper knows.
    UnknownLanguage(String),
    /// An option has a value that cannot work, alone or with this model.
    Options(OptionError),
    /// The threads of the pool could not be started.
    Threads {
        requested: usize,
        worker: usize,
        source: std::io::Error,
    },
    /// A score row could not yield a token or probability.
    Scores {
        window_start: usize,
        step: usize,
        row: usize,
    },
    /// The caller asked to stop.
    Cancelled,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io {
                operation,
                path,
                source,
            } => write!(f, "cannot {operation} {}: {source}", path.display()),
            Self::ModelFile { path, kind } => {
                write!(f, "unusable model: {}: {kind}", path.display())
            }
            Self::Model(what) => write!(f, "unusable model: {what}"),
            Self::UnknownLanguage(code) => write!(f, "unknown language code {code:?}"),
            Self::Options(what) => write!(f, "invalid option: {what}"),
            Self::Threads {
                requested,
                worker,
                source,
            } => write!(
                f,
                "cannot start worker {worker} for a pool of {requested} threads: {source}"
            ),
            Self::Scores {
                window_start,
                step,
                row,
            } => write!(
                f,
                "invalid decoder scores for window starting at mel frame {window_start}, step {step}, row {row}"
            ),
            Self::Cancelled => f.write_str("cancelled"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io { source, .. } | Self::Threads { source, .. } => Some(source),
            Self::ModelFile { kind, .. } => Some(kind),
            Self::Model(_)
            | Self::UnknownLanguage(_)
            | Self::Options(_)
            | Self::Scores { .. }
            | Self::Cancelled => None,
        }
    }
}

/// Invalid input to model loading, option preparation or transcription.
#[derive(Debug)]
pub enum OptionError {
    UnsupportedIsa(crate::kernels::Level),
    BeamWidth {
        width: usize,
        capacity: usize,
    },
    ZeroTokenLimit,
    AudioContext {
        positions: usize,
        full: Option<usize>,
    },
    ZeroFullAudioContext,
    FallbackTemperature(f32),
    Threshold(&'static str),
    LanguageUnavailable(crate::Language),
    SpectrogramRange {
        range: std::ops::Range<usize>,
        samples: usize,
    },
    PromptLength {
        tokens: usize,
        maximum: usize,
    },
    TextContext {
        required: usize,
        available: usize,
    },
    WrongEngine,
    Preview {
        width: usize,
        timestamps: bool,
        fallback_count: usize,
    },
}

impl fmt::Display for OptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedIsa(level) => {
                write!(f, "this CPU does not support the {level:?} kernels")
            }
            Self::BeamWidth { width, capacity } => {
                write!(f, "beam width {width}, expected 1 to {capacity}")
            }
            Self::ZeroTokenLimit => f.write_str("a token limit of 0"),
            Self::AudioContext {
                positions,
                full: Some(full),
            } => write!(
                f,
                "an audio context of {positions}, where the model takes 1 to {full}"
            ),
            Self::AudioContext {
                positions,
                full: None,
            } => write!(f, "an audio context of {positions}, expected at least 1"),
            Self::ZeroFullAudioContext => f.write_str("a full audio context of 0"),
            Self::FallbackTemperature(t) => write!(f, "a fallback temperature of {t}"),
            Self::Threshold(name) => write!(f, "threshold {name} is NaN"),
            Self::LanguageUnavailable(language) => {
                write!(f, "language {language}, which the model does not know")
            }
            Self::SpectrogramRange { range, samples } => write!(
                f,
                "spectrogram sample range {range:?} for {samples} samples"
            ),
            Self::PromptLength { tokens, maximum } => write!(
                f,
                "a prompt of {tokens} tokens, where the model takes at most {maximum}"
            ),
            Self::TextContext {
                required,
                available,
            } => write!(
                f,
                "starting text needs {required} tokens, but the model text context holds {available}"
            ),
            Self::WrongEngine => f.write_str("options belong to another engine"),
            Self::Preview {
                width,
                timestamps,
                fallback_count,
            } => write!(
                f,
                "preview requires untimed greedy decoding without fallback (width {width}, timestamps {timestamps}, {fallback_count} fallback temperatures)"
            ),
        }
    }
}

/// Why a model file could not be loaded.
#[derive(Debug)]
pub enum ModelError {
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
    Invalid(String),
}

impl fmt::Display for ModelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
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
                "tensor {name} does not belong in a Whisper model of this size"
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
            Self::Invalid(what) => f.write_str(what),
        }
    }
}

impl std::error::Error for ModelError {}
