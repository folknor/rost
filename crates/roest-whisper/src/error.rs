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
                "a text context of {available} tokens, with no room for text after the {prompt}-token prompt"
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
            Self::TensorName { source } => write!(f, "a tensor with a damaged name: {source}"),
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
        match self {
            Self::MelFilters(error) => Some(error),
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
