//! The container: a header, the mel filters, the vocabulary, then one record per tensor until the
//! end. All numbers are little-endian, and nothing is padded.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

use crate::WINDOW_POSITIONS;
use crate::error::{Error, ModelError, Result};
use crate::kernels::{Q5_0_BLOCK, Q5_0_BLOCK_BYTES, f16_to_f32};
use crate::mel::{FFT_SIZE, MelFilters};
use crate::model::Dims;
use crate::vocab::{SpecialTokens, Vocab};

/// `ggml` as a number, so the bytes are in the opposite order.
const MAGIC: [u8; 4] = *b"lmgg";

/// The header's type number is this times the version of the quantized formats, plus a number for
/// the type of most matrices. The latter is not used, since every tensor states its own type.
const VERSION_FACTOR: u32 = 1000;

/// ggml raises its version whenever the layout of a quantized format changes. q5_0 blocks of any
/// other version would load without an error and give nonsense.
const QUANTIZATION_VERSION: u32 = 2;

/// No real piece or tensor name comes near these. They keep a damaged length from allocating
/// gigabytes.
const LONGEST_PIECE: usize = 1024;
const LONGEST_NAME: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum TensorType {
    F32,
    F16,
    Q5_0,
}

impl TensorType {
    fn from_number(number: u32, tensor: &str) -> std::result::Result<Self, ModelError> {
        let name = match number {
            0 => return Ok(Self::F32),
            1 => return Ok(Self::F16),
            6 => return Ok(Self::Q5_0),
            2 => "q4_0",
            3 => "q4_1",
            7 => "q5_1",
            8 => "q8_0",
            _ => "unknown",
        };
        Err(ModelError::TensorType {
            tensor: tensor.to_owned(),
            number,
            name,
        })
    }

    /// The size of a tensor, or `None` if its rows are not whole blocks or it is absurdly large.
    fn bytes(self, extents: &[usize]) -> Option<usize> {
        let (block, block_bytes) = match self {
            Self::F32 => (1, 4),
            Self::F16 => (1, 2),
            Self::Q5_0 => (Q5_0_BLOCK, Q5_0_BLOCK_BYTES),
        };
        let (&row, rest) = extents.split_first()?;
        if !row.is_multiple_of(block) {
            return None;
        }
        rest.iter()
            .try_fold(row / block, |size, &extent| size.checked_mul(extent))?
            .checked_mul(block_bytes)
    }
}

/// Where a tensor is.
struct Record {
    kind: TensorType,
    /// As ggml orders them, the length of a row first. Ones at the end are left out.
    extents: Vec<usize>,
    offset: u64,
    bytes: usize,
}

/// A model file whose weights have been located but not read.
pub(crate) struct ModelFile<'p, R> {
    pub dims: Dims,
    mel_filters: MelFilters,
    vocab: Vocab,
    records: HashMap<String, Record>,
    input: Input<'p, R>,
}

impl<'p, R: Read + Seek> ModelFile<'p, R> {
    pub fn open(input: R, path: &'p Path) -> Result<Self> {
        let mut input = Input::new(input, path)?;
        let (dims, quantization_version) = read_header(&mut input)?;
        let special = SpecialTokens::for_vocab_size(dims.vocab)
            .map_err(|_| input.invalid(ModelError::VocabularySize { size: dims.vocab }))?;
        check_contexts(&dims, &special).map_err(|kind| input.invalid(kind))?;
        let mel_filters = read_mel_filters(&mut input, dims.mel_bins)?;
        let vocab = read_vocab(&mut input, dims.vocab, special)?;
        let mut records = HashMap::new();
        while input.position < input.len {
            let (name, record) = read_record(&mut input)?;
            if record.kind == TensorType::Q5_0 && quantization_version != QUANTIZATION_VERSION {
                return Err(input.invalid(ModelError::QuantizationVersion {
                    found: quantization_version,
                    expected: QUANTIZATION_VERSION,
                }));
            }
            if records.contains_key(&name) {
                return Err(input.invalid(ModelError::DuplicateTensor(name)));
            }
            records.insert(name, record);
        }
        Ok(Self {
            dims,
            mel_filters,
            vocab,
            records,
            input,
        })
    }

    pub fn invalid(&self, kind: ModelError) -> Error {
        self.input.invalid(kind)
    }

    pub fn quantized(&self, name: &str) -> bool {
        self.records
            .get(name)
            .is_some_and(|r| r.kind == TensorType::Q5_0)
    }

    /// Reads the tensor `name`, which must have these extents, the length of a row first. Each can
    /// be taken once.
    pub(super) fn take(&mut self, name: &str, extents: &[usize]) -> Result<(TensorType, Vec<u8>)> {
        let record = self.records.remove(name).ok_or_else(|| {
            self.input
                .invalid(ModelError::MissingTensor(name.to_owned()))
        })?;
        if record.extents != without_final_ones(extents) {
            return Err(self.input.invalid(ModelError::TensorShape {
                tensor: name.to_owned(),
                found: record.extents,
                expected: extents.to_vec(),
            }));
        }
        self.input.seek(record.offset)?;
        let bytes = self.input.bytes(record.bytes, name)?;
        if record.kind == TensorType::Q5_0 {
            let (blocks, _) = bytes.as_chunks::<Q5_0_BLOCK_BYTES>();
            let scales = blocks.iter().map(|block| half([block[0], block[1]]));
            check_finite(name, scales).map_err(|kind| self.invalid(kind))?;
        }
        Ok((record.kind, bytes))
    }

    /// What is left once every tensor of the model has been taken.
    pub fn finish(self) -> Result<(MelFilters, Vocab)> {
        // The first by name, so that the message is the same every time.
        if let Some(name) = self.records.keys().min() {
            return Err(self.input.invalid(ModelError::ExtraTensor(name.to_owned())));
        }
        Ok((self.mel_filters, self.vocab))
    }
}

/// The values of the tensor `name`, which must not be quantized.
pub(super) fn floats(
    name: &str,
    kind: TensorType,
    bytes: &[u8],
) -> std::result::Result<Vec<f32>, ModelError> {
    let values: Vec<f32> = match kind {
        TensorType::F32 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|&value| f32::from_le_bytes(value))
            .collect(),
        TensorType::F16 => bytes
            .as_chunks()
            .0
            .iter()
            .map(|&value| half(value))
            .collect(),
        TensorType::Q5_0 => {
            return Err(ModelError::QuantizedNonMatrix {
                tensor: name.to_owned(),
            });
        }
    };
    check_finite(name, values.iter().copied())?;
    Ok(values)
}

fn half(bytes: [u8; 2]) -> f32 {
    f16_to_f32(u16::from_le_bytes(bytes))
}

fn check_finite(
    name: &str,
    mut values: impl Iterator<Item = f32>,
) -> std::result::Result<(), ModelError> {
    if values.all(f32::is_finite) {
        return Ok(());
    }
    Err(ModelError::NonFiniteTensor {
        tensor: name.to_owned(),
    })
}

fn without_final_ones(extents: &[usize]) -> &[usize] {
    let len = extents.iter().rposition(|&extent| extent != 1);
    &extents[..len.map_or(0, |last| last + 1)]
}

/// The sizes, and the version of the quantized formats.
fn read_header(input: &mut Input<'_, impl Read + Seek>) -> Result<(Dims, u32)> {
    match input.array("the header")? {
        MAGIC => {}
        [b'G', b'G', b'U', b'F'] => {
            return Err(input.invalid(ModelError::Gguf));
        }
        _ => return Err(input.invalid(ModelError::Magic)),
    }
    let mut next = || input.count("the header");
    let vocab = next()?;
    let audio_context = next()?;
    let audio_state = next()?;
    let audio_heads = next()?;
    let audio_layers = next()?;
    let text_context = next()?;
    let text_state = next()?;
    let text_heads = next()?;
    let text_layers = next()?;
    let mel_bins = next()?;
    let file_type = input.number("the header")?;
    if audio_state != text_state {
        return Err(input.invalid(ModelError::StateWidths {
            audio: audio_state,
            text: text_state,
        }));
    }
    let dims = Dims {
        vocab,
        audio_context,
        audio_layers,
        audio_heads,
        text_context,
        text_layers,
        text_heads,
        state: audio_state,
        mel_bins,
    };
    dims.validate().map_err(|kind| input.invalid(kind))?;
    Ok((dims, file_type / VERSION_FACTOR))
}

#[allow(clippy::unwrap_in_result)] // A bad file is an error, a broken contract panics.
fn check_contexts(dims: &Dims, special: &SpecialTokens) -> std::result::Result<(), ModelError> {
    // Live piece sizing relies on this guarantee. Supporting other contexts
    // would require sizing pieces from the loaded model at run time.
    // The supported vocabulary sizes determine this suffix, including
    // both zero and the timestamp at the end of a full window.
    assert_eq!(
        dims.vocab - special.timestamp_begin as usize,
        WINDOW_POSITIONS.get() + 1
    );
    let full = WINDOW_POSITIONS.get();
    if dims.audio_context != full {
        return Err(ModelError::AudioContext {
            found: dims.audio_context,
            expected: full,
        });
    }
    let prompt = special
        .transcription_prompt(crate::Language::ENGLISH, false)
        .expect("all supported vocabularies accept English")
        .count();
    if dims.text_context <= prompt {
        return Err(ModelError::TextContext {
            available: dims.text_context,
            prompt,
        });
    }
    Ok(())
}

fn read_mel_filters(input: &mut Input<'_, impl Read + Seek>, bins: usize) -> Result<MelFilters> {
    let what = "the mel filter bank";
    let frequencies = FFT_SIZE / 2 + 1;
    let found = (input.count(what)?, input.count(what)?);
    let expected = (bins, frequencies);
    if found != expected {
        return Err(input.invalid(ModelError::MelShape { found, expected }));
    }
    let bytes = input.bytes(bins * frequencies * size_of::<f32>(), what)?;
    let weights = bytes
        .as_chunks()
        .0
        .iter()
        .map(|&bytes| f32::from_le_bytes(bytes))
        .collect();
    MelFilters::new(bins, frequencies, weights)
        .map_err(|error| input.invalid(ModelError::MelFilters(error)))
}

/// `size` counts every token of the model. A file need not name the special ones, and most leave
/// out all or nearly all of them.
fn read_vocab(
    input: &mut Input<'_, impl Read + Seek>,
    size: usize,
    special: SpecialTokens,
) -> Result<Vocab> {
    let what = "the vocabulary";
    let count = input.count(what)?;
    let has_all_text = u32::try_from(count).is_ok_and(|count| count >= special.end_of_text);
    if !has_all_text || count > size {
        return Err(input.invalid(ModelError::VocabularyCount {
            count,
            minimum: special.end_of_text,
            maximum: size,
        }));
    }
    let pieces = (0..count)
        .map(|_| input.string(LONGEST_PIECE, what))
        .collect::<Result<_>>()?;
    let vocab = Vocab::new(pieces, special);
    if !vocab.can_encode() {
        return Err(input.invalid(ModelError::Vocabulary));
    }
    Ok(vocab)
}

/// Reads what comes before a tensor's data, and skips the data.
fn read_record(input: &mut Input<'_, impl Read + Seek>) -> Result<(String, Record)> {
    let what = "a tensor header";
    let axes = input.count(what)?;
    let name_len = input.count(what)?;
    let kind = input.number(what)?;
    if !(1..=4).contains(&axes) {
        return Err(input.invalid(ModelError::TensorAxes { axes }));
    }
    let extents = (0..axes)
        .map(|_| input.count(what))
        .collect::<Result<Vec<_>>>()?;
    let name = input.string_of(name_len, LONGEST_NAME, what)?;
    let name = String::from_utf8(name)
        .map_err(|error| input.invalid(ModelError::TensorName { source: error }))?;
    let number = kind;
    let kind = TensorType::from_number(number, &name).map_err(|kind| input.invalid(kind))?;
    let bytes = kind
        .bytes(&extents)
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| {
            input.invalid(ModelError::TensorLayout {
                tensor: name.clone(),
                extents: extents.clone(),
                number,
                format: match kind {
                    TensorType::F32 => "F32",
                    TensorType::F16 => "F16",
                    TensorType::Q5_0 => "Q5_0",
                },
            })
        })?;
    let record = Record {
        kind,
        extents: without_final_ones(&extents).to_vec(),
        offset: input.position,
        bytes,
    };
    input.skip(bytes, &name)?;
    Ok((name, record))
}

/// Reads a file of known length, so that a damaged length is noticed before anything is allocated.
struct Input<'p, R> {
    inner: R,
    path: &'p Path,
    position: u64,
    len: u64,
}

impl<'p, R: Read + Seek> Input<'p, R> {
    fn new(mut inner: R, path: &'p Path) -> Result<Self> {
        let len = inner
            .seek(SeekFrom::End(0))
            .and_then(|len| inner.rewind().map(|()| len))
            .map_err(|source| Error::Io {
                operation: "seek to measure and rewind".to_owned(),
                path: path.to_owned(),
                source,
            })?;
        Ok(Self {
            inner,
            path,
            position: 0,
            len,
        })
    }

    /// Where the next `count` bytes end.
    fn end_of(&self, count: usize, what: &str) -> Result<u64> {
        u64::try_from(count)
            .ok()
            .and_then(|count| self.position.checked_add(count))
            .filter(|&end| end <= self.len)
            .ok_or_else(|| self.invalid(ModelError::Truncated(what.to_owned())))
    }

    fn fill(&mut self, out: &mut [u8], what: &str) -> Result<()> {
        let end = self.end_of(out.len(), what)?;
        self.inner
            .read_exact(out)
            .map_err(|source| match source.kind() {
                // It has become shorter since it was opened.
                ErrorKind::UnexpectedEof => self.invalid(ModelError::Truncated(what.to_owned())),
                _ => Error::Io {
                    operation: format!("read {what} from"),
                    path: self.path.to_owned(),
                    source,
                },
            })?;
        self.position = end;
        Ok(())
    }

    fn bytes(&mut self, count: usize, what: &str) -> Result<Vec<u8>> {
        self.end_of(count, what)?;
        let mut bytes = vec![0; count];
        self.fill(&mut bytes, what)?;
        Ok(bytes)
    }

    fn array(&mut self, what: &str) -> Result<[u8; 4]> {
        let mut bytes = [0; 4];
        self.fill(&mut bytes, what)?;
        Ok(bytes)
    }

    fn number(&mut self, what: &str) -> Result<u32> {
        self.array(what).map(u32::from_le_bytes)
    }

    /// A size, which files store as a signed number.
    fn count(&mut self, what: &'static str) -> Result<usize> {
        let number = self.array(what).map(i32::from_le_bytes)?;
        usize::try_from(number).map_err(|_| {
            self.invalid(ModelError::NegativeSize {
                section: what,
                value: number,
            })
        })
    }

    /// A length, then that many bytes.
    fn string(&mut self, longest: usize, what: &'static str) -> Result<Vec<u8>> {
        let len = self.count(what)?;
        self.string_of(len, longest, what)
    }

    fn string_of(&mut self, len: usize, longest: usize, what: &'static str) -> Result<Vec<u8>> {
        if len > longest {
            return Err(self.invalid(ModelError::StringLength {
                section: what,
                length: len,
                maximum: longest,
            }));
        }
        self.bytes(len, what)
    }

    fn skip(&mut self, count: usize, what: &str) -> Result<()> {
        let end = self.end_of(count, what)?;
        self.seek(end)
    }

    fn invalid(&self, kind: ModelError) -> Error {
        Error::ModelFile {
            path: self.path.to_owned(),
            kind,
        }
    }

    fn seek(&mut self, position: u64) -> Result<()> {
        self.inner
            .seek(SeekFrom::Start(position))
            .map_err(|source| Error::Io {
                operation: format!("seek to byte {position} in"),
                path: self.path.to_owned(),
                source,
            })?;
        self.position = position;
        Ok(())
    }
}
