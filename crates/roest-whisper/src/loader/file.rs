//! The container: a header, the mel filters, the vocabulary, then one record per tensor until the
//! end. All numbers are little-endian, and nothing is padded.

use std::collections::HashMap;
use std::io::{ErrorKind, Read, Seek, SeekFrom};
use std::path::Path;

use super::plan::{LIMIT, Plan};
use crate::error::{Error, ModelError, Result};
use crate::kernels::{Q5_0_BLOCK, Q5_0_BLOCK_BYTES, f16_to_f32, nonfinite_scale};
use crate::mel::{FREQUENCIES, MelFilters};
use crate::model::{Dims, Layout};
use crate::vocab::{SpecialTokens, Vocab};

/// `ggml` as a number, so the bytes are in the opposite order.
const MAGIC: [u8; 4] = *b"lmgg";

/// The header's type number is this times the version of the quantized formats, plus a number for
/// the default matrix type. The latter is not checked: every tensor states its own type, and those
/// are. A file whose tensors all load is usable whatever its header calls them.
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
    /// As ggml orders them, the length of a row first. Ones at the end are left out, since ggml
    /// pads every shape with them and whisper.cpp loads files that spell some out.
    extents: Vec<usize>,
    offset: u64,
    bytes: usize,
}

/// A model file whose weights have been located but not read.
pub(crate) struct ModelFile<'p, R> {
    pub layout: Layout,
    mel_filters: MelFilters,
    vocab: Vocab,
    records: HashMap<String, Record>,
    input: Input<'p, R>,
}

impl<'p, R: Read + Seek> ModelFile<'p, R> {
    pub fn open(input: R, path: &'p Path) -> Result<Self> {
        Self::with_limit(input, path, LIMIT)
    }

    pub(super) fn with_limit(input: R, path: &'p Path, limit: u64) -> Result<Self> {
        let mut input = Input::new(input, path)?;
        let (layout, special, quantization_version) = read_header(&mut input)?;
        let dims = layout.dims();
        let mut plan = Plan::new(dims, limit).map_err(|source| input.invalid(source))?;
        let mel_filters = read_mel_filters(&mut input, dims.mel_bins)?;
        let vocab = read_vocab(&mut input, dims.vocab, special)?;
        let mut records = HashMap::new();
        records
            .try_reserve(plan.slots.len())
            .map_err(|_| input.invalid(ModelError::Allocation))?;
        while input.position < input.len {
            let (name, record) = read_record(&mut input, &mut plan, &records)?;
            if record.kind == TensorType::Q5_0 && quantization_version != QUANTIZATION_VERSION {
                return Err(input.invalid(ModelError::QuantizationVersion {
                    found: quantization_version,
                    expected: QUANTIZATION_VERSION,
                }));
            }
            input.skip(record.bytes, &name)?;
            records.insert(name, record);
        }
        if let Some(name) = plan.slots.into_keys().min() {
            return Err(input.invalid(ModelError::MissingTensor(name)));
        }
        for tensors in plan.groups {
            let quantized = |name: &String| records[name].kind == TensorType::Q5_0;
            if tensors
                .iter()
                .any(|name| quantized(name) != quantized(&tensors[0]))
            {
                return Err(input.invalid(ModelError::MixedMatrixFormats { tensors }));
            }
        }
        Ok(Self {
            layout,
            mel_filters,
            vocab,
            records,
            input,
        })
    }

    pub fn invalid(&self, source: ModelError) -> Error {
        self.input.invalid(source)
    }

    pub fn quantized(&self, name: &str) -> bool {
        self.records[name].kind == TensorType::Q5_0
    }

    /// Each checked slot can be taken once.
    pub(super) fn take(&mut self, name: &str, shape: &[usize]) -> Result<(TensorType, Vec<u8>)> {
        let record = self
            .records
            .remove(name)
            .ok_or_else(|| self.invalid(ModelError::MissingTensor(name.to_owned())))?;
        assert_eq!(record.extents, without_final_ones(shape), "plan for {name}");
        self.input.seek(record.offset)?;
        let bytes = self.input.bytes(record.bytes, name)?;
        if record.kind == TensorType::Q5_0
            && nonfinite_scale(bytes.as_chunks::<Q5_0_BLOCK_BYTES>().0).is_some()
        {
            return Err(self.invalid(ModelError::NonFiniteTensor {
                tensor: name.to_owned(),
            }));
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

pub(super) fn reserved<T>(count: usize) -> Result<Vec<T>, ModelError> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(count)
        .map_err(|_| ModelError::Allocation)?;
    Ok(values)
}

/// The values of the tensor `name`, which must not be quantized.
pub(super) fn floats(
    name: &str,
    kind: TensorType,
    bytes: &[u8],
    values: &mut Vec<f32>,
) -> Result<(), ModelError> {
    let start = values.len();
    match kind {
        TensorType::F32 => {
            values.extend(bytes.as_chunks().0.iter().copied().map(f32::from_le_bytes));
        }
        TensorType::F16 => {
            values.extend(bytes.as_chunks().0.iter().copied().map(half));
        }
        TensorType::Q5_0 => {
            return Err(ModelError::QuantizedNonMatrix {
                tensor: name.to_owned(),
            });
        }
    }
    check_finite(name, values[start..].iter().copied())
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
fn read_header(input: &mut Input<'_, impl Read + Seek>) -> Result<(Layout, SpecialTokens, u32)> {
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
    let (layout, special) = dims.validate().map_err(|source| input.invalid(source))?;
    Ok((layout, special, file_type / VERSION_FACTOR))
}

fn read_mel_filters(input: &mut Input<'_, impl Read + Seek>, bins: usize) -> Result<MelFilters> {
    let what = "the mel filter bank";
    let frequencies = FREQUENCIES;
    let found = (input.count(what)?, input.count(what)?);
    let expected = (bins, frequencies);
    if found != expected {
        return Err(input.invalid(ModelError::MelShape { found, expected }));
    }
    let bytes = input.bytes(bins * frequencies * size_of::<f32>(), what)?;
    let mut weights = reserved(bins * frequencies).map_err(|source| input.invalid(source))?;
    weights.extend(bytes.as_chunks().0.iter().copied().map(f32::from_le_bytes));
    let filters = MelFilters::new(bins, frequencies, weights)
        .map_err(|error| input.invalid(ModelError::MelFilters(error)))?;
    // Individual silent bins are legal, but a silent bank erases every input.
    if filters.weights().iter().all(|&weight| weight == 0.0) {
        return Err(input.invalid(ModelError::Dimension {
            field: "active mel bin count",
            value: 0,
            maximum: bins,
        }));
    }
    Ok(filters)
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
    let mut pieces = reserved(count).map_err(|source| input.invalid(source))?;
    for _ in 0..count {
        pieces.push(input.string(LONGEST_PIECE, what)?);
    }
    Vocab::new(pieces, special).map_err(|source| input.invalid(source))
}

/// Only a required name can reach the payload or appear in an operation
/// or truncation message.
fn read_record(
    input: &mut Input<'_, impl Read + Seek>,
    plan: &mut Plan,
    records: &HashMap<String, Record>,
) -> Result<(String, Record)> {
    let what = "a tensor header";
    let axes = input.count(what)?;
    let name_len = input.count(what)?;
    let number = input.number(what)?;
    if !(1..=4).contains(&axes) {
        return Err(input.invalid(ModelError::TensorAxes { axes }));
    }
    let extents = (0..axes)
        .map(|_| input.count(what))
        .collect::<Result<Vec<_>>>()?;
    let name = input.string_of(name_len, LONGEST_NAME, what)?;
    let name = String::from_utf8(name)
        .map_err(|source| input.invalid(ModelError::TensorName { source }))?;
    let Some(slot) = plan.slots.remove(&name) else {
        if records.contains_key(&name) {
            return Err(input.invalid(ModelError::DuplicateTensor(name)));
        }
        return Err(input.invalid(ModelError::ExtraTensor(name)));
    };
    let kind = TensorType::from_number(number, &name).map_err(|source| input.invalid(source))?;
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
    if record.extents != without_final_ones(&slot.shape) {
        return Err(input.invalid(ModelError::TensorShape {
            tensor: name,
            found: record.extents,
            expected: slot.shape,
        }));
    }
    if !slot.matrix && kind == TensorType::Q5_0 {
        return Err(input.invalid(ModelError::QuantizedNonMatrix { tensor: name }));
    }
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
        let mut bytes = reserved(count).map_err(|source| self.invalid(source))?;
        bytes.resize(count, 0);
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

    fn invalid(&self, source: ModelError) -> Error {
        Error::ModelFile {
            path: self.path.to_owned(),
            source,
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
