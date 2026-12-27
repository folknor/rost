use std::io::Cursor;
use std::path::Path;

use super::{ModelFile, frames_first, load, read};
use crate::error::{Error, ModelError, Result, chain};
use crate::kernels::{Compute, LayerNorm, Linear, Matrix, dequantize, f16_to_f32};
use crate::loader::WeightFormat::{self, AsStored, F32};
use crate::model::{Model, Network, SelfAttention};

const VOCAB: usize = 51_865;
const STATE: usize = 32;
const BINS: usize = 2;
const TEXT_CONTEXT: usize = 6;

const TYPE_F32: u32 = 0;
const TYPE_F16: u32 = 1;
const TYPE_Q5_0: u32 = 6;

struct Tensor {
    name: String,
    kind: u32,
    /// In the order of the file, the length of a row first.
    extents: Vec<usize>,
    data: Vec<u8>,
}

impl Tensor {
    /// Fills it with numbers that differ from place to place and between tensors.
    fn new(name: &str, kind: u32, extents: &[usize]) -> Self {
        let count: usize = extents.iter().product();
        let seed = name
            .bytes()
            .fold(7usize, |seed, byte| (seed * 31 + usize::from(byte)) % 9973);
        let mixed = |i: usize| (seed + i).wrapping_mul(2_654_435_761) >> 7;
        let data = match kind {
            TYPE_F32 => (0..count)
                .flat_map(|i| f32::from(low_bits(mixed(i))).to_le_bytes())
                .collect(),
            // Below the exponent of infinity.
            TYPE_F16 => (0..count)
                .flat_map(|i| (low_bits(mixed(i)) % 0x7c00).to_le_bytes())
                .collect(),
            TYPE_Q5_0 => (0..count / 32)
                .flat_map(|block| {
                    let mut bytes = [0; 22];
                    for (i, byte) in bytes.iter_mut().enumerate() {
                        *byte = low_bits(mixed(block * 22 + i)).to_le_bytes()[0];
                    }
                    bytes[1] = 0x3c; // a scale from 1 to 1.25
                    bytes
                })
                .collect(),
            _ => vec![0; count],
        };
        Self {
            name: name.to_owned(),
            kind,
            extents: extents.to_vec(),
            data,
        }
    }

    /// The values as floats, decoded without the loader.
    fn values(&self) -> Vec<f32> {
        match self.kind {
            TYPE_F32 => self
                .data
                .as_chunks()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            TYPE_F16 => self
                .data
                .as_chunks()
                .0
                .iter()
                .map(|&b| f16_to_f32(u16::from_le_bytes(b)))
                .collect(),
            _ => {
                let mut values = vec![0.0; self.data.len() / 22 * 32];
                dequantize(&self.data, &mut values);
                values
            }
        }
    }
}

fn low_bits(number: usize) -> u16 {
    u16::try_from(number & 0xffff).expect("16 bits")
}

struct Sample {
    magic: [u8; 4],
    header: [usize; 11],
    filter_size: [usize; 2],
    filter_value: f32,
    pieces: usize,
    tensors: Vec<Tensor>,
}

impl Sample {
    /// A model with one layer on each side. `matrix` is the type of the matrices.
    fn new(matrix: u32) -> Self {
        let narrow = if matrix == TYPE_F32 {
            TYPE_F32
        } else {
            TYPE_F16
        };
        let mut tensors = vec![
            Tensor::new("encoder.conv1.weight", narrow, &[3, BINS, STATE]),
            Tensor::new("encoder.conv1.bias", TYPE_F32, &[1, STATE]),
            Tensor::new("encoder.conv2.weight", narrow, &[3, STATE, STATE]),
            Tensor::new("encoder.conv2.bias", TYPE_F32, &[1, STATE]),
            Tensor::new("encoder.positional_embedding", TYPE_F32, &[STATE, 1500]),
            Tensor::new("decoder.token_embedding.weight", matrix, &[STATE, VOCAB]),
            Tensor::new(
                "decoder.positional_embedding",
                TYPE_F32,
                &[STATE, TEXT_CONTEXT],
            ),
        ];
        let mut add = |name: &str, kind: u32, extents: &[usize]| {
            tensors.push(Tensor::new(name, kind, extents));
        };
        let norms = [
            "encoder.ln_post",
            "encoder.blocks.0.attn_ln",
            "encoder.blocks.0.mlp_ln",
            "decoder.ln",
            "decoder.blocks.0.attn_ln",
            "decoder.blocks.0.cross_attn_ln",
            "decoder.blocks.0.mlp_ln",
        ];
        for norm in norms {
            add(&format!("{norm}.weight"), TYPE_F32, &[STATE]);
            add(&format!("{norm}.bias"), TYPE_F32, &[STATE]);
        }
        for attention in [
            "encoder.blocks.0.attn",
            "decoder.blocks.0.attn",
            "decoder.blocks.0.cross_attn",
        ] {
            for part in ["key", "value", "query", "out"] {
                let name = format!("{attention}.{part}");
                add(&format!("{name}.weight"), matrix, &[STATE, STATE]);
                if part != "key" {
                    add(&format!("{name}.bias"), TYPE_F32, &[STATE]);
                }
            }
        }
        for mlp in ["encoder.blocks.0.mlp", "decoder.blocks.0.mlp"] {
            add(&format!("{mlp}.0.weight"), matrix, &[STATE, 4 * STATE]);
            add(&format!("{mlp}.0.bias"), TYPE_F32, &[4 * STATE]);
            add(&format!("{mlp}.2.weight"), matrix, &[4 * STATE, STATE]);
            add(&format!("{mlp}.2.bias"), TYPE_F32, &[STATE]);
        }
        Self {
            magic: *b"lmgg",
            header: [
                VOCAB,
                1500,
                STATE,
                2,
                1,
                TEXT_CONTEXT,
                STATE,
                4,
                1,
                BINS,
                2008,
            ],
            filter_size: [BINS, 201],
            filter_value: 0.5,
            pieces: 50_258,
            tensors,
        }
    }

    fn tensor(&mut self, name: &str) -> &mut Tensor {
        self.tensors
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .expect("a tensor of the sample")
    }

    fn values(&self, name: &str) -> Vec<f32> {
        self.tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .expect("a tensor of the sample")
            .values()
    }

    /// Different everywhere, with `filter_value` at the end.
    fn filters(&self) -> Vec<f32> {
        let count = self.filter_size.iter().product::<usize>();
        let mut filters: Vec<f32> = (0..count).map(|i| f32::from(low_bits(i))).collect();
        filters[count - 1] = self.filter_value;
        filters
    }

    fn bytes(&self) -> Vec<u8> {
        fn put(out: &mut Vec<u8>, number: usize) {
            let number = u32::try_from(number).expect("small");
            out.extend(number.to_le_bytes());
        }
        let mut out = self.magic.to_vec();
        for number in self.header.into_iter().chain(self.filter_size) {
            put(&mut out, number);
        }
        for weight in self.filters() {
            out.extend(weight.to_le_bytes());
        }
        put(&mut out, self.pieces);
        for id in 0..self.pieces {
            let piece =
                u8::try_from(id).map_or_else(|_| format!("<{id}>").into_bytes(), |byte| vec![byte]);
            put(&mut out, piece.len());
            out.extend(piece);
        }
        for tensor in &self.tensors {
            put(&mut out, tensor.extents.len());
            put(&mut out, tensor.name.len());
            put(&mut out, tensor.kind.try_into().expect("small"));
            for &extent in &tensor.extents {
                put(&mut out, extent);
            }
            out.extend(tensor.name.bytes());
            out.extend(&tensor.data);
        }
        out
    }

    fn load(&self, format: WeightFormat) -> Result<Model> {
        parse(&self.bytes(), format)
    }
}

/// A model with one layer on each side and weights without meaning, for tests of the whole engine. Its
/// text context has room for three tokens after the prompt.
pub(crate) fn sample_model() -> Vec<u8> {
    let mut sample = Sample::new(TYPE_Q5_0);
    // Numbers this large would drown the audio.
    for tensor in &mut sample.tensors {
        if tensor.kind == TYPE_F32 {
            let values = tensor.values();
            tensor.data = values
                .iter()
                .flat_map(|x| (x / 65_536.0).to_le_bytes())
                .collect();
        }
    }
    sample.bytes()
}

fn compute() -> Compute {
    crate::reference::compute(1)
}

fn parse(bytes: &[u8], format: WeightFormat) -> Result<Model> {
    let path = Path::new("sample.bin");
    read(Cursor::new(bytes), path, &compute(), format, format)
}

/// What is wrong with a file that must be refused as a bad model.
fn refusal(bytes: &[u8]) -> String {
    match parse(bytes, AsStored) {
        Err(error @ Error::ModelFile { .. }) => {
            let told = chain(&error);
            assert_eq!(told[0], "unusable model sample.bin");
            told[1..].join(": ")
        }
        Err(other) => panic!("the wrong kind of error: {other}"),
        Ok(_) => panic!("a bad file was loaded"),
    }
}

fn rows(matrix: &Matrix) -> Vec<f32> {
    let mut out = vec![0.0; matrix.rows() * matrix.cols()];
    for (i, row) in out.chunks_exact_mut(matrix.cols()).enumerate() {
        matrix.read_row(i, row);
    }
    out
}

#[track_caller]
fn assert_same(found: &[f32], expected: &[f32]) {
    assert!(
        found.len() == expected.len()
            && found
                .iter()
                .zip(expected)
                .all(|(a, b)| a.to_bits() == b.to_bits())
    );
}

#[test]
fn convolutions_get_whole_frames() {
    let file = [
        1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 4.0, 5.0, 6.0, 40.0, 50.0, 60.0,
    ];
    let frames = [
        1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0, 5.0, 50.0, 6.0, 60.0,
    ];
    assert_same(&frames_first(&file, 2).expect("tiny"), &frames);
}

/// Compares every tensor of a loaded model with the sample it came from.
fn check(sample: &Sample, model: &Model) {
    let values = |name: &str| sample.values(name);

    let encoder = &model.network.encoder;
    let conv = values("encoder.conv1.weight");
    assert_same(
        &rows(&encoder.conv1.weight),
        &frames_first(&conv, BINS).expect("tiny"),
    );
    let conv = values("encoder.conv2.weight");
    let found = rows(&encoder.conv2.weight);
    for (output, input, frame) in [(0, 0, 0), (3, 17, 2), (31, 30, 1)] {
        assert_same(
            &[found[output * 3 * STATE + frame * STATE + input]],
            &[conv[(output * STATE + input) * 3 + frame]],
        );
    }
    for (conv, name) in [
        (&encoder.conv1, "encoder.conv1.bias"),
        (&encoder.conv2, "encoder.conv2.bias"),
    ] {
        assert_same(conv.bias.as_deref().expect("a bias"), &values(name));
    }
    assert_same(&encoder.positions, &values("encoder.positional_embedding"));
    check_norm(sample, &model.network.decoder.audio.norm, "encoder.ln_post");

    let decoder = &model.network.decoder;
    let embedding = values("decoder.token_embedding.weight");
    assert_same(&rows(&decoder.embedding.weight), &embedding);
    assert!(decoder.embedding.bias.is_none());
    assert_same(&decoder.positions, &values("decoder.positional_embedding"));
    check_norm(sample, &decoder.norm, "decoder.ln");

    let layer = &encoder.layers[0];
    let name = |part: &str| format!("encoder.blocks.0.{part}");
    check_norm(sample, &layer.attention_norm, &name("attn_ln"));
    check_self_attention(sample, &layer.attention, &name("attn"));
    check_norm(sample, &layer.feed_forward_norm, &name("mlp_ln"));
    check_linear(sample, &layer.feed_forward.expand, &[&name("mlp.0")]);
    check_linear(sample, &layer.feed_forward.contract, &[&name("mlp.2")]);

    let layer = &decoder.layers[0];
    let name = |part: &str| format!("decoder.blocks.0.{part}");
    check_norm(sample, &layer.self_attention_norm, &name("attn_ln"));
    check_self_attention(sample, &layer.self_attention, &name("attn"));
    check_norm(sample, &layer.cross_attention_norm, &name("cross_attn_ln"));
    let cross = &layer.cross_attention;
    check_linear(sample, &cross.query, &[&name("cross_attn.query")]);
    check_linear(
        sample,
        &decoder.audio.stacks[0].projection,
        &[&name("cross_attn.key"), &name("cross_attn.value")],
    );
    check_linear(sample, &cross.out, &[&name("cross_attn.out")]);
    check_norm(sample, &layer.feed_forward_norm, &name("mlp_ln"));
    check_linear(sample, &layer.feed_forward.expand, &[&name("mlp.0")]);
    check_linear(sample, &layer.feed_forward.contract, &[&name("mlp.2")]);
}

fn check_norm(sample: &Sample, norm: &LayerNorm, name: &str) {
    assert_same(&norm.gain, &sample.values(&format!("{name}.weight")));
    assert_same(&norm.bias, &sample.values(&format!("{name}.bias")));
}

fn check_self_attention(sample: &Sample, attention: &SelfAttention, name: &str) {
    let part = |part: &str| format!("{name}.{part}");
    check_linear(
        sample,
        &attention.query_key_value,
        &[&part("query"), &part("key"), &part("value")],
    );
    check_linear(sample, &attention.out, &[&part("out")]);
}

/// `names` are the tensors stacked in `layer`. Keys have no bias in the file.
fn check_linear(sample: &Sample, layer: &Linear, names: &[&str]) {
    let (mut weight, mut bias) = (Vec::new(), Vec::new());
    for name in names {
        weight.extend(sample.values(&format!("{name}.weight")));
        if name.ends_with(".key") {
            bias.extend([0.0; STATE]);
        } else {
            bias.extend(sample.values(&format!("{name}.bias")));
        }
    }
    assert_same(&rows(&layer.weight), &weight);
    assert_same(layer.bias.as_deref().expect("a bias"), &bias);
}

#[test]
fn every_tensor_goes_to_its_place() {
    for matrix in [TYPE_F32, TYPE_F16, TYPE_Q5_0] {
        let mut sample = Sample::new(matrix);
        for format in [AsStored, F32] {
            let model = sample.load(format).expect("a good file");
            check(&sample, &model);
            let quantized = matrix == TYPE_Q5_0 && format == AsStored;
            for part in [
                &model.network.encoder.layers[0].attention.query_key_value,
                &model.network.decoder.audio.stacks[0].projection,
            ] {
                assert_eq!(part.weight.is_quantized(), quantized);
            }
            let dims = model.network.layout().dims();
            assert_eq!((dims.audio_heads, dims.text_heads), (2, 4));
            assert_same(model.mel_filters.weights(), &sample.filters());
            assert_eq!(model.vocab.text(&[12, 50_256, 50_257]), "\x0c<50256>");
        }
        sample.tensors.reverse();
        check(&sample, &sample.load(AsStored).expect("a good file"));
    }
}

/// The expected weights are worked out by hand, since the other tests use the crate's own decoder.
#[test]
fn quantized_blocks_are_read_as_ggml_writes_them() {
    let name = "encoder.blocks.0.attn.key.weight";
    let mut sample = Sample::new(TYPE_Q5_0);
    let block = &mut sample.tensor(name).data[22..44];
    block.fill(0);
    block[1] = 0x38; // 0.5
    block[2] = 0b10; // the top bit of weight 1
    block[5] = 0x80; // and of weight 31
    block[6] = 0x52; // weight 16 is 5, weight 0 is 2
    block[21] = 0xf0; // weight 31 is 15
    let mut expected = [-8.0; 32];
    expected[0] = -7.0;
    expected[1] = 0.0;
    expected[16] = -5.5;
    expected[31] = 7.5;
    for format in [AsStored, F32] {
        let model = sample.load(format).expect("a good file");
        let weight = &model.network.encoder.layers[0]
            .attention
            .query_key_value
            .weight;
        let mut row = [0.0; 32];
        weight.read_row(STATE + 1, &mut row);
        assert_same(&row, &expected);
    }
}

#[test]
fn half_and_full_precision_can_be_stacked() {
    let name = "decoder.blocks.0.attn.value.weight";
    let mut sample = Sample::new(TYPE_F16);
    *sample.tensor(name) = Tensor::new(name, TYPE_F32, &[STATE, STATE]);
    check(&sample, &sample.load(AsStored).expect("a good file"));
}

#[test]
fn stacks_stop_at_changes_of_cross_attention_format() {
    let mut sample = Sample::new(TYPE_Q5_0);
    sample.header[8] = 3;
    for i in [1, 2] {
        let layer: Vec<_> = sample
            .tensors
            .iter()
            .filter(|t| t.name.starts_with("decoder.blocks.0."))
            .map(|t| {
                let name = t.name.replace("blocks.0", &format!("blocks.{i}"));
                let kind = if i == 2 && t.kind == TYPE_Q5_0 {
                    TYPE_F16
                } else {
                    t.kind
                };
                Tensor::new(&name, kind, &t.extents)
            })
            .collect();
        sample.tensors.extend(layer);
    }
    let model = sample.load(AsStored).expect("mixed layers");
    let stacks = &model.network.decoder.audio.stacks;
    assert_eq!(stacks.len(), 2);
    assert_eq!((stacks[0].layers, stacks[1].layers), (2, 1));
    check_linear(
        &sample,
        &stacks[0].projection,
        &[
            "decoder.blocks.0.cross_attn.key",
            "decoder.blocks.0.cross_attn.value",
            "decoder.blocks.1.cross_attn.key",
            "decoder.blocks.1.cross_attn.value",
        ],
    );
    check_linear(
        &sample,
        &stacks[1].projection,
        &[
            "decoder.blocks.2.cross_attn.key",
            "decoder.blocks.2.cross_attn.value",
        ],
    );
}

/// Neither says anything about the weights that the tensors do not say themselves.
#[test]
fn the_default_type_and_ones_after_a_shape_refuse_nothing() {
    let mut sample = Sample::new(TYPE_Q5_0);
    sample.header[10] = 2007;
    sample.tensor("decoder.ln.bias").extents.push(1);
    check(&sample, &sample.load(AsStored).expect("a usable file"));
}

#[test]
fn each_side_has_its_own_weight_format() {
    let bytes = Sample::new(TYPE_Q5_0).bytes();
    let path = Path::new("sample.bin");
    let model = read(Cursor::new(bytes), path, &compute(), F32, AsStored).expect("a good file");
    let encoder = &model.network.encoder.layers[0].feed_forward.expand.weight;
    let decoder = &model.network.decoder.layers[0].feed_forward.expand.weight;
    assert!(!encoder.is_quantized());
    assert!(decoder.is_quantized());
    assert!(
        model.network.decoder.audio.stacks[0]
            .projection
            .weight
            .is_quantized()
    );
}

#[test]
fn a_file_cut_short_anywhere_is_incomplete() {
    let bytes = Sample::new(TYPE_Q5_0).bytes();
    let early = 0..200;
    let spread = (200..bytes.len()).step_by(9973);
    let late = bytes.len() - 100..bytes.len();
    for len in early.chain(spread).chain(late) {
        let what = refusal(&bytes[..len]);
        // A cut exactly between two tensors leaves a complete but smaller file.
        assert!(
            what.contains("incomplete") || what.contains("missing"),
            "{len}: {what}"
        );
    }
    let mut longer = bytes;
    longer.push(0);
    assert!(refusal(&longer).contains("incomplete"));
}

#[test]
fn unusable_files_say_what_is_wrong() {
    const NORM: &str = "decoder.ln.bias";
    const QUERY: &str = "encoder.blocks.0.attn.query.weight";
    type Change = fn(&mut Sample);
    let cases: &[(&str, Change)] = &[
        ("GGUF", |s| s.magic = *b"GGUF"),
        ("not a legacy GGML", |s| s.magic = *b"RIFF"),
        ("vocabulary of 51867", |s| s.header[0] = 51_867),
        ("audio context of 750", |s| s.header[1] = 750),
        ("64 wide but the decoder 32", |s| s.header[2] = 64),
        ("3 heads", |s| s.header[3] = 3),
        ("header contains a size of -1", |s| {
            s.header[4] = 0xffff_ffff;
        }),
        ("audio layer count 999", |s| s.header[4] = 999),
        ("text context of 3", |s| s.header[5] = 3),
        ("vocabulary of 51863", |s| s.header[0] = 51_863),
        ("shape [1, 32] instead of [32]", |s| {
            s.tensor(NORM).extents.insert(0, 1);
        }),
        ("version 1", |s| s.header[10] = 1008),
        ("2 by 200 instead of 2 by 201", |s| s.filter_size[1] = 200),
        ("not finite", |s| s.filter_value = f32::NAN),
        ("negative", |s| s.filter_value = -0.5),
        ("50256 entries", |s| s.pieces = 50_256),
        ("51866 entries", |s| s.pieces = 51_866),
        ("decoder.ln.bias is there twice", |s| {
            s.tensors.push(Tensor::new(NORM, TYPE_F32, &[STATE]));
        }),
        ("decoder.ln.bias is missing", |s| {
            s.tensors.retain(|tensor| tensor.name != NORM);
        }),
        ("encoder.blocks.1.mlp.0.bias does not belong", |s| {
            let name = "encoder.blocks.1.mlp.0.bias";
            s.tensors.push(Tensor::new(name, TYPE_F32, &[4 * STATE]));
        }),
        ("shape [8, 4] instead of [32]", |s| {
            s.tensor(NORM).extents = vec![8, 4];
        }),
        ("type 8 (q8_0)", |s| s.tensor(NORM).kind = 8),
        ("only supported for matrices", |s| {
            *s.tensor(NORM) = Tensor::new(NORM, TYPE_Q5_0, &[STATE]);
            // A bad scale would win if the loader read the payload first.
            s.tensor(NORM).data[..2].copy_from_slice(&0x7c00u16.to_le_bytes());
        }),
        ("cannot have shape [3, 2, 32] as Q5_0", |s| {
            s.tensor("encoder.conv1.weight").kind = TYPE_Q5_0;
        }),
        ("cannot have shape [0]", |s| {
            s.tensor(NORM).extents = vec![0];
        }),
        ("5 axes", |s| {
            s.tensor(NORM).extents = vec![STATE, 1, 1, 1, 1];
        }),
        ("string of 300 bytes", |s| {
            s.tensor(NORM).name = "x".repeat(300);
        }),
        ("only some of the tensors", |s| {
            *s.tensor(QUERY) = Tensor::new(QUERY, TYPE_F32, &[STATE, STATE]);
            s.tensor(QUERY).data[..4].copy_from_slice(&f32::NAN.to_le_bytes());
        }),
        ("decoder.ln.bias contains values that are not finite", |s| {
            s.tensor(NORM).data[..4].copy_from_slice(&f32::INFINITY.to_le_bytes());
        }),
        ("query.weight contains values that are not finite", |s| {
            s.tensor(QUERY).data[22..24].copy_from_slice(&0x7c00u16.to_le_bytes());
        }),
    ];
    for (expected, change) in cases {
        let mut sample = Sample::new(TYPE_Q5_0);
        change(&mut sample);
        let what = refusal(&sample.bytes());
        assert!(what.contains(expected), "{expected:?} is not in {what:?}");
    }
}

#[test]
fn each_level_of_a_refusal_says_something_new() {
    let sample = Sample::new(TYPE_F32);
    let mut bytes = sample.bytes();
    let name = b"decoder.ln.bias";
    let at = bytes.windows(name.len()).position(|w| w == name);
    bytes[at.expect("the name")] = 0xff;
    let error = parse(&bytes, AsStored).err().expect("a damaged name");
    let utf8 = String::from_utf8(vec![0xff]).expect_err("not text");
    let expected = [
        "unusable model sample.bin",
        "a tensor with a damaged name",
        &utf8.to_string(),
    ];
    assert_eq!(chain(&error), expected);

    let mut sample = sample;
    sample.filter_value = -0.5;
    let error = parse(&sample.bytes(), AsStored).err().expect("a weight");
    let expected = [
        "unusable model sample.bin",
        "mel filter weight 401 is -0.5, which is negative or not finite",
    ];
    assert_eq!(chain(&error), expected);
}

#[test]
fn a_silent_bank_cannot_represent_audio() {
    let sample = Sample::new(TYPE_F32);
    let mut bytes = sample.bytes();
    let start = 14 * size_of::<u32>();
    let end = start + sample.filters().len() * size_of::<f32>();
    bytes[start..end].fill(0);
    assert!(refusal(&bytes).contains("active mel bin count 0"));
}

#[test]
fn a_vocabulary_without_every_byte_is_refused_at_load() {
    let sample = Sample::new(TYPE_F32);
    let mut bytes = sample.bytes();
    let first_piece = 15 * size_of::<u32>() + sample.filters().len() * size_of::<f32>();
    bytes[first_piece + size_of::<u32>()] = 1;
    assert!(matches!(
        parse(&bytes, AsStored),
        Err(Error::ModelFile {
            source: crate::ModelError::Vocabulary,
            ..
        })
    ));
}

#[test]
fn validation_retains_the_path_and_reason() {
    use crate::error::MelFilterError;

    let mut sample = Sample::new(TYPE_F32);
    sample.filter_value = -0.5;
    assert!(matches!(
        parse(&sample.bytes(), AsStored),
        Err(Error::ModelFile {
            path,
            source: ModelError::MelFilters(MelFilterError::Weight { weight: -0.5, .. }),
        }) if path == Path::new("sample.bin")
    ));

    sample.filter_value = 0.5;
    sample.header[4] = 999;
    assert!(matches!(
        parse(&sample.bytes(), AsStored),
        Err(Error::ModelFile {
            path,
            source: ModelError::Dimension { field: "audio layer count", value: 999, maximum: 256 },
        }) if path == Path::new("sample.bin")
    ));
}

#[test]
#[cfg(target_pointer_width = "64")]
fn the_norwegian_model_headers_fit_even_with_expanded_weights() {
    for (state, heads, layers, mel_bins, vocab) in [
        (768, 12, 12, 80, 51_865),
        (1024, 16, 24, 80, 51_865),
        (1280, 20, 32, 128, 51_866),
    ] {
        let dims = crate::model::Dims {
            vocab,
            audio_context: 1500,
            audio_layers: layers,
            audio_heads: heads,
            text_context: 448,
            text_layers: layers,
            text_heads: heads,
            state,
            mel_bins,
        };
        dims.validate().expect("valid header");
        super::plan::Plan::new(&dims, super::plan::LIMIT).expect("fits expanded");
    }
}

#[test]
fn budget_is_checked_after_just_the_header() {
    let mut sample = Sample::new(TYPE_Q5_0);
    let bytes = sample.bytes();
    let path = Path::new("sample.bin");
    let mut source = Cursor::new(&bytes);
    let required = match ModelFile::with_limit(&mut source, path, 1024) {
        Err(Error::ModelFile {
            source:
                ModelError::WeightBudget {
                    required,
                    limit: 1024,
                },
            ..
        }) => required,
        _ => panic!("small budget should fail"),
    };
    assert_eq!(source.position(), 48);
    assert!(ModelFile::with_limit(Cursor::new(&bytes), path, required).is_ok());
    assert!(ModelFile::with_limit(Cursor::new(&bytes), path, required - 1).is_err());

    // Every dimension separately is legal.
    sample.header[2] = 4096;
    sample.header[6] = 4096;
    sample.header[4] = 32;
    assert!(matches!(
        ModelFile::open(Cursor::new(sample.bytes()), path),
        Err(Error::ModelFile {
            source: ModelError::WeightBudget { .. },
            ..
        })
    ));
    assert!(matches!(
        super::file::reserved::<f32>(usize::MAX),
        Err(ModelError::Allocation)
    ));
    assert!(matches!(
        super::packing_error(crate::kernels::MatrixError::Allocation),
        ModelError::Allocation
    ));
}

#[test]
fn missing_and_unexpected_records_fail_before_build() {
    let mut sample = Sample::new(TYPE_Q5_0);
    let path = Path::new("bad\npath");
    sample.tensors.pop().expect("one less");
    assert!(matches!(
        ModelFile::open(Cursor::new(sample.bytes()), path),
        Err(Error::ModelFile {
            source: ModelError::MissingTensor(_),
            ..
        })
    ));

    let name = format!("bad\n\u{202e}{}", "\r".repeat(240));
    sample.tensors.insert(0, Tensor::new(&name, TYPE_F32, &[1]));
    let bytes = sample.bytes();
    let at = bytes
        .windows(name.len())
        .position(|w| w == name.as_bytes())
        .expect("name");
    let mut source = Cursor::new(&bytes);
    let error = ModelFile::open(&mut source, path)
        .err()
        .expect("unexpected name");
    assert_eq!(source.position(), (at + name.len()) as u64);
    let messages = chain(&error);
    assert_eq!(messages[0], "unusable model bad\\npath");
    assert!(messages[1].starts_with("tensor bad\\n\\u{202e}"));
    assert!(messages[1].contains("... does not belong"));
    assert!(messages[1].len() < 320);
    assert!(!messages[1].chars().any(char::is_control));
}

#[test]
fn damaged_lengths_allocate_nothing() {
    let sample = Sample::new(TYPE_F32);
    let mut bytes = sample.bytes();
    // The length of the first piece, after 14 numbers, the filters and the vocabulary size.
    let at = 4 * (14 + BINS * 201 + 1);
    assert_eq!(bytes[at..at + 4], 1u32.to_le_bytes());
    bytes[at..at + 4].copy_from_slice(&i32::MAX.to_le_bytes());
    assert!(refusal(&bytes).contains("string of 2147483647 bytes"));
}

#[test]
fn a_file_that_cannot_be_read_is_not_a_bad_model() {
    let directory = Path::new(env!("CARGO_MANIFEST_DIR"));
    for path in [directory.to_owned(), directory.join("no such file")] {
        let result = load(&path, &compute(), AsStored, AsStored);
        assert!(matches!(result, Err(Error::Io { path: named, .. }) if named == path));
    }
    // A real file is opened and read, and only then found to be no model.
    let path = directory.join("Cargo.toml");
    let result = load(&path, &compute(), AsStored, AsStored);
    assert!(matches!(result, Err(Error::ModelFile { .. })));
}

/// The one place in this crate that says where the installed models are.
#[allow(clippy::disallowed_methods)] // The engine reads no other settings from the environment.
fn installed_model(name: &str) -> std::path::PathBuf {
    let path = std::env::var_os("ROST_TEST_STT_MODEL_DIR")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/stt"),
            std::path::PathBuf::from,
        )
        .join(name);
    assert!(
        path.is_file(),
        "missing {path:?}, set ROST_TEST_STT_MODEL_DIR"
    );
    path
}

/// Expected bit patterns come from a separate reader of the original GGML files.
fn check_norwegian_model(
    size: &str,
    tokens: usize,
    width: usize,
    layers: usize,
    bins: usize,
    expected: [u32; 12],
) {
    let path = installed_model(&format!("nb-whisper-{size}-q5_0.bin"));
    let Model {
        vocab,
        network,
        mel_filters,
    } = load(&path, &compute(), AsStored, AsStored).expect("a good file");
    let dims = network.layout().dims();
    let Network {
        encoder, decoder, ..
    } = &network;
    // OpenAI's tokens for these, from its ranks.
    let names = " Horpestad, Pollestad, Vigrestad, Undheim, Nærbø, Jæren.";
    let mixed = "Det er'ke 12 kr  i  hjørnet\n";
    assert_eq!(
        vocab.encode(names),
        [
            10691, 79, 377, 345, 11, 31304, 377, 345, 11, 691, 328, 4149, 345, 11, 2719, 18673, 11,
            426, 32011, 65, 6715, 11, 508, 7303, 1095, 13
        ]
    );
    assert_eq!(
        vocab.encode(mixed),
        [
            41444, 1189, 6, 330, 2272, 15913, 220, 741, 220, 23731, 15499, 7129, 198
        ]
    );
    assert_eq!(
        (dims.vocab, dims.state, dims.mel_bins),
        (tokens, width, bins)
    );
    assert_eq!(
        (encoder.layers.len(), decoder.layers.len()),
        (layers, layers)
    );
    assert_eq!(vocab.find(b" og"), Some(5360));
    assert_eq!(vocab.find(b" ikke"), Some(13_076));
    assert_eq!(vocab.text(&[0, 220, 50_256, 50_257, 50_364]), "! ");

    let at = |matrix: &Matrix, row: usize, col: usize| {
        let mut out = vec![0.0; matrix.cols()];
        matrix.read_row(row, &mut out);
        out[col].to_bits()
    };
    let last = &encoder.layers[layers - 1].attention.query_key_value;
    let cross = &decoder.audio.stacks[0].projection;
    assert_eq!(cross.weight.rows(), layers * 2 * width);
    let offset = 4 * 2 * width;
    let found = [
        mel_filters.weights()[203].to_bits(),
        mel_filters.weights()[mel_filters.weights().len() - 2].to_bits(),
        at(&encoder.conv1.weight, 5, 2 * bins + 7),
        at(&encoder.conv2.weight, 700, width + 301),
        at(&last.weight, width + 3, 50),
        at(&last.weight, 2 * width + 3, 50),
        at(&cross.weight, offset + 2 * width - 1, 13),
        at(&decoder.embedding.weight, tokens - 1, width - 1),
        at(&decoder.embedding.weight, 1000, 20),
        cross.bias.as_deref().expect("a bias")[offset + width + 9].to_bits(),
        encoder.positions[1499 * width + 100].to_bits(),
        decoder.positions[447 * width + 2].to_bits(),
    ];
    assert_eq!(found, expected);
    assert!(last.weight.is_quantized());
    assert!(decoder.embedding.weight.is_quantized());
}

#[test]
#[ignore = "needs models/stt/nb-whisper-small-q5_0.bin, which is not in the repository"]
fn the_norwegian_model_loads_small() {
    check_norwegian_model(
        "small",
        51_865,
        768,
        12,
        80,
        [
            0x3cbb_5d95,
            0x39eb_476a,
            0x3ac9_a000,
            0xbc88_4000,
            0x3b67_8000,
            0x3d86_5e00,
            0x3c77_d000,
            0x3c37_2000,
            0x3c58_0000,
            0x3dac_4000,
            0xbe6c_4000,
            0x3b1f_0000,
        ],
    );
}

#[test]
#[ignore = "needs models/stt/nb-whisper-medium-q5_0.bin, which is not in the repository"]
fn the_norwegian_model_loads_medium() {
    check_norwegian_model(
        "medium",
        51_865,
        1024,
        24,
        80,
        [
            0x3cbb_5d95,
            0x39eb_476a,
            0xbd43_8000,
            0xbc7b_8000,
            0xbcc4_4000,
            0x3ba5_6000,
            0x3c3d_7800,
            0x3b92_2000,
            0x3b74_5000,
            0xbaca_a000,
            0x3f51_0000,
            0xbb29_e000,
        ],
    );
}

#[test]
#[ignore = "needs models/stt/nb-whisper-large-q5_0.bin, which is not in the repository"]
fn the_norwegian_model_loads_large() {
    check_norwegian_model(
        "large",
        51_866,
        1280,
        32,
        128,
        [
            0,
            0x3a92_0d0a,
            0x3bf9_0000,
            0x3b65_0000,
            0xbc80_0000,
            0xbca6_8000,
            0x3b44_0000,
            0xbd15_8000,
            0xbca4_8000,
            0xbb54_0000,
            0x3ea6_0000,
            0xbc17_0000,
        ],
    );
}

#[cfg(feature = "bench")]
#[test]
fn encoder_and_audio_projection_match_permanent_weights() {
    use crate::bench::EncoderPanel;
    use crate::encoder::{AudioStorage, Storage, encode};
    use crate::kernels::{CacheFormat, Isa, tests::compute as team};
    use crate::mel::Mel;
    use crate::{Cancel, Frames, KernelLevel};
    let Ok(isa) = Isa::new(KernelLevel::Avx) else {
        return;
    };
    let bytes = sample_model();
    let mel = Mel::new(
        BINS,
        Frames::new(193),
        -1.0,
        crate::stimulus::noise(193 * BINS, 23),
    );
    let run = |tile, bands, threads| {
        let mut compute = team(isa, threads);
        compute.experiment.encoder = tile;
        compute.experiment.bands = bands;
        let model = read(
            Cursor::new(&bytes),
            Path::new("sample"),
            &compute,
            AsStored,
            AsStored,
        )
        .expect("model");
        let network = &model.network;
        assert!(network.decoder.embedding.weight.is_quantized());
        assert!(
            network.decoder.layers[0]
                .feed_forward
                .expand
                .weight
                .is_quantized()
        );
        let compact = tile != EncoderPanel::Permanent;
        assert_eq!(
            network.encoder.layers[0]
                .feed_forward
                .expand
                .weight
                .is_quantized(),
            compact
        );
        assert_eq!(
            network.decoder.audio.stacks[0]
                .projection
                .weight
                .is_quantized(),
            compact
        );
        let mut storage = Storage::default();
        let cancel = Cancel::never();
        let encoded = encode(
            network,
            &compute,
            mel.after(Frames::ZERO),
            103usize.try_into().expect("context"),
            &mut storage,
            None,
            cancel,
        )
        .expect("encoded");
        let mut audio = AudioStorage::default();
        let projected = encoded
            .project(CacheFormat::F32, &mut audio, cancel)
            .expect("projected");
        projected.layer(0).bits()
    };
    let expected = run(EncoderPanel::Permanent, None, 1);
    for (tile, bands) in [
        (EncoderPanel::Scratch16, Some(1)),
        (EncoderPanel::Scratch8, Some(2)),
        (EncoderPanel::Scratch4x16, Some(3)),
        (EncoderPanel::Scratch8x8, None),
    ] {
        assert_eq!(run(tile, bands, 6), expected);
    }
}
