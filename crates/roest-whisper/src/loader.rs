//! Reads a legacy GGML Whisper file (magic `ggml`, not GGUF) into a [`Model`].
//!
//! Everything about the file format stays in here: type numbers, tensor names, axis order. What
//! comes out is checked, so the rest of the engine never meets a wrong size.
//!
//! The file is read in two passes. [`plan`] derives the required tensors and weight budget from
//! the header. [`file`] checks the records against it before the engine starts any workers.
//! The functions here then build the model in its own order, taking one tensor
//! after another by name. Every tensor must be there once, and none may be left over.
//! Header validation requires nonzero layer counts and heads that divide the state width.
//! The loader matches the filters and first convolution to the same mel bin count and
//! builds the audio projection from exactly one key and value matrix per decoder layer.

mod file;
mod plan;
#[cfg(test)]
pub(crate) mod tests;

use std::fs::File;
use std::io::{BufReader, Read, Seek};
use std::path::Path;

use crate::error::{Error, ModelError, Result};
use crate::kernels::{
    Compute, LayerNorm, Linear, Matrix, MatrixError, Projection, Q5_0_BLOCK, Q5_0_BLOCK_BYTES,
    dequantize,
};
use crate::model::{
    AudioProjection, AudioStack, CONV_KERNEL, CrossAttention, DecoderLayer, DecoderWeights, Dims,
    EncoderLayer, EncoderWeights, FeedForward, Model, Network, SelfAttention,
};

pub(crate) use file::ModelFile;
use file::{floats, reserved};

/// The form the weight matrices are kept in. Which one is faster depends on the CPU, and can differ
/// between encoder and decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightFormat {
    /// As in the file, with half-precision floats widened to `f32`.
    #[default]
    AsStored,
    /// Everything expanded to `f32`. [`Engine::load`](crate::Engine::load) first checks which
    /// stored formats may go together, so this does not make a refused mix of them load.
    F32,
}

/// Loads the model at `path`, with its matrices packed for `compute`, without the rest of
/// [`Engine::load`](crate::Engine::load).
///
/// Tensors can be `f32` or `f16`, and matrices other than the convolutions also q5_0. Matrices that
/// the model stacks into one must be all q5_0 or all floats.
///
/// A damaged, truncated or unsupported file is an [`crate::Error::ModelFile`] that says what is wrong.
#[cfg(test)]
fn load(
    path: &Path,
    compute: &Compute,
    encoder_weights: WeightFormat,
    decoder_weights: WeightFormat,
) -> Result<Model> {
    build(open(path)?, compute, encoder_weights, decoder_weights)
}

/// Opens the file at `path`, reads what comes before the weights and finds each tensor. That needs
/// no [`Compute`], so the engine starts no threads for a file that is not there or not a model.
pub(crate) fn open(path: &Path) -> Result<ModelFile<'_, BufReader<File>>> {
    let file = regular_file(path).map_err(|source| Error::Io {
        operation: "open".to_owned(),
        path: path.to_owned(),
        source,
    })?;
    ModelFile::open(BufReader::new(file), path)
}

// A seek would reject a pipe too late. Opening it can wait for a writer.
fn regular_file(path: &Path) -> std::io::Result<File> {
    let check = |meta: std::fs::Metadata| {
        if meta.is_file() {
            Ok(())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "expected a regular file",
            ))
        }
    };
    check(path.metadata()?)?;
    let mut options = File::options();
    options.read(true);
    #[cfg(all(
        target_os = "linux",
        any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "x86")
    ))]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(0o4000); // O_NONBLOCK in case the path changed.
    }
    let file = options.open(path)?;
    check(file.metadata()?)?;
    Ok(file)
}

/// Loads a model from `input`. `path` is only for error messages.
#[cfg(test)]
fn read(
    input: impl Read + Seek,
    path: &Path,
    compute: &Compute,
    encoder_weights: WeightFormat,
    decoder_weights: WeightFormat,
) -> Result<Model> {
    let file = ModelFile::open(input, path)?;
    build(file, compute, encoder_weights, decoder_weights)
}

/// Reads the weights of `file` and packs its matrices for `compute`.
pub(crate) fn build(
    mut file: ModelFile<'_, impl Read + Seek>,
    compute: &Compute,
    encoder_weights: WeightFormat,
    decoder_weights: WeightFormat,
) -> Result<Model> {
    let layout = file.layout;
    let encoder = Weights {
        file: &mut file,
        compute,
        format: encoder_weights,
        #[cfg(feature = "bench")]
        token: false,
    }
    .encoder(layout.dims())?;
    let decoder = Weights {
        file: &mut file,
        compute,
        format: decoder_weights,
        #[cfg(feature = "bench")]
        token: true,
    }
    .decoder(layout.dims())?;
    let (mel_filters, vocab) = file.finish()?;
    Ok(Model {
        mel_filters,
        vocab,
        network: Network::new(layout, encoder, decoder),
    })
}

impl Projection {
    fn name(self, block: &str) -> String {
        let role = match self {
            Self::Query => "query",
            Self::Key => "key",
            Self::Value => "value",
        };
        format!("{block}.{role}")
    }
}

/// Builds the parts of a model from the tensors of a file.
struct Weights<'a, 'p, R> {
    file: &'a mut ModelFile<'p, R>,
    compute: &'a Compute,
    format: WeightFormat,
    #[cfg(feature = "bench")]
    token: bool,
}

impl<R: Read + Seek> Weights<'_, '_, R> {
    fn encoder(mut self, dims: &Dims) -> Result<EncoderWeights> {
        let state = dims.state;
        Ok(EncoderWeights {
            conv1: self.convolution("encoder.conv1", state, dims.mel_bins)?,
            conv2: self.convolution("encoder.conv2", state, state)?,
            positions: self.floats("encoder.positional_embedding", &[state, dims.audio_context])?,
            layers: (0..dims.audio_layers)
                .map(|i| self.encoder_layer(&format!("encoder.blocks.{i}"), dims))
                .collect::<Result<_>>()?,
        })
    }

    fn encoder_layer(&mut self, name: &str, dims: &Dims) -> Result<EncoderLayer> {
        Ok(EncoderLayer {
            attention_norm: self.layer_norm(&format!("{name}.attn_ln"), dims.state)?,
            attention: self.self_attention(&format!("{name}.attn"), dims.state)?,
            feed_forward_norm: self.layer_norm(&format!("{name}.mlp_ln"), dims.state)?,
            feed_forward: self.feed_forward(&format!("{name}.mlp"), dims)?,
        })
    }

    fn decoder(mut self, dims: &Dims) -> Result<DecoderWeights> {
        let state = dims.state;
        let embedding = self.matrix(&["decoder.token_embedding.weight"], dims.vocab, state)?;
        #[cfg(feature = "bench")]
        {
            self.token = false;
        }
        let audio = self.audio(dims)?;
        #[cfg(feature = "bench")]
        {
            self.token = true;
        }
        Ok(DecoderWeights {
            audio,
            embedding: Linear {
                weight: embedding,
                bias: None,
            },
            positions: self.floats("decoder.positional_embedding", &[state, dims.text_context])?,
            layers: (0..dims.text_layers)
                .map(|i| self.decoder_layer(&format!("decoder.blocks.{i}"), dims))
                .collect::<Result<_>>()?,
            norm: self.layer_norm("decoder.ln", state)?,
        })
    }

    fn audio(&mut self, dims: &Dims) -> Result<AudioProjection> {
        let state = dims.state;
        let mut stacks = Vec::new();
        let names: Vec<_> = (0..dims.text_layers)
            .map(|i| format!("decoder.blocks.{i}.cross_attn"))
            .collect();
        // The plan checked each pair. Adjacent pairs may differ in format.
        let kinds: Vec<_> = names
            .iter()
            .map(|name| {
                self.file
                    .quantized(&format!("{}.weight", Projection::Key.name(name)))
            })
            .collect();
        let mut first = 0;
        for group in kinds.chunk_by(|a, b| a == b) {
            let end = first + group.len();
            let parts = names[first..end]
                .iter()
                .flat_map(|name| Projection::KV.map(|role| (role.name(name), role)));
            stacks.push(AudioStack {
                layers: group.len(),
                projection: self.projections(parts, state)?,
            });
            first = end;
        }
        Ok(AudioProjection {
            norm: self.layer_norm("encoder.ln_post", state)?,
            stacks,
        })
    }

    fn decoder_layer(&mut self, name: &str, dims: &Dims) -> Result<DecoderLayer> {
        let state = dims.state;
        let cross = format!("{name}.cross_attn");
        Ok(DecoderLayer {
            self_attention_norm: self.layer_norm(&format!("{name}.attn_ln"), state)?,
            self_attention: self.self_attention(&format!("{name}.attn"), state)?,
            cross_attention_norm: self.layer_norm(&format!("{name}.cross_attn_ln"), state)?,
            cross_attention: CrossAttention {
                query: self.linear(&Projection::Query.name(&cross), state, state)?,
                out: self.linear(&format!("{cross}.out"), state, state)?,
            },
            feed_forward_norm: self.layer_norm(&format!("{name}.mlp_ln"), state)?,
            feed_forward: self.feed_forward(&format!("{name}.mlp"), dims)?,
        })
    }

    fn self_attention(&mut self, name: &str, state: usize) -> Result<SelfAttention> {
        Ok(SelfAttention {
            query_key_value: self
                .projections(Projection::QKV.map(|role| (role.name(name), role)), state)?,
            out: self.linear(&format!("{name}.out"), state, state)?,
        })
    }

    fn feed_forward(&mut self, name: &str, dims: &Dims) -> Result<FeedForward> {
        Ok(FeedForward {
            expand: self.linear(&format!("{name}.0"), dims.hidden(), dims.state)?,
            contract: self.linear(&format!("{name}.2"), dims.state, dims.hidden())?,
        })
    }

    fn layer_norm(&mut self, name: &str, state: usize) -> Result<LayerNorm> {
        Ok(LayerNorm {
            gain: self.floats(&format!("{name}.weight"), &[state])?,
            bias: self.floats(&format!("{name}.bias"), &[state])?,
        })
    }

    fn linear(&mut self, name: &str, rows: usize, cols: usize) -> Result<Linear> {
        Ok(Linear {
            weight: self.matrix(&[&format!("{name}.weight")], rows, cols)?,
            bias: Some(self.floats(&format!("{name}.bias"), &[rows])?),
        })
    }

    /// The projections `parts` of an attention block, stacked. The key has no bias in the file.
    /// The layout follows wavo, see `THIRD-PARTY-NOTICES.md`.
    fn projections(
        &mut self,
        parts: impl IntoIterator<Item = (String, Projection)>,
        state: usize,
    ) -> Result<Linear> {
        let mut names = Vec::new();
        let mut bias = Vec::new();
        for (name, role) in parts {
            bias.try_reserve(state)
                .map_err(|_| self.file.invalid(ModelError::Allocation))?;
            names.push(format!("{name}.weight"));
            if role.has_bias() {
                bias.extend(self.floats(&format!("{name}.bias"), &[state])?);
            } else {
                bias.resize(bias.len() + state, 0.0);
            }
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let weight = self.matrix(&names, state, state)?;
        Ok(Linear {
            weight,
            bias: Some(bias),
        })
    }

    /// The tensors `names`, each `[rows][cols]`, stacked in that order.
    fn matrix(&mut self, names: &[&str], rows: usize, cols: usize) -> Result<Matrix> {
        let quantized = self.file.quantized(names[0]);
        let shape = [cols, rows];
        let rows = rows * names.len();
        let count = rows * cols;
        // Read one record at a time alongside the assembled stack.
        if quantized {
            let mut blocks = reserved(count / Q5_0_BLOCK * Q5_0_BLOCK_BYTES)
                .map_err(|source| self.file.invalid(source))?;
            for name in names {
                let (_, bytes) = self.file.take(name, &shape)?;
                blocks.extend_from_slice(&bytes);
            }
            return match self.format {
                #[cfg(feature = "bench")]
                WeightFormat::AsStored if self.token => {
                    self.compute.token_matrix(rows, cols, &blocks)
                }
                #[cfg(feature = "bench")]
                WeightFormat::AsStored => self.compute.audio_matrix(rows, cols, &blocks),
                #[cfg(not(feature = "bench"))]
                WeightFormat::AsStored => self.compute.matrix_q5_0(rows, cols, &blocks),
                WeightFormat::F32 => {
                    let mut weights =
                        reserved(count).map_err(|source| self.file.invalid(source))?;
                    weights.resize(count, 0.0);
                    dequantize(&blocks, &mut weights);
                    self.compute.matrix_f32(rows, cols, &weights)
                }
            }
            .map_err(|error| self.file.invalid(packing_error(error)));
        }
        let mut weights = reserved(count).map_err(|source| self.file.invalid(source))?;
        for name in names {
            let (kind, bytes) = self.file.take(name, &shape)?;
            floats(name, kind, &bytes, &mut weights).map_err(|source| self.file.invalid(source))?;
        }
        self.compute
            .matrix_f32(rows, cols, &weights)
            .map_err(|error| self.file.invalid(packing_error(error)))
    }

    /// A convolution from `inputs` to `outputs` channels, as [`EncoderWeights::conv2`] describes.
    fn convolution(&mut self, name: &str, outputs: usize, inputs: usize) -> Result<Linear> {
        let weights = self.floats(&format!("{name}.weight"), &[CONV_KERNEL, inputs, outputs])?;
        let weights = frames_first(&weights, inputs).map_err(|source| self.file.invalid(source))?;
        Ok(Linear {
            weight: self
                .compute
                .matrix_f32(outputs, CONV_KERNEL * inputs, &weights)
                .map_err(|error| self.file.invalid(packing_error(error)))?,
            bias: Some(self.floats(&format!("{name}.bias"), &[1, outputs])?),
        })
    }

    fn floats(&mut self, name: &str, extents: &[usize]) -> Result<Vec<f32>> {
        let (kind, bytes) = self.file.take(name, extents)?;
        let mut values =
            reserved(extents.iter().product()).map_err(|source| self.file.invalid(source))?;
        floats(name, kind, &bytes, &mut values).map_err(|source| self.file.invalid(source))?;
        Ok(values)
    }
}

fn packing_error(error: MatrixError) -> ModelError {
    match error {
        MatrixError::Allocation => ModelError::Allocation,
        MatrixError::Shape { .. }
        | MatrixError::PartialBlock { .. }
        | MatrixError::NonFiniteScale { .. } => unreachable!("validated tensor records: {error}"),
    }
}

/// From `[outputs][inputs][CONV_KERNEL]` to `[outputs][CONV_KERNEL][inputs]`.
fn frames_first(weights: &[f32], inputs: usize) -> Result<Vec<f32>, ModelError> {
    let mut swapped = reserved(weights.len())?;
    for output in weights.chunks_exact(inputs * CONV_KERNEL) {
        for frame in 0..CONV_KERNEL {
            swapped.extend(output.iter().skip(frame).step_by(CONV_KERNEL));
        }
    }
    Ok(swapped)
}
