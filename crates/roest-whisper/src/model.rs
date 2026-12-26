//! The shape of a Whisper model and its weights, independent of any file format.
//!
//! Vectors and activations are dense and row-major, one row per mel frame, audio position or token.

use crate::error::ModelError;
use crate::kernels::{BlockShape, CacheShape, LayerNorm, Linear, RowLayout};
use crate::mel::MelFilters;
use crate::vocab::{SpecialTokens, Vocab};
use crate::{ContextLength, FRAMES_PER_POSITION, WINDOW_POSITIONS};

/// Mel frames that each convolution sees at once.
pub const CONV_KERNEL: usize = 3;
pub const CONV_PAD: usize = CONV_KERNEL / 2;
const _: () = {
    assert!(CONV_KERNEL == 2 * CONV_PAD + 1);
    assert!(FRAMES_PER_POSITION == 2);
};

pub(crate) const fn hidden_width(state: usize) -> usize {
    4 * state
}

/// Only a validated header can supply the dimensions of a model.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Layout(Dims);

impl Layout {
    pub(crate) fn dims(&self) -> &Dims {
        &self.0
    }

    pub(crate) fn block(&self, count: usize) -> BlockShape {
        BlockShape::new(count, self.0.state)
    }

    pub(crate) fn convolutions(&self, length: ContextLength) -> [RowLayout; 2] {
        let rows = |count, width, step| RowLayout {
            count,
            width: CONV_KERNEL * width,
            stride: step * width,
        };
        [
            rows(length.frames().get(), self.0.mel_bins, 1),
            rows(length.positions().get(), self.0.state, FRAMES_PER_POSITION),
        ]
    }

    pub(crate) fn window_cache(&self) -> CacheShape {
        CacheShape {
            heads: self.0.audio_heads,
            state: self.0.state,
            capacity: self.0.audio_context,
        }
    }

    pub(crate) fn text_cache(&self) -> CacheShape {
        CacheShape {
            heads: self.0.text_heads,
            state: self.0.state,
            capacity: self.0.text_context,
        }
    }

    /// Cross-attention uses the decoder's heads over the encoder's positions.
    pub(crate) fn audio_cache(&self) -> CacheShape {
        CacheShape {
            capacity: self.0.audio_context,
            ..self.text_cache()
        }
    }

    // Reference models deliberately have tiny vocabularies and contexts.
    #[cfg(test)]
    pub(crate) fn synthetic(dims: Dims) -> Self {
        assert!(dims.state > 0 && dims.state.is_multiple_of(dims.audio_heads));
        assert!(dims.state.is_multiple_of(dims.text_heads));
        Self(dims)
    }
}

/// The sizes of a model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    /// Tokens, special ones and timestamps included.
    pub vocab: usize,
    /// Encoder positions of a full 30 s window.
    pub audio_context: usize,
    pub audio_layers: usize,
    pub audio_heads: usize,
    /// Decoder positions, prompt included.
    pub text_context: usize,
    pub text_layers: usize,
    pub text_heads: usize,
    /// Width of the activations, the same in the encoder and the decoder.
    pub state: usize,
    pub mel_bins: usize,
}

impl Dims {
    /// Width of the hidden layer in each feed-forward block.
    pub fn hidden(&self) -> usize {
        hidden_width(self.state)
    }

    /// Refuses sizes no Whisper model has, so that the rest of the engine can rely on them.
    #[allow(clippy::unwrap_in_result)] // The timestamp suffix follows from the supported vocabularies.
    pub fn validate(&self) -> Result<(Layout, SpecialTokens), ModelError> {
        let special = SpecialTokens::for_vocab_size(self.vocab)?;
        // Live piece sizing assumes a full window with both endpoint timestamps.
        let full = WINDOW_POSITIONS.get();
        debug_assert_eq!(self.vocab - special.timestamp_begin as usize, full + 1);
        if self.audio_context != full {
            return Err(ModelError::AudioContext {
                found: self.audio_context,
                expected: full,
            });
        }
        // The final prompt position can still score one token.
        let prompt = special.prefix_len();
        if self.text_context < prompt {
            return Err(ModelError::TextContext {
                available: self.text_context,
                prompt,
            });
        }
        let limits = [
            ("audio layer count", self.audio_layers, 256),
            ("audio head count", self.audio_heads, 256),
            ("text context", self.text_context, 1 << 16),
            ("text layer count", self.text_layers, 256),
            ("text head count", self.text_heads, 256),
            ("state width", self.state, 1 << 14),
            ("mel bin count", self.mel_bins, 1024),
        ];
        for (what, value, limit) in limits {
            if !(1..=limit).contains(&value) {
                return Err(ModelError::Dimension {
                    field: what,
                    value,
                    maximum: limit,
                });
            }
        }
        for heads in [self.audio_heads, self.text_heads] {
            if !self.state.is_multiple_of(heads) {
                return Err(ModelError::HeadWidth {
                    state: self.state,
                    heads,
                });
            }
        }
        Ok((Layout(*self), special))
    }
}

/// A loaded model file, with its matrices packed for the kernels.
pub struct Model {
    pub(crate) mel_filters: MelFilters,
    pub(crate) vocab: Vocab,
    pub(crate) network: Network,
}

/// Both halves of one model, with the sizes they share.
///
/// The rows of an encoder mean something only to the decoder it was trained with, and another one of
/// the same width would read them without complaint. So nothing takes one half alone together with
/// audio: an encoded window refers to the network that made it, and its decoder comes from there.
pub struct Network {
    /// Private, so that a network comes from [`Self::new`], with both halves at once.
    layout: Layout,
    pub encoder: EncoderWeights,
    pub decoder: DecoderWeights,
}

impl Network {
    /// The two halves have to come from one model, with the sizes in `layout`.
    pub(crate) fn new(layout: Layout, encoder: EncoderWeights, decoder: DecoderWeights) -> Self {
        Self {
            layout,
            encoder,
            decoder,
        }
    }

    pub(crate) fn layout(&self) -> &Layout {
        &self.layout
    }

    #[cfg(test)]
    pub(crate) fn change_dims(&mut self, change: impl FnOnce(&mut Dims)) {
        let mut dims = *self.layout.dims();
        change(&mut dims);
        self.layout = Layout::synthetic(dims);
    }
}

pub struct EncoderWeights {
    /// `[state][CONV_KERNEL * mel_bins]`, moving one frame at a time.
    pub conv1: Linear,
    /// `[state][CONV_KERNEL * state]`, moving two frames at a time.
    ///
    /// Both convolutions are kept as matrices whose input is [`CONV_KERNEL`] consecutive frames,
    /// oldest first, each frame complete. A frame-major input then needs no rearranging: every
    /// output row is the product with one window of it, and neighbouring windows overlap, which
    /// the row stride of [`crate::kernels::Rows`] expresses. Files store `[out][in][kernel]`, so a
    /// loader swaps the last two axes.
    pub conv2: Linear,
    /// `[audio_context][state]`
    pub positions: Vec<f32>,
    pub layers: Vec<EncoderLayer>,
}

pub struct EncoderLayer {
    pub attention_norm: LayerNorm,
    pub attention: SelfAttention,
    pub feed_forward_norm: LayerNorm,
    pub feed_forward: FeedForward,
}

/// The final encoder operation. The cache format and destination are
/// supplied when a decoder takes a window. The projection weights obey
/// the decoder weight option, as do the other cross-attention weights.
pub struct AudioProjection {
    pub norm: LayerNorm,
    /// Normally one matrix `[layers * 2 * state][state]`, K then V per
    /// layer, with zero key biases. A switch between q5_0 and floating-point
    /// tensors starts a new stack. Layers of f16 and f32 share one.
    pub stacks: Vec<AudioStack>,
}

/// A contiguous group of decoder layers sharing one weight format.
pub struct AudioStack {
    pub layers: usize,
    pub projection: Linear,
}

pub struct DecoderWeights {
    pub audio: AudioProjection,
    /// `[vocab][state]`, without bias. Reading a row embeds a token; the product with a row of
    /// activations gives the logits.
    pub embedding: Linear,
    /// `[text_context][state]`
    pub positions: Vec<f32>,
    pub layers: Vec<DecoderLayer>,
    pub norm: LayerNorm,
}

pub struct DecoderLayer {
    pub self_attention_norm: LayerNorm,
    pub self_attention: SelfAttention,
    pub cross_attention_norm: LayerNorm,
    pub cross_attention: CrossAttention,
    pub feed_forward_norm: LayerNorm,
    pub feed_forward: FeedForward,
}

/// Attention where queries, keys and values come from the same rows, so one matrix makes all three
/// and the activations are prepared only once.
pub struct SelfAttention {
    /// `[3 * state][state]`: the rows of the query, key and value matrices in that order. Whisper's
    /// key projection has no bias, so that part of the bias is zero.
    pub query_key_value: Linear,
    /// `[state][state]`
    pub out: Linear,
}

/// Attention from the text to the encoded audio.
pub struct CrossAttention {
    /// `[state][state]`, applied to the text.
    pub query: Linear,
    /// `[state][state]`
    pub out: Linear,
}

/// Two products with a GELU between them.
pub struct FeedForward {
    /// `[4 * state][state]`
    pub expand: Linear,
    /// `[state][4 * state]`
    pub contract: Linear,
}

#[cfg(test)]
mod tests {
    use super::*;

    const SMALL: Dims = Dims {
        vocab: 51_865,
        audio_context: 1500,
        audio_layers: 12,
        audio_heads: 12,
        text_context: 448,
        text_layers: 12,
        text_heads: 12,
        state: 768,
        mel_bins: 80,
    };

    #[test]
    fn the_two_sides_can_have_different_head_widths() {
        let (layout, _) = Dims {
            text_heads: 8,
            ..SMALL
        }
        .validate()
        .expect("valid");
        let window = layout.window_cache();
        let text = layout.text_cache();
        let audio = layout.audio_cache();
        assert_eq!((window.heads, window.capacity), (12, 1500));
        assert_eq!((text.heads, text.capacity), (8, 448));
        assert_eq!((audio.heads, audio.capacity), (8, 1500));
        let [first, second] = layout.convolutions(7usize.try_into().expect("short context"));
        assert_eq!((first.count, first.width, first.stride), (14, 240, 80));
        assert_eq!((second.count, second.width, second.stride), (7, 2304, 1536));
        assert_eq!(layout.block(7).hidden, 3072);
    }

    #[test]
    fn only_possible_sizes_pass() {
        assert!(SMALL.validate().is_ok());
        assert_eq!(SMALL.hidden(), 3072);
        let no_layers = Dims {
            text_layers: 0,
            ..SMALL
        };
        let odd_heads = Dims {
            audio_heads: 7,
            ..SMALL
        };
        let huge = Dims {
            vocab: usize::MAX,
            ..SMALL
        };
        assert!(matches!(
            huge.validate(),
            Err(ModelError::VocabularySize { .. })
        ));
        for vocab in 51_864..=51_866 {
            let prompt = SpecialTokens::for_vocab_size(vocab)
                .expect("supported")
                .prefix_len();
            let mut dims = Dims {
                vocab,
                text_context: prompt,
                ..SMALL
            };
            assert!(dims.validate().is_ok());
            dims.text_context -= 1;
            assert!(matches!(
                dims.validate(),
                Err(ModelError::TextContext { .. })
            ));
        }
        for audio_context in [1499, 1501] {
            let dims = Dims {
                audio_context,
                ..SMALL
            };
            assert!(matches!(
                dims.validate(),
                Err(ModelError::AudioContext { .. })
            ));
        }
        for dims in [no_layers, odd_heads] {
            assert!(matches!(
                dims.validate(),
                Err(ModelError::Dimension { .. } | ModelError::HeadWidth { .. })
            ));
        }
    }
}
