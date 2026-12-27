use super::Engine;
use super::pass::Workspace;
use crate::mel::log_mel;
use crate::{BeamWidth, Cancel, ContextLength, Frames, Result};

/// A transcription up to its first token, by the engine's own code: the spectrogram of the whole
/// clip, the encoder over the first window, and a decoder made ready with the audio's keys and
/// values in every layer.
///
/// Like the transcriptions of an engine, each run computes in the buffers of the one before.
pub struct FirstWindow<'a> {
    engine: &'a Engine,
    length: ContextLength,
    beam: BeamWidth,
    workspace: Workspace,
}

impl<'a> FirstWindow<'a> {
    /// For windows of `length`, and a decoder ready for `beam` texts.
    pub fn new(engine: &'a Engine, length: ContextLength, beam: BeamWidth) -> Self {
        Self {
            engine,
            length,
            beam,
            workspace: Workspace::default(),
        }
    }

    /// Calls `mel_ready` once the spectrogram is there. A clip too short to transcribe is encoded
    /// all the same.
    pub fn run(&mut self, samples: &[f32], mel_ready: impl FnOnce()) -> Result<()> {
        let Engine { model, compute, .. } = self.engine;
        let Workspace { audio, decoder, .. } = &mut self.workspace;
        let cancel = Cancel::never();
        let mel = log_mel(&model.mel_filters, compute, samples, cancel)?;
        mel_ready();
        let mel = mel.after(Frames::ZERO);
        let capacity = self.beam.get().into();
        self.engine
            .stream(decoder, audio, (mel, self.length), None, capacity, cancel)?;
        Ok(())
    }
}

pub struct PromptTiming {
    pub positions: usize,
    pub rows: usize,
    pub times: Vec<std::time::Duration>,
    pub logits: Vec<f32>,
}

/// Project seed 21 once per context, before the clock. Each prompt
/// discards the previous text and asks only about its last token.
/// None means the model cannot accommodate the fixed benchmark shapes.
pub fn prefill(engine: &Engine, passes: std::num::NonZeroU32) -> Result<Option<Vec<PromptTiming>>> {
    use crate::decoder::{Decoder, Storage};
    use crate::encoder::Encoded;
    use crate::token_model::{Feed, Selection, TokenModel, Want};
    let network = &engine.model.network;
    let dims = network.layout().dims();
    if dims.text_context < 192 || dims.vocab < 192 || dims.audio_context < 1372 {
        return Ok(None);
    }
    let mut timings = Vec::new();
    let cancel = Cancel::never();
    for positions in [300, 1372] {
        let audio = crate::stimulus::noise(positions * dims.state, 21);
        let window = Encoded::of_rows(network, &engine.compute, &audio);
        let mut storage = Storage::default();
        let mut decoder = Decoder::new(&window, &mut storage, 1, engine.audio_cache, cancel)?;
        for rows in [36, 37, 97, 192] {
            let tokens: Vec<u32> = (0..).take(rows).collect();
            let want = [Want {
                position: rows - 1,
                selection: Selection::Raw,
            }];
            let mut timing = PromptTiming {
                positions,
                rows,
                times: Vec::new(),
                logits: Vec::new(),
            };
            for pass in 0..passes.get() {
                let (result, time) = crate::bench::timed(|| {
                    decoder.run(
                        Feed::Prompt {
                            tokens: &tokens,
                            want: &want,
                        },
                        cancel,
                    )
                });
                result?;
                timing.times.push(time);
                let scores = decoder.answer(0).raw();
                if pass == 0 {
                    timing.logits.extend_from_slice(scores);
                } else {
                    assert!(
                        timing
                            .logits
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(scores.iter().map(|x| x.to_bits())),
                        "prompt logits changed"
                    );
                }
            }
            timings.push(timing);
        }
    }
    Ok(Some(timings))
}

pub struct MelTiming {
    pub samples: usize,
    pub repeated: bool,
    pub request: std::time::Duration,
    pub copy: std::time::Duration,
    pub reused: usize,
    pub computed: usize,
    pub bins: usize,
    pub copy_read: usize,
    pub copy_written: usize,
}

/// Grow by one second and repeat each prefix once. Time only section
/// and copy_to, excluding sample append and destination allocation.
/// Counts are logical f32 matrix bytes, excluding FFT scratch and metadata.
pub fn spectrogram(
    engine: &Engine,
    samples: &[f32],
    length: ContextLength,
) -> Result<Vec<MelTiming>> {
    use crate::mel::Spectrogram;
    let mut clip = Spectrogram::default();
    let mut timings = Vec::new();
    let filters = &engine.model.mel_filters;
    let bins = filters.bins();
    let mut input = vec![0.0; length.frames().get() * bins];
    for chunk in samples.chunks(crate::SAMPLE_RATE) {
        clip.append(chunk);
        let end = clip.samples().len();
        for repeated in [false, true] {
            let (section, request) = crate::bench::timed(|| {
                clip.section(0..end, filters, &engine.compute, Cancel::never())
            });
            let section = section?;
            let mel = section.mel.after(Frames::ZERO);
            let ((), copy) = crate::bench::timed(|| mel.copy_to(&mut input));
            std::hint::black_box(&input);
            let stored = section.mel.stored_frames().get() * bins;
            timings.push(MelTiming {
                samples: end,
                repeated,
                request,
                copy,
                reused: section.work.reused_frames,
                computed: section.work.computed_frames,
                bins,
                copy_read: stored.min(input.len()) * size_of::<f32>(),
                copy_written: std::mem::size_of_val(input.as_slice()),
            });
        }
    }
    Ok(timings)
}
