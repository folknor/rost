use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use crate::cancel::Cancel;
use crate::decoder::{self, Decoder};
use crate::decoding::{self, DecodedWindow, Prepared, Prompt, TOO_SHORT, Window};
use crate::encoder::{EncoderState, encode};
use crate::error::{OptionError, Result};
use crate::frame_time;
use crate::kernels::{Compute, Format, Isa, Level};
use crate::loader;
use crate::mel::{Mel, Spectrogram, log_mel};
use crate::model::Model;
use crate::options::{AudioContext, FALLBACK_BATCH_CAP, TranscribeOptions};
use crate::pool::physical_cores;
use crate::transcript::Transcript;

mod recovery;

/// How to load and run a model. The app uses defaults; rost-bench can override
/// thread count, encoder and decoder weight formats, and audio cache format.
#[derive(Clone, Copy, Debug, Default)]
pub struct EngineOptions {
    /// Select a kernel level for this engine, including score reductions.
    /// Defaults to the best supported level. Loading fails if the CPU lacks
    /// the requested instructions. This does not change the compiler target.
    pub isa: Option<Level>,
    /// Threads that compute, the calling one included. By default one per physical core: a second
    /// thread on a core adds nothing to kernels that keep its arithmetic units busy.
    pub threads: Option<NonZeroUsize>,
    /// Defaults to the stored format on every CPU. Expanding q5_0 also skips
    /// activation quantization and can change the text. Explicit formats are exercised by rost-bench.
    pub encoder_weights: WeightFormat,
    pub decoder_weights: WeightFormat,
    /// Storage for decoder cross-attention keys and values. Defaults to [`Format::F32`].
    pub audio_cache: Format,
}

/// The form the weight matrices are kept in. Which one is faster depends on the CPU, and can differ
/// between encoder and decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WeightFormat {
    /// As in the file, with half-precision floats widened to `f32`.
    #[default]
    AsStored,
    /// Everything expanded to `f32`.
    F32,
}

/// A loaded model, ready to transcribe.
///
/// It can be shared between threads. Transcriptions share nothing but the weights and the thread
/// pool, so one never affects another's text, only its speed.
pub struct Engine {
    identity: Arc<()>,
    model: Model,
    compute: Compute,
    audio_cache: Format,
    /// What finished transcriptions computed in, for the next ones: one for each that ran at the
    /// same time. Allocating and touching hundreds of megabytes of caches anew would otherwise cost
    /// every call, and a dictation is short.
    spare: Mutex<Vec<Workspace>>,
}

/// The buffers of one transcription. They hold no result: each window is encoded and projected into
/// them afresh.
#[derive(Default)]
struct Workspace {
    audio: EncoderState,
    decoder: decoder::Storage,
    right: decoder::Storage,
}

/// Validated options and tokenized prompt for a particular loaded engine.
pub struct PreparedOptions {
    identity: Arc<()>,
    options: TranscribeOptions,
    prompt: Prompt,
}

/// Engine-bound options checked for untimed greedy preview decoding.
pub struct PreparedPreview(PreparedOptions);

impl Engine {
    /// Validate options and tokenize the prompt for repeated transcription.
    pub fn prepare_options(&self, options: TranscribeOptions) -> Result<PreparedOptions> {
        options.validate()?;
        options
            .audio_context
            .positions(0, self.model.dims.audio_context)?;
        let prompt = decoding::prompt(&self.model.vocab, &options, self.model.dims.text_context)?;
        Ok(PreparedOptions {
            identity: Arc::clone(&self.identity),
            options,
            prompt,
        })
    }

    fn checked_options<'a>(&self, prepared: &'a PreparedOptions) -> Result<Prepared<'a>> {
        if !Arc::ptr_eq(&self.identity, &prepared.identity) {
            return Err(crate::Error::Options(OptionError::WrongEngine));
        }
        Ok(Prepared {
            options: &prepared.options,
            prompt: &prepared.prompt,
        })
    }

    /// Transcribes 16 kHz mono audio of any length.
    ///
    /// The clip is worked through in windows. Each starts where the one before says, and encodes the
    /// audio context that [`TranscribeOptions::audio_context`] gives for what is left of the clip.
    /// What is left counts in complete frames of 10 ms, and the minimum window length is set by `TOO_SHORT`:
    /// they give no text, whether they are a whole clip or its end.
    ///
    /// If a timed text ends early with substantial sound left, the engine may try the window
    /// once more in two independent parts. Each uses the configured audio context. This does
    /// not change where the next window starts. Disabling timestamps or setting an
    /// explicit token limit disables this retry. It can also be disabled with
    /// [`TranscribeOptions::recover_missed_speech`].
    ///
    /// Prepare options on this engine with [`Self::prepare_options`].
    pub fn transcribe(
        &self,
        samples: &[f32],
        options: &PreparedOptions,
        cancel: Cancel<'_>,
    ) -> Result<crate::TranscriptionReport> {
        let prepared = self.checked_options(options)?;
        let mel = log_mel(&self.model.mel_filters, &self.compute, samples, cancel)?;
        self.transcribe_mel_in_workspace(&mel, samples, &prepared, None, cancel)
    }

    /// Transcribe a sample range of a growing spectrogram as an independent clip.
    /// The same options, timestamps, recovery and scale apply as in [Self::transcribe]
    /// on exactly those samples. A different filter bank or start resets reuse.
    pub fn transcribe_mel(
        &self,
        spectrogram: &Spectrogram,
        range: std::ops::Range<usize>,
        options: &PreparedOptions,
        cancel: Cancel<'_>,
    ) -> Result<crate::TranscriptionReport> {
        self.section(
            spectrogram,
            range,
            &self.checked_options(options)?,
            None,
            cancel,
        )
    }

    /// Validate options for repeated speculative previews.
    pub fn prepare_preview_options(&self, options: TranscribeOptions) -> Result<PreparedPreview> {
        Self::check_preview(&options)?;
        self.prepare_options(options).map(PreparedPreview)
    }

    /// Tentative text from a growing clip. Only the first window can
    /// use a draft and only its chosen tokens are returned for reuse.
    /// No token is forced, including words already shown to a reader.
    pub fn preview_mel(
        &self,
        spectrogram: &Spectrogram,
        range: std::ops::Range<usize>,
        options: &PreparedPreview,
        draft: &[u32],
        cancel: Cancel<'_>,
    ) -> Result<crate::TranscriptionReport> {
        self.section(
            spectrogram,
            range,
            &self.checked_options(&options.0)?,
            Some(draft),
            cancel,
        )
    }

    pub fn load(path: &Path, options: &EngineOptions) -> Result<Self> {
        let isa = match options.isa {
            Some(level) => {
                Isa::new(level).ok_or(crate::Error::Options(OptionError::UnsupportedIsa(level)))?
            }
            None => Isa::detect(),
        };
        let threads = options.threads.unwrap_or_else(physical_cores);
        let compute = Compute::new(isa, threads)?;
        let model = loader::load(
            path,
            &compute,
            options.encoder_weights,
            options.decoder_weights,
        )?;
        Ok(Self {
            model,
            compute,
            audio_cache: options.audio_cache,
            spare: Mutex::default(),
            identity: Arc::new(()),
        })
    }

    pub fn model(&self) -> &Model {
        &self.model
    }

    pub fn compute(&self) -> &Compute {
        &self.compute
    }

    fn check_preview(options: &TranscribeOptions) -> Result<()> {
        if options.search.width() != 1
            || options.timestamps
            || !options.fallback_temperatures.is_empty()
        {
            return Err(crate::Error::Options(OptionError::Preview {
                width: options.search.width(),
                timestamps: options.timestamps,
                fallback_count: options.fallback_temperatures.len(),
            }));
        }
        Ok(())
    }

    fn section(
        &self,
        spectrogram: &Spectrogram,
        range: std::ops::Range<usize>,
        prepared: &Prepared<'_>,
        draft: Option<&[u32]>,
        cancel: Cancel<'_>,
    ) -> Result<crate::TranscriptionReport> {
        let (mel, reused, samples, cache_bypassed) =
            spectrogram.section(range, &self.model.mel_filters, &self.compute, cancel)?;
        let mut transcript =
            self.transcribe_mel_in_workspace(&mel, samples, prepared, draft, cancel)?;
        transcript.mel_cache_bypassed = cache_bypassed;
        transcript.transcript.work.reused_frames = reused;
        transcript.transcript.work.computed_frames -= reused;
        Ok(transcript)
    }

    fn transcribe_mel_in_workspace(
        &self,
        mel: &Mel,
        samples: &[f32],
        prepared: &Prepared<'_>,
        draft: Option<&[u32]>,
        cancel: Cancel<'_>,
    ) -> Result<crate::TranscriptionReport> {
        // A panic drops the workspace with it, so a half-written one is never used again.
        let spare = || self.spare.lock().unwrap_or_else(PoisonError::into_inner);
        let mut workspace = spare().pop().unwrap_or_default();
        let result = self.transcribe_in(&mut workspace, mel, samples, prepared, draft, cancel);
        spare().push(workspace);
        let mut transcript = result?;
        transcript.transcript.work.computed_frames = mel.stored_frames();
        Ok(transcript)
    }

    fn transcribe_in(
        &self,
        workspace: &mut Workspace,
        mel: &Mel,
        samples: &[f32],
        prepared: &Prepared<'_>,
        draft: Option<&[u32]>,
        cancel: Cancel<'_>,
    ) -> Result<crate::TranscriptionReport> {
        let options = prepared.options;
        let model = &self.model;
        let full = model.dims.audio_context;
        let Workspace {
            audio,
            decoder,
            right,
        } = workspace;
        let pass = Pass {
            engine: self,
            prepared,
            cancel,
        };
        let mut preview_tokens = Vec::new();
        let mut windows = Vec::new();
        let mut transcript = transcribe_windows(
            mel.audio_frames(),
            options.audio_context,
            full,
            |first, window, work| {
                let mut stream = pass.stream(decoder, audio, mel, first, window)?;
                let hints = draft.filter(|_| first == 0);
                let (mut decoded, retries) = decoding::decode_one(
                    &mut stream,
                    &model.vocab,
                    prepared,
                    window,
                    hints.unwrap_or_default(),
                    cancel,
                )?;
                work.fallbacks += retries;
                if hints.is_some() {
                    preview_tokens = std::mem::take(&mut decoded.tokens);
                }
                if options.recover_missed_speech
                    && options.timestamps
                    && options.max_tokens.is_none()
                    && decoded.advance == window.longest_advance()
                    && decoded.tokens.last() == Some(&model.vocab.special().end_of_text)
                {
                    let start = first * crate::SAMPLES_PER_FRAME;
                    let end = start + decoded.advance * crate::SAMPLES_PER_FRAME;
                    decoded.report.recovery = recovery::retry(
                        &mut decoded.segments,
                        &samples[start..end],
                        work,
                        |cut, remaining| {
                            let parts =
                                [mel.section(first, cut), mel.section(first + cut, remaining)];
                            let pair = pass.pair(
                                [decoder, right],
                                audio,
                                &parts,
                                [first, first + cut],
                                [cut, remaining],
                            )?;
                            let [(left, a), (right, b)] = pair;
                            Ok((left, right, a + b))
                        },
                    )?;
                }
                decoded.report.start = frame_time(first);
                windows.push(decoded.report);
                Ok(decoded)
            },
        )?;
        transcript.preview_tokens = preview_tokens;
        Ok(crate::TranscriptionReport {
            transcript,
            windows,
            mel_cache_bypassed: false,
        })
    }
}

struct Pass<'a> {
    engine: &'a Engine,
    prepared: &'a Prepared<'a>,
    cancel: Cancel<'a>,
}

impl Pass<'_> {
    /// The encoder scratch can be reused immediately. The stream has
    /// its own projected audio, even when it runs beside another.
    fn stream<'a>(
        &'a self,
        storage: &'a mut decoder::Storage,
        audio: &mut EncoderState,
        mel: &Mel,
        first: usize,
        window: Window,
    ) -> Result<Decoder<'a>> {
        let engine = self.engine;
        encode(
            &engine.model.encoder,
            &engine.compute,
            mel,
            first,
            window.positions(),
            audio,
            self.cancel,
        )?;
        // The default ladder fits in one batch. Bound extra storage
        // even for arbitrarily long caller-supplied ladders.
        let capacity = self.prepared.options.search.width().max(
            self.prepared
                .options
                .fallback_temperatures
                .len()
                .min(FALLBACK_BATCH_CAP),
        );
        Decoder::new(
            &engine.model.decoder,
            &engine.compute,
            storage,
            audio,
            capacity,
            engine.audio_cache,
            self.cancel,
        )
    }

    fn pair(
        &self,
        storage: [&mut decoder::Storage; 2],
        audio: &mut EncoderState,
        parts: &[Mel; 2],
        starts: [usize; 2],
        lengths: [usize; 2],
    ) -> Result<[(DecodedWindow, usize); 2]> {
        let full = self.engine.model.dims.audio_context;
        let window = |start, remaining| {
            Window::for_remaining(start, self.prepared.options.audio_context, remaining, full)
        };
        let windows = [
            window(starts[0], lengths[0])?,
            window(starts[1], lengths[1])?,
        ];
        let [left, right] = storage;
        let mut streams = [
            self.stream(left, audio, &parts[0], 0, windows[0])?,
            self.stream(right, audio, &parts[1], 0, windows[1])?,
        ];
        let results = decoding::decode_batch(
            &mut streams,
            &self.engine.model.vocab,
            self.prepared,
            &windows,
            self.cancel,
        )?;
        let Ok(pair) = results.try_into() else {
            unreachable!("one result per half")
        };
        Ok(pair)
    }
}

/// Goes through a clip of `frames` mel frames, and puts the segments of its windows on one clock.
///
/// `transcribe` gets the frame a window starts at and what the window covers. `full` is the model's
/// audio context.
fn transcribe_windows(
    frames: usize,
    context: AudioContext,
    full: usize,
    mut transcribe: impl FnMut(usize, Window, &mut crate::transcript::Work) -> Result<DecodedWindow>,
) -> Result<Transcript> {
    let mut transcript = Transcript::default();
    let mut first = 0;
    let mut seen = 0usize;
    while frames - first > TOO_SHORT {
        let remaining = frames - first;
        let window = Window::for_remaining(first, context, remaining, full)?;
        let end = first + window.longest_advance();
        transcript.work.windows += 1;
        // An unfinished segment can move the next start back into audio already encoded.
        // With small and medium q5_0, the transcribe bench's long and npsc-long clips
        // each took two windows with zero overlap. Advancing farther could drop speech.
        transcript.work.overlap_frames += seen.min(end).saturating_sub(first);
        seen = seen.max(end);
        let decoded = transcribe(first, window, &mut transcript.work)?;
        // Anything else would repeat audio for ever, skip some, or run past the end.
        assert!((1..=window.longest_advance()).contains(&decoded.advance));
        let start = frame_time(first);
        transcript
            .segments
            .extend(decoded.segments.into_iter().map(|mut segment| {
                segment.start += start;
                segment.end += start;
                segment
            }));
        first += decoded.advance;
    }
    Ok(transcript)
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;
    use crate::SAMPLES_PER_FRAME;
    use crate::error::Error;
    use crate::language::Language;
    use crate::loader::tests::sample_model;
    use crate::options::Search;
    use crate::transcript::Segment;

    const FIT: AudioContext = AudioContext::Fit {
        margin: 5,
        minimum: 0,
    };

    /// What a scripted window gives: its segments in frames from its start, and its advance.
    type Scripted<'a> = (&'a [(usize, usize, &'a str)], usize);

    /// The windows that were asked for, as first frame, frames encoded and frames remaining, and the
    /// segments of the clip in frames.
    type Windows = (Vec<(usize, usize, usize)>, Vec<(u128, u128, String)>);

    fn scripted(frames: usize, context: AudioContext, script: &[Scripted<'_>]) -> Windows {
        let mut asked = Vec::new();
        let transcript = transcribe_windows(frames, context, 50, |first, window, _| {
            let (segments, advance) = script[asked.len()];
            asked.push((first, window.encoded, window.remaining));
            let segments = segments.iter().map(|&(start, end, text)| Segment {
                start: frame_time(start),
                end: frame_time(end),
                text: text.to_owned(),
                no_speech_prob: 0.0,
                avg_logprob: 0.0,
            });
            Ok(DecodedWindow {
                report: Default::default(),
                segments: segments.collect(),
                tokens: Vec::new(),
                advance,
            })
        })
        .expect("it decodes");
        assert_eq!(asked.len(), script.len(), "windows");
        let frames = |time| crate::time_frame(time).expect("test frame") as u128;
        let segments = transcript.segments.into_iter();
        let segments = segments.map(|s| (frames(s.start), frames(s.end), s.text));
        (asked, segments.collect())
    }

    #[test]
    fn each_window_starts_where_the_last_one_says() {
        // One that leaves an unfinished segment to the next, one of silence, and one that starts at
        // an odd frame and needs less than the full context.
        let script: [Scripted<'_>; 4] = [
            (&[(0, 20, " a"), (24, 40, " b")], 40),
            (&[(20, 60, " c")], 100),
            (&[], 71),
            (&[(2, 30, " d")], 30),
        ];
        let (asked, segments) = scripted(241, FIT, &script);
        assert_eq!(
            asked,
            [
                (0, 100, 241),
                (40, 100, 201),
                (140, 100, 101),
                (211, 40, 30)
            ]
        );
        let expected = [
            (0, 20, " a"),
            (24, 40, " b"),
            (60, 100, " c"),
            (213, 241, " d"),
        ];
        assert_eq!(segments, expected.map(|(a, b, t)| (a, b, t.to_owned())));
    }

    #[test]
    fn ten_frames_are_too_short_for_a_window() {
        for frames in 0..=10 {
            assert_eq!(scripted(frames, FIT, &[]), (Vec::new(), Vec::new()));
            let (asked, _) = scripted(100 + frames, AudioContext::Full, &[(&[], 100)]);
            assert_eq!(asked, [(0, 100, 100 + frames)]);
        }
        assert_eq!(scripted(11, FIT, &[(&[], 11)]).0, [(0, 22, 11)]);
        let two = scripted(111, AudioContext::Full, &[(&[], 100), (&[], 11)]).0;
        assert_eq!(two, [(0, 100, 111), (100, 100, 11)]);
    }

    #[test]
    fn a_window_that_fails_ends_the_transcription() {
        let mut windows = 0;
        let result = transcribe_windows(300, AudioContext::Full, 50, |_, window, _| {
            windows += 1;
            if windows == 2 {
                return Err(Error::Cancelled);
            }
            Ok(DecodedWindow {
                report: Default::default(),
                segments: Vec::new(),
                tokens: Vec::new(),
                advance: window.longest_advance(),
            })
        });
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(windows, 2);
    }

    fn engine(threads: usize) -> Engine {
        load(threads, None)
    }

    fn load(threads: usize, isa: Option<Level>) -> Engine {
        // Exercise the public loader, including packing the fixture for this engine.
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target");
        std::fs::create_dir_all(&dir).expect("test directory");
        let path = dir.join(format!(
            "whisper-{}-{:?}.bin",
            std::process::id(),
            std::thread::current().id()
        ));
        std::fs::write(&path, sample_model()).expect("write test model");
        let options = EngineOptions {
            threads: NonZeroUsize::new(threads),
            isa,
            ..EngineOptions::default()
        };
        let result = Engine::load(&path, &options);
        std::fs::remove_file(path).expect("remove test model");
        let loaded = result.expect("load test model");
        assert_eq!(
            loaded.compute().isa().level(),
            isa.unwrap_or_else(|| Isa::detect().level())
        );
        loaded
    }

    #[test]
    fn the_requested_level_is_checked_before_opening_the_model() {
        for level in [Level::Scalar, Level::Avx, Level::Avx2] {
            let options = EngineOptions {
                isa: Some(level),
                threads: Some(NonZeroUsize::MIN),
                ..EngineOptions::default()
            };
            let result = Engine::load(Path::new(""), &options);
            if level <= Isa::detect().level() {
                assert!(matches!(result, Err(Error::Io { .. })));
            } else {
                assert!(matches!(
                    result,
                    Err(Error::Options(OptionError::UnsupportedIsa(requested))) if requested == level
                ));
            }
        }
    }

    #[test]
    fn prepared_options_are_bound_to_the_loading_engine() {
        let first = engine(1);
        let second = engine(1);
        let prepared = first.prepare_options(options(FIT)).expect("valid options");
        let report = first
            .transcribe(&[], &prepared, Cancel::never())
            .expect("empty clip");
        assert!(report.transcript.segments.is_empty());
        assert!(matches!(
            second.transcribe(&[], &prepared, Cancel::never()),
            Err(Error::Options(_))
        ));
        assert!(matches!(
            first.prepare_options(options(AudioContext::Positions(usize::MAX))),
            Err(Error::Options(_))
        ));
    }

    /// A tone that changes all the time.
    fn sound(frames: usize) -> Vec<f32> {
        (0..u16::try_from(frames * SAMPLES_PER_FRAME / 16).expect("short"))
            .flat_map(|i| {
                let pitch = 0.05 + f32::from(i % 997) / 500.0;
                let loudness = f32::from(i % 613) / 700.0;
                (0..16u8).map(move |j| loudness * (pitch * f32::from(j)).sin())
            })
            .collect()
    }

    fn options(audio_context: AudioContext) -> TranscribeOptions {
        TranscribeOptions {
            search: Search::Beam { width: 2 },
            audio_context,
            ..TranscribeOptions::new(Language::NORWEGIAN)
        }
    }

    /// The same as [`Engine::transcribe`], but nothing is left from one window to the next.
    fn with_fresh_state(
        engine: &Engine,
        samples: &[f32],
        options: &TranscribeOptions,
    ) -> Transcript {
        let Engine {
            model,
            compute,
            audio_cache,
            ..
        } = engine;
        let cancel = Cancel::never();
        let mel = log_mel(&model.mel_filters, compute, samples, cancel).expect("a spectrogram");
        let full = model.dims.audio_context;
        let context = options.audio_context;
        transcribe_windows(mel.audio_frames(), context, full, |first, window, _| {
            let mut audio = EncoderState::default();
            let positions = window.positions();
            encode(
                &model.encoder,
                compute,
                &mel,
                first,
                positions,
                &mut audio,
                cancel,
            )?;
            let mut storage = decoder::Storage::default();
            let mut decoder = Decoder::new(
                &model.decoder,
                compute,
                &mut storage,
                &audio,
                2,
                *audio_cache,
                cancel,
            )?;
            decoding::decode_window(&mut decoder, &model.vocab, options, window, cancel)
        })
        .expect("it decodes")
    }

    #[test]
    fn windows_leave_nothing_behind_and_threads_change_nothing() {
        for isa in Isa::all() {
            // Windows of equal size, and a full one followed by a short one.
            for (frames, context, windows) in
                [(350, AudioContext::Positions(50), 4), (3200, FIT, 2)]
            {
                let (samples, options) = (sound(frames), options(context));
                let one = load(1, Some(isa.level()));
                let prepared = one.prepare_options(options.clone()).expect("options");
                let found = one
                    .transcribe(&samples, &prepared, Cancel::never())
                    .expect("a transcript")
                    .transcript;
                assert_eq!(
                    found.segments,
                    with_fresh_state(&one, &samples, &options).segments
                );
                assert_eq!(found.work.windows, windows);
                // The buffers of a transcription with other options, and of this one, change nothing.
                let greedy = TranscribeOptions {
                    search: Search::Greedy,
                    audio_context: AudioContext::Full,
                    ..options.clone()
                };
                let greedy = one.prepare_options(greedy).expect("greedy");
                let used = one.transcribe(&sound(frames + 77), &greedy, Cancel::never());
                assert!(used.is_ok());
                let again = one
                    .transcribe(&samples, &prepared, Cancel::never())
                    .expect("again");
                assert_eq!(found, again.transcript);
                let threaded = load(5, Some(isa.level()));
                let prepared = threaded.prepare_options(options).expect("options");
                let other = threaded
                    .transcribe(&samples, &prepared, Cancel::never())
                    .expect("threaded");
                assert_eq!(found, other.transcript);

                // The model must hear a difference between the windows, or this shows nothing.
                let mut heard: Vec<u32> = found
                    .segments
                    .iter()
                    .map(|s| s.avg_logprob.to_bits())
                    .collect();
                heard.sort_unstable();
                heard.dedup();
                assert_eq!(heard.len(), windows);
                let end = found.segments.last().expect("not empty").end;
                assert!(end <= frame_time(frames));
            }
        }
    }

    #[test]
    fn a_growing_section_matches_a_fresh_clip_including_temperature_retries() {
        for isa in Isa::all() {
            let engine = load(2, Some(isa.level()));
            let mut options = options(AudioContext::Positions(50));
            options.thresholds.avg_logprob = f32::INFINITY;
            options.thresholds.no_speech_prob = 1.0;
            options.fallback_temperatures = vec![0.3, 0.7];
            options.max_tokens = Some(5);
            let options = engine.prepare_options(options).expect("options");
            let audio = sound(210);
            let mut stream = Spectrogram::default();
            let cancel = Cancel::never();
            let start = 512;
            for end in [13000, audio.len(), 23007] {
                let old = stream.samples().len();
                if old < end {
                    stream.append(&audio[old..end]);
                }
                let fresh = engine
                    .transcribe(&audio[start..end], &options, cancel)
                    .expect("clip")
                    .transcript;
                let section = engine
                    .transcribe_mel(&stream, start..end, &options, cancel)
                    .expect("section")
                    .transcript;
                assert_eq!(section.segments, fresh.segments);
                let work = section.work;
                assert!(work.windows > 0);
                assert_eq!(work.fallbacks, 2 * work.windows);
                assert_eq!(work.windows, fresh.work.windows);
                assert_eq!(work.recovery_halves, 0);
                assert_eq!(
                    work.reused_frames + work.computed_frames,
                    fresh.work.computed_frames
                );
                assert_eq!(work.reused_frames > 0, old > 0);
            }
            assert!(matches!(
                engine.transcribe_mel(&stream, 0..audio.len() + 1, &options, cancel),
                Err(Error::Options(_))
            ));
        }
    }

    #[test]
    fn paired_windows_match_standalone_with_and_without_retries() {
        for isa in Isa::all() {
            let engine = load(3, Some(isa.level()));
            let cancel = Cancel::never();
            let lengths = [37, 68];
            let parts = lengths.map(|len| {
                log_mel(
                    &engine.model.mel_filters,
                    &engine.compute,
                    &sound(len),
                    cancel,
                )
                .expect("mel")
            });
            let mut workspace = Workspace::default();
            for width in [1, 3] {
                for fallback in [false, true] {
                    let mut options = options(FIT);
                    options.search = Search::Beam { width };
                    options.max_tokens = Some(6);
                    if fallback {
                        options.thresholds.avg_logprob = f32::INFINITY;
                        options.thresholds.no_speech_prob = 1.0;
                    } else {
                        options.fallback_temperatures.clear();
                    }
                    let options = engine.prepare_options(options).expect("options");
                    let prepared = engine.checked_options(&options).expect("same engine");
                    let pass = Pass {
                        engine: &engine,
                        prepared: &prepared,
                        cancel,
                    };
                    let Workspace {
                        decoder,
                        right,
                        audio,
                    } = &mut workspace;
                    let pair = pass
                        .pair([decoder, right], audio, &parts, [0, lengths[0]], lengths)
                        .expect("batch");
                    for ((text, count), part) in pair.into_iter().zip(&parts) {
                        let remaining = part.audio_frames();
                        let window = Window {
                            start: 0,
                            remaining,
                            encoded: 2 * FIT.positions(remaining, 1500).expect("context"),
                        };
                        let mut stream = pass
                            .stream(decoder, audio, part, 0, window)
                            .expect("stream");
                        let one = decoding::decode_window(
                            &mut stream,
                            &engine.model.vocab,
                            prepared.options,
                            window,
                            cancel,
                        )
                        .expect("single");
                        assert_eq!(text, one);
                        assert_eq!(count, prepared.options.fallback_temperatures.len());
                    }
                }
            }
        }
    }

    #[test]
    fn greedy_previews_recheck_every_token_on_the_new_audio() {
        for isa in Isa::all() {
            let engine = load(3, Some(isa.level()));
            let cancel = Cancel::never();
            let mut options = options(FIT);
            options.search = Search::Greedy;
            options.timestamps = false;
            options.fallback_temperatures.clear();
            let options = engine
                .prepare_preview_options(options)
                .expect("preview options");
            let mut mel = Spectrogram::default();
            let mut draft = Vec::new();
            for len in [30, 40, 56, 65] {
                mel.append(&sound(len));
                let range = 0..mel.samples().len();
                let verified = engine
                    .preview_mel(&mel, range.clone(), &options, &draft, cancel)
                    .expect("preview")
                    .transcript;
                let plain = engine
                    .preview_mel(&mel, range.clone(), &options, &[], cancel)
                    .expect("plain")
                    .transcript;
                assert_eq!(verified.segments, plain.segments);
                assert_eq!(verified.preview_tokens, plain.preview_tokens);
                assert!(!plain.preview_tokens.is_empty());
                let fresh = engine
                    .transcribe_mel(&mel, range, &options.0, cancel)
                    .expect("ordinary")
                    .transcript;
                assert_eq!(verified.segments, fresh.segments);
                assert!(fresh.preview_tokens.is_empty());
                draft = verified.preview_tokens;
            }
        }
    }

    #[test]
    fn overlap_counts_real_frames_seen_again_but_never_silence() {
        let transcript = transcribe_windows(205, AudioContext::Full, 50, |first, window, _| {
            Ok(DecodedWindow {
                report: Default::default(),
                segments: Vec::new(),
                tokens: Vec::new(),
                advance: if first == 0 {
                    60
                } else {
                    window.longest_advance()
                },
            })
        })
        .expect("windows");
        assert_eq!(transcript.work.windows, 3);
        assert_eq!(transcript.work.overlap_frames, 40);
    }

    #[test]
    fn the_caller_can_stop_it_at_any_point() {
        let (engine, samples) = (engine(2), sound(250));
        let options = engine
            .prepare_options(options(AudioContext::Positions(50)))
            .expect("options");
        let mut stops = 0;
        loop {
            let asked = Cell::new(0);
            let stop = || asked.replace(asked.get() + 1) == stops;
            match engine.transcribe(&samples, &options, Cancel::when(&stop)) {
                Ok(_) => break,
                Err(error) => assert!(matches!(error, Error::Cancelled)),
            }
            stops += 1;
        }
        // Three windows with at least two layers each.
        assert!(stops > 6, "{stops}");
    }

    #[test]
    fn options_the_model_cannot_follow_are_refused_without_audio() {
        let engine = engine(1);
        let good = options(AudioContext::Full);
        let prepared = engine.prepare_options(good.clone()).expect("options");
        let none = engine
            .transcribe(&[], &prepared, Cancel::never())
            .expect("empty clip");
        assert_eq!(none.transcript, Transcript::default());
        assert!(engine.prepare_preview_options(good.clone()).is_err());
        let bad = [
            options(AudioContext::Positions(1501)),
            TranscribeOptions {
                max_tokens: Some(0),
                ..good.clone()
            },
            TranscribeOptions {
                language: "yue".parse().expect("a language of newer models"),
                ..good
            },
        ];
        for options in bad {
            let result = engine.prepare_options(options);
            assert!(matches!(result, Err(Error::Options(_))));
        }
    }

    #[test]
    fn an_engine_can_be_shared_between_threads() {
        fn shared<T: Send + Sync>() {}
        shared::<Engine>();
    }
}
