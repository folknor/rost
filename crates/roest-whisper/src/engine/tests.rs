use std::cell::{Cell, RefCell};

use super::*;
use crate::decoder::{self, Decoder};
use crate::decoding::{self, Window};
use crate::encoder::{self, encode};
use crate::language::Language;
use crate::loader::tests::sample_model;
use crate::mel::log_mel;
use crate::options::{AverageLogProb, BeamWidth, NoSpeechProb, TemperatureLadder, Timing};
use crate::{ContextLength, Frames, Positions, Transcript};

fn fixed() -> AudioContext {
    AudioContext::Fixed(50.try_into().expect("positions"))
}

const FIT: AudioContext = AudioContext::Fit {
    margin: Positions::new(5),
    minimum: None,
};

fn engine(threads: usize) -> Engine {
    load(threads, None)
}

fn load(threads: usize, level: Option<KernelLevel>) -> Engine {
    // All of the public loader but opening a file, which the loader's own tests cover.
    let model = std::io::Cursor::new(sample_model());
    let file = loader::ModelFile::open(model, Path::new("sample")).expect("open test model");
    let options = EngineOptions {
        threads: NonZeroUsize::new(threads),
        level,
        ..EngineOptions::default()
    };
    let isa = level.map_or_else(Isa::detect, |level| {
        Isa::new(level).expect("a supported level")
    });
    let loaded = Engine::build(file, isa, &options).expect("load test model");
    let best = || Isa::detect().level();
    assert_eq!(loaded.level(), level.unwrap_or_else(best));
    assert_eq!(loaded.threads(), threads);
    loaded
}

#[test]
fn the_requested_level_is_checked_before_opening_the_model() {
    for level in KernelLevel::ALL {
        let options = EngineOptions {
            level: Some(level),
            threads: Some(NonZeroUsize::MIN),
            ..EngineOptions::default()
        };
        let result = Engine::load(Path::new(""), &options);
        if level <= Isa::detect().level() {
            assert!(matches!(result, Err(Error::Io { .. })));
        } else {
            assert!(matches!(
                result,
                Err(Error::Options(OptionError::UnsupportedLevel(requested))) if requested == level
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
}

/// A tone that changes all the time.
fn sound(frames: usize) -> Vec<f32> {
    (0..u16::try_from(Frames::new(frames).samples() / 16).expect("short"))
        .flat_map(|i| {
            let pitch = 0.05 + f32::from(i % 997) / 500.0;
            let loudness = f32::from(i % 613) / 700.0;
            (0..16u8).map(move |j| loudness * (pitch * f32::from(j)).sin())
        })
        .collect()
}

fn options(audio_context: AudioContext) -> TranscribeOptions {
    TranscribeOptions {
        beam: BeamWidth::new(2).expect("width"),
        audio_context,
        ..TranscribeOptions::new(Language::NORWEGIAN)
    }
}

/// The same as [`Engine::transcribe`], but nothing is left from one window to the next.
fn with_fresh_state(engine: &Engine, samples: &[f32], options: &TranscribeOptions) -> Transcript {
    let Engine {
        model,
        compute,
        audio_cache,
        ..
    } = engine;
    let cancel = Cancel::never();
    let mel = log_mel(&model.mel_filters, compute, samples, cancel).expect("a spectrogram");
    let policy = if options.timing == Timing::Recover {
        engine.tail
    } else {
        TailPolicy::OFF
    };
    Walk::new(samples, options.audio_context, policy)
        .finish(None, cancel, |window| {
            let mut audio = encoder::Storage::default();
            let encoded = encode(
                &model.network,
                compute,
                mel.section(window.start..window.start + window.longest_advance()),
                window.length,
                &mut audio,
                None,
                cancel,
            )?;
            let mut storage = decoder::Storage::default();
            let mut decoder = Decoder::new(&encoded, &mut storage, 2, *audio_cache, cancel)?;
            decoding::decode_window(&mut decoder, &model.vocab, options, window, cancel)
        })
        .expect("it decodes")
        .report
        .transcript
}

#[test]
fn windows_leave_nothing_behind_and_threads_change_nothing() {
    for isa in Isa::all() {
        // Windows of equal size, and a full one followed by a short one.
        for (frames, context, windows) in [(350, fixed(), 4), (3200, FIT, 2)] {
            let (samples, options) = (sound(frames), options(context));
            let one = load(1, Some(isa.level()));
            let prepared = one.prepare_options(options.clone()).expect("options");
            let found = one
                .transcribe(&samples, &prepared, Cancel::never())
                .expect("a transcript");
            assert_eq!(found.transcript, with_fresh_state(&one, &samples, &options));
            assert_eq!(found.work().windows, windows);
            // The buffers of a transcription with other options, and of this one, change nothing.
            let greedy = TranscribeOptions {
                beam: BeamWidth::GREEDY,
                audio_context: AudioContext::Full,
                ..options.clone()
            };
            let greedy = one.prepare_options(greedy).expect("greedy");
            let used = one.transcribe(&sound(frames + 77), &greedy, Cancel::never());
            assert!(used.is_ok());
            let again = one
                .transcribe(&samples, &prepared, Cancel::never())
                .expect("again");
            assert_eq!(found, again);
            let threaded = load(5, Some(isa.level()));
            let prepared = threaded.prepare_options(options).expect("options");
            let other = threaded
                .transcribe(&samples, &prepared, Cancel::never())
                .expect("threaded");
            assert_eq!(found, other);

            // The model must hear a difference between the windows, or this shows nothing.
            let segments = &found.transcript.segments;
            let mut heard: Vec<u32> = segments.iter().map(|s| s.avg_logprob.to_bits()).collect();
            heard.sort_unstable();
            heard.dedup();
            assert_eq!(heard.len(), windows);
            let end = segments.last().expect("not empty").end;
            assert!(end <= Frames::new(frames).duration());
        }
    }
}

thread_local! {
    static OBSERVED: RefCell<Vec<(Frames, Frames, Frames)>> = const { RefCell::new(Vec::new()) };
}

fn record_window(start: Frames, span: Frames, advance: Frames) {
    OBSERVED.with_borrow_mut(|seen| seen.push((start, span, advance)));
}

/// Check the planned span separately from how much text the model finished.
fn check_windows(report: &TranscriptionReport, first_span: Frames, total: Frames) {
    let seen = OBSERVED.take();
    assert_eq!(seen.len(), report.windows.len());
    assert_eq!(seen[0].1, first_span, "{seen:?}");
    let mut next = Frames::ZERO;
    let mut furthest = Frames::ZERO;
    for ((start, span, advance), window) in seen.into_iter().zip(&report.windows) {
        assert_eq!(start, next);
        assert_eq!(window.start, start.duration());
        assert!(advance > Frames::ZERO && advance <= span);
        assert!(start + span <= total);
        if total - start <= Frames::from_secs(30) {
            assert_eq!(span, total - start);
        }
        let overlap = furthest.saturating_sub(start).min(span);
        assert_eq!(window.overlap_frames, overlap.get());
        furthest = furthest.max(start + span);
        next += advance;
    }
    assert!(total - next <= Frames::new(10));
}

fn sound_with_pause() -> Vec<f32> {
    let mut samples = sound(3025);
    let frames = samples.as_chunks_mut::<{ crate::SAMPLES_PER_FRAME }>().0;
    for (i, frame) in frames.iter_mut().enumerate() {
        if (2390..2410).contains(&i) {
            frame.fill(0.);
        } else if i.is_multiple_of(2) {
            for x in frame {
                *x *= 0.01;
            }
        }
    }
    samples
}

#[test]
fn a_planned_window_excludes_later_mel_rows() {
    let mut engine = engine(1);
    engine.observe_window = Some(record_window);
    let mut options = options(AudioContext::Full);
    options.fallback = TemperatureLadder::OFF;
    let prepared = engine.prepare_options(options).expect("options");
    let mut samples = sound_with_pause();
    let cut = Frames::from_secs(24);
    let first = |audio: &[f32]| {
        let report = engine
            .transcribe(audio, &prepared, Cancel::never())
            .expect("clip");
        check_windows(&report, cut, Frames::whole_in(audio.len()));
        // Only compare the first window. Its actual advance can precede the planned end.
        let next = report.windows[1].start;
        let segments: Vec<_> = report
            .transcript
            .segments
            .into_iter()
            .take_while(|s| s.start < next)
            .collect();
        assert!(!segments.is_empty());
        (next, segments)
    };

    // Edge frames still read up to 200 samples across the cut.
    // Duplicate a frame-aligned stretch, with silence on both sides wider than the FFT.
    // Erasing just the copy cannot change the peak used to scale the whole clip.
    let s = crate::SAMPLE_RATE;
    for start in [10 * s, 25 * s] {
        samples[start..start + s / 10].fill(0.);
        samples[start + 9 * s / 10..start + s].fill(0.);
    }
    samples.copy_within(10 * s..11 * s, 25 * s);
    let before = first(&samples);
    samples[25 * s..26 * s].fill(0.);
    // Segment equality includes the text, times, average log probability and silence score.
    assert_eq!(first(&samples), before);
}

#[test]
fn cancelling_after_a_planned_window_stops_the_next_encode() {
    let mut engine = engine(1);
    engine.observe_window = Some(record_window);
    let samples = sound_with_pause();
    let mut options = options(FIT);
    options.fallback = TemperatureLadder::OFF;
    let prepared = engine.prepare_options(options).expect("options");
    let stop = || OBSERVED.with_borrow(|windows| !windows.is_empty());
    let result = engine.transcribe(&samples, &prepared, Cancel::when(&stop));
    assert!(matches!(result, Err(Error::Cancelled)));
    let seen = OBSERVED.take();
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].1, Frames::from_secs(24));
    let again = engine
        .transcribe(&samples, &prepared, Cancel::never())
        .expect("after cancellation");
    check_windows(
        &again,
        Frames::from_secs(24),
        Frames::whole_in(samples.len()),
    );
}

#[test]
fn a_planned_end_applies_only_to_recover_and_stays_inside_the_requested_range() {
    let mut engine = engine(1);
    engine.observe_window = Some(record_window);
    let cancel = Cancel::never();
    let samples = sound_with_pause();
    let total = Frames::whole_in(samples.len());
    let cut = Frames::from_secs(24);
    let full = Frames::from_secs(30);
    let mut options = options(FIT);
    options.fallback = TemperatureLadder::OFF;
    let prepared = engine.prepare_options(options.clone()).expect("options");
    let fresh = engine
        .transcribe(&samples, &prepared, cancel)
        .expect("clip");
    check_windows(&fresh, cut, total);
    assert_eq!(
        fresh.transcript,
        with_fresh_state(&engine, &samples, &options)
    );

    let mut clip = GrowingClip::default();
    clip.append(&[1.; 317]);
    clip.append(&samples);
    let range = 317..clip.samples().len();
    for extra in [0, 200] {
        clip.append(&sound(extra));
        let section = engine
            .transcribe_range(&clip, range.clone(), &prepared, cancel)
            .expect("section");
        check_windows(&section, cut, total);
        assert_eq!(section.windows, fresh.windows);
        assert_eq!(section.transcript, fresh.transcript);
    }
    let preview = engine
        .prepare_preview_options(PreviewOptions::from(&options))
        .expect("preview");
    let report = engine
        .preview(&clip, range, &preview, cancel)
        .expect("text");
    check_windows(&report, full, total);
    for timing in [
        Timing::Timed { max_tokens: None },
        Timing::Untimed { max_tokens: None },
    ] {
        options.timing = timing;
        let prepared = engine.prepare_options(options.clone()).expect("options");
        let report = engine
            .transcribe(&samples, &prepared, cancel)
            .expect("clip");
        check_windows(&report, full, total);
    }
}

#[cfg(feature = "bench")]
#[test]
fn the_benchmark_can_switch_boundaries_and_observe_real_frames() {
    use crate::bench::{observe_windows, set_tail_policy};

    let mut engine = engine(1);
    let mut options = options(FIT);
    options.fallback = TemperatureLadder::OFF;
    let prepared = engine.prepare_options(options).expect("options");
    let total = Frames::new(3025);
    let samples = vec![0.; total.samples()];
    observe_windows(&mut engine, Some(record_window));
    for (limit, force, cut) in [(0, false, 3000), (100, false, 3000), (100, true, 2000)] {
        assert!(set_tail_policy(&mut engine, Frames::new(limit), force));
        assert!(!set_tail_policy(&mut engine, Frames::new(99), !force));
        assert_eq!(engine.tail.below, Frames::new(limit));
        assert_eq!(engine.tail.force, force);
        let report = engine
            .transcribe(&samples, &prepared, Cancel::never())
            .expect("clip");
        check_windows(&report, Frames::new(cut), total);
    }
}

#[test]
fn a_growing_section_matches_a_fresh_clip_including_temperature_retries() {
    for isa in Isa::all() {
        let engine = load(2, Some(isa.level()));
        let mut options = options(fixed());
        options.thresholds.avg_logprob = AverageLogProb::ALWAYS_SUSPECT;
        options.thresholds.no_speech_prob = NoSpeechProb::NEVER_DROP;
        options.fallback = TemperatureLadder::new(vec![0.3, 0.7]).expect("ladder");
        options.timing = Timing::Timed {
            max_tokens: NonZeroUsize::new(5),
        };
        let options = engine.prepare_options(options).expect("options");
        let audio = sound(210);
        let mut clip = GrowingClip::default();
        let cancel = Cancel::never();
        let start = 512;
        for end in [13000, audio.len(), 23007] {
            let old = clip.samples().len();
            if old < end {
                clip.append(&audio[old..end]);
            }
            let fresh = engine
                .transcribe(&audio[start..end], &options, cancel)
                .expect("clip");
            let section = engine
                .transcribe_range(&clip, start..end, &options, cancel)
                .expect("section");
            assert_eq!(section.transcript, fresh.transcript);
            assert_eq!(section.windows, fresh.windows);
            let work = section.work();
            assert!(work.windows > 0);
            assert_eq!(work.fallbacks, 2 * work.windows);
            assert_eq!(work.recovery_halves, 0);
            assert_eq!(
                work.reused_frames + work.computed_frames,
                fresh.work().computed_frames
            );
            assert_eq!(work.reused_frames > 0, old > 0);
        }
        assert!(matches!(
            engine.transcribe_range(&clip, 0..audio.len() + 1, &options, cancel),
            Err(Error::Options(OptionError::ClipRange { .. }))
        ));
    }
}

#[test]
fn a_failed_encode_identifies_the_longer_half_on_either_side() {
    let mut engine = engine(1);
    let short = Frames::new(30);
    let long = Frames::new(90);
    let end = short + long;
    // Only the longer half reads this positional embedding.
    let encoder = &mut engine.model.network.encoder;
    let index = FIT.length(short).positions().get() * encoder.conv2.weight.rows();
    encoder.positions[index] = f32::NAN;
    let samples = sound(end.get());
    let cancel = Cancel::never();
    let input =
        Input::new(&engine.model.mel_filters, &engine.compute, &samples, cancel).expect("mel");
    let prepared = engine.prepare_options(options(FIT)).expect("options");
    let pass = Pass {
        engine: &engine,
        plan: engine.checked_options(&prepared).expect("same engine"),
        input: &input,
        cancel,
    };
    let mut workspace = Workspace::default();
    for cut in [short, long] {
        let Workspace {
            decoder,
            right,
            audio,
            ..
        } = &mut workspace;
        let result = pass.pair(
            [decoder, right],
            audio,
            [Frames::ZERO..cut, cut..end],
            |_, _| true,
        );
        match result.expect_err("nonfinite encoder output") {
            decoding::PairStop::Left(Error::NonFiniteAudio) => assert_eq!(cut, long),
            decoding::PairStop::Right(Error::NonFiniteAudio) => assert_eq!(cut, short),
            other => panic!("unexpected failure: {other:?}"),
        }
    }
}

#[test]
fn paired_windows_match_standalone_with_and_without_retries() {
    for isa in Isa::all() {
        let engine = load(3, Some(isa.level()));
        let cancel = Cancel::never();
        let samples = sound(105);
        let input =
            Input::new(&engine.model.mel_filters, &engine.compute, &samples, cancel).expect("mel");
        let mel = &input.mel;
        let cut = Frames::new(37);
        let parts = [Frames::ZERO..cut, cut..mel.audio_frames()];
        let mut workspace = Workspace::default();
        for width in [1, 3] {
            for fallback in [false, true] {
                let mut options = options(FIT);
                options.beam = width.try_into().expect("width");
                options.timing = Timing::Timed {
                    max_tokens: NonZeroUsize::new(6),
                };
                if fallback {
                    options.thresholds.avg_logprob = AverageLogProb::ALWAYS_SUSPECT;
                    options.thresholds.no_speech_prob = NoSpeechProb::NEVER_DROP;
                } else {
                    options.fallback = TemperatureLadder::OFF;
                }
                let prepared = engine.prepare_options(options).expect("options");
                let plan = engine.checked_options(&prepared).expect("same engine");
                let pass = Pass {
                    engine: &engine,
                    plan,
                    input: &input,
                    cancel,
                };
                let Workspace {
                    decoder,
                    right,
                    audio,
                    ..
                } = &mut workspace;
                let pair = pass
                    .pair([decoder, right], audio, parts.clone(), |_, _| true)
                    .expect("batch");
                for (text, part) in pair.into_iter().zip(&parts) {
                    let window = Window::new(part.start, FIT, part.end - part.start);
                    let mut stream = pass
                        .stream(
                            decoder,
                            audio,
                            mel.section(part.clone()),
                            window.length,
                            None,
                        )
                        .expect("stream");
                    let single = decoding::decode_one(
                        &mut stream,
                        &engine.model.vocab,
                        plan,
                        window,
                        &Draft::default(),
                        cancel,
                    )
                    .expect("single");
                    assert_eq!(text, single);
                    assert_eq!(text.report.fallbacks, plan.fallback.as_slice().len());
                }
            }
        }
    }
}

#[test]
fn previews_recheck_every_word_on_the_new_audio() {
    for isa in Isa::all() {
        let engine = load(3, Some(isa.level()));
        let cancel = Cancel::never();
        let options = PreviewOptions::from(&options(FIT));
        let options = engine
            .prepare_preview_options(options)
            .expect("preview options");
        let mut clip = GrowingClip::default();
        for len in [30, 40, 56, 65] {
            clip.append(&sound(len));
            let range = 0..clip.samples().len();
            let mut cold = GrowingClip::default();
            cold.append(clip.samples());
            let plain = engine
                .preview(&cold, range.clone(), &options, cancel)
                .expect("nothing to verify");
            let verified = engine
                .preview(&clip, range.clone(), &options, cancel)
                .expect("the words of the last one");
            assert_eq!(verified.transcript, plain.transcript);
            assert_eq!(verified.windows, plain.windows);
            let draft = clip.draft(&engine.identity, 0);
            assert_eq!(draft, cold.draft(&engine.identity, 0));
            assert_ne!(draft, Draft::default());
            let ordinary = engine
                .transcribe_range(&clip, range, &options.0, cancel)
                .expect("ordinary");
            assert_eq!(verified.transcript, ordinary.transcript);
        }
    }
}

#[test]
fn a_clip_remembers_the_last_completed_preview_of_one_start_and_engine() {
    let (first, second) = (engine(1), engine(1));
    let cancel = Cancel::never();
    let prepare = |engine: &Engine, context| {
        let options = PreviewOptions::from(&options(context));
        engine.prepare_preview_options(options).expect("options")
    };
    let previews = prepare(&first, FIT);
    let mut clip = GrowingClip::default();
    clip.append(&sound(105));
    let all = 0..clip.samples().len();
    let words = |engine: &Engine, start| clip.draft(&engine.identity, start);
    let none = Draft::default();

    // Only a preview leaves anything.
    first
        .transcribe_range(&clip, all.clone(), &previews.0, cancel)
        .expect("ordinary");
    assert_eq!(words(&first, 0), none);
    // It asks whether to stop in every pass, so fewer questions are fewer passes.
    let questions = || {
        let asked = Cell::new(0);
        let count = || {
            asked.set(asked.get() + 1);
            false
        };
        first
            .preview(&clip, all.clone(), &previews, Cancel::when(&count))
            .expect("preview");
        asked.get()
    };
    let cold = questions();
    let again = questions();
    assert!(again < cold, "{again} of {cold}");
    let kept = words(&first, 0);
    assert_ne!(kept, none);
    assert_eq!(words(&first, 512), none);
    assert_eq!(words(&second, 0), none);

    // Neither a clip without a window nor a preview that is stopped takes them away, also not one
    // stopped after its first window.
    let ten = Frames::new(10).samples();
    for range in [0..ten, 512..512, 512..512 + ten] {
        let report = first
            .preview(&clip, range, &previews, cancel)
            .expect("too short");
        assert!(report.windows.is_empty());
        assert_eq!(words(&first, 0), kept);
    }
    let short = prepare(&first, AudioContext::Fixed(20.try_into().expect("length")));
    crate::reference::stop_everywhere(|cancel| {
        let result = first.preview(&clip, all.clone(), &short, cancel);
        if let Ok(report) = &result {
            assert!(report.windows.len() > 1);
            return Ok(());
        }
        assert_eq!(words(&first, 0), kept);
        result.map(drop)
    });

    // A preview from elsewhere takes their place.
    first
        .preview(&clip, 512..all.end, &previews, cancel)
        .expect("another start");
    assert_eq!(words(&first, 0), none);
    assert_ne!(words(&first, 512), none);
    second
        .preview(&clip, all, &prepare(&second, FIT), cancel)
        .expect("another engine");
    assert_eq!(words(&first, 512), none);
    assert_ne!(words(&second, 0), none);
}

#[test]
fn the_caller_can_stop_it_at_any_point() {
    let (engine, samples) = (engine(2), sound(250));
    // A different window and cache capacity, first with fresh buffers and then after
    // every possible interruption, including between layers of an open beam step.
    let next = &samples[Frames::new(120).samples()..Frames::new(150).samples()];
    let prepared = engine
        .prepare_options(TranscribeOptions {
            fallback: TemperatureLadder::OFF,
            ..options(FIT)
        })
        .expect("options");
    let resume = || {
        engine
            .transcribe(next, &prepared, Cancel::never())
            .expect("next clip")
    };
    let fresh = resume();
    assert!(!fresh.windows.is_empty());
    let options = engine.prepare_options(options(fixed())).expect("options");
    let stops = crate::reference::stop_everywhere(|cancel| {
        let result = engine.transcribe(&samples, &options, cancel);
        if result.is_ok() {
            return Ok(());
        }
        assert!(engine.spare.try_lock().expect("unlocked").is_some());
        assert_eq!(resume(), fresh, "after cancellation");
        result.map(drop)
    });
    // Three windows with at least two layers each.
    assert!(stops > 6, "{stops}");
}

#[test]
fn a_second_attempt_is_a_transcription_from_nothing_but_for_the_work() {
    let engine = engine(2);
    let cancel = Cancel::never();
    let wide = AudioContext::Fit {
        margin: crate::WINDOW_POSITIONS,
        minimum: None,
    };
    let full = AudioContext::Full;
    let fixed_full = AudioContext::Fixed(ContextLength::FULL);
    let ends_in_a_scrap = sound_with_pause();
    for (samples, before, after, reused) in [
        // The same lengths, however they are written.
        (&sound(60), full, full, None),
        (&sound(60), wide, full, None),
        (&sound(350), fixed(), fixed(), None),
        (&Vec::new(), FIT, full, None),
        (&sound(60), FIT, full, Some(vec![false])),
        (&sound(3200), FIT, full, Some(vec![true, false])),
        // The first window ends at the pause and is shorter than the full context.
        (&ends_in_a_scrap, FIT, full, Some(vec![false, false])),
        // Here the text of either first window ends at the same time, so the next is the same.
        (&ends_in_a_scrap, fixed_full, full, Some(vec![false, true])),
    ] {
        let prepare = |context| {
            let options = TranscribeOptions {
                fallback: TemperatureLadder::OFF,
                ..options(context)
            };
            engine.prepare_options(options).expect("options")
        };
        let (first, second) = (prepare(before), prepare(after));
        let attempt = engine.attempt(samples, &first, cancel).expect("clip");
        let fresh = engine
            .transcribe(samples, &second, cancel)
            .expect("from nothing");
        let Some(retry) = attempt.again_in(after, cancel).expect("not cancelled") else {
            assert_eq!(reused, None);
            assert_eq!(attempt.into_report(), fresh);
            continue;
        };
        let report = retry.run(cancel).expect("again");
        assert_eq!(report.transcript, fresh.transcript);
        let found: Vec<_> = report.windows.iter().map(|w| w.reused).collect();
        assert_eq!(Some(&found), reused.as_ref());
        for (again, fresh) in report.windows.iter().zip(&fresh.windows) {
            let again = crate::WindowReport {
                reused: false,
                ..*again
            };
            assert_eq!(again, *fresh);
        }
        let work = report.work();
        assert_eq!(
            work.windows,
            found.iter().filter(|reused| !**reused).count()
        );
        assert_eq!((work.computed_frames, work.reused_frames), (0, 0));
    }
}

#[test]
fn a_second_attempt_can_be_stopped_and_tried_once_more() {
    let engine = engine(2);
    let mut clip = GrowingClip::default();
    clip.append(&sound(80));
    let options = engine
        .prepare_options(TranscribeOptions {
            fallback: TemperatureLadder::OFF,
            ..options(fixed())
        })
        .expect("options");
    let len = clip.samples().len();
    let attempt = engine
        .attempt_range(&clip, 0..len, &options, Cancel::never())
        .expect("clip");
    let stop = || true;
    // Also if there would be nothing to do.
    for context in [fixed(), FIT] {
        let result = attempt.again_in(context, Cancel::when(&stop));
        assert!(matches!(result, Err(Error::Cancelled)));
    }
    let retry = |cancel: Cancel<'_>| {
        let retry = attempt.again_in(FIT, Cancel::never()).expect("not stopped");
        retry.expect("another length").run(cancel)
    };
    let expected = retry(Cancel::never()).expect("not stopped");
    let stops = crate::reference::stop_everywhere(|cancel| {
        let result = retry(cancel);
        if let Ok(report) = &result {
            assert_eq!(report, &expected);
            return Ok(());
        }
        // Another caller can have the buffers in the meantime.
        assert!(engine.spare.try_lock().expect("unlocked").is_some());
        result.map(drop)
    });
    assert!(stops > 3, "{stops}");
}

/// Nothing comes out of it but the time it takes, so this only shows that it does the whole way for
/// clips of any length, also with the buffers of a longer one.
#[cfg(feature = "bench")]
#[test]
fn a_first_window_is_made_ready_whatever_the_clip() {
    let engine = engine(2);
    let length = 50.try_into().expect("positions");
    let mut first = FirstWindow::new(&engine, length, BeamWidth::GREEDY);
    for frames in [350, 1, 0] {
        let mut heard = 0;
        first
            .run(&sound(frames), || heard += 1)
            .expect("nothing stops it");
        assert_eq!(heard, 1);
    }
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
    assert_eq!(none.work(), crate::Work::default());
    let bad = TranscribeOptions {
        language: "yue".parse().expect("a language of newer models"),
        ..good
    };
    assert!(matches!(
        engine.prepare_preview_options(PreviewOptions::from(&bad)),
        Err(Error::Options(_))
    ));
    assert!(matches!(
        engine.prepare_options(bad),
        Err(Error::Options(_))
    ));
}

#[test]
fn a_panicking_cancel_check_leaves_the_engine_usable() {
    let engine = engine(2);
    let options = engine.prepare_options(options(FIT)).expect("options");
    let samples = sound(60);
    let run = |cancel: Cancel<'_>| {
        engine
            .transcribe(&samples, &options, cancel)
            .expect("not cancelled")
    };
    let asked = Cell::new(0);
    let count = || {
        asked.set(asked.get() + 1);
        false
    };
    let expected = run(Cancel::when(&count));
    let questions = asked.get();
    assert!(questions > 10, "{questions}");
    for question in 1..=questions {
        asked.set(0);
        let panics = || {
            count();
            if asked.get() == question {
                panic!("cancel check");
            }
            false
        };
        let result =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| run(Cancel::when(&panics))));
        let payload = result.expect_err("it was asked as often as before");
        assert_eq!(payload.downcast_ref::<&str>(), Some(&"cancel check"));
        assert_eq!(run(Cancel::never()), expected);
    }
}

/// Each question waits for another thread to transcribe a part of the same clip on the same engine.
#[test]
fn the_caller_can_wait_for_another_caller_at_every_question() {
    use std::sync::{Arc, mpsc};
    use std::time::Duration;

    let engine = Arc::new(engine(2));
    let options = engine.prepare_options(options(FIT)).expect("options");
    let options = Arc::new(options);
    let mut clip = GrowingClip::default();
    clip.append(&sound(60));
    let clip = Arc::new(clip);
    let len = clip.samples().len();
    let [whole, part] = [0..len, len / 4..len].map(|range| {
        let samples = &clip.samples()[range];
        engine
            .transcribe(samples, &options, Cancel::never())
            .expect("alone")
    });
    let asked = Cell::new(0);
    let wait = || {
        asked.set(asked.get() + 1);
        let (send, done) = mpsc::sync_channel(1);
        let (engine, clip) = (Arc::clone(&engine), Arc::clone(&clip));
        let options = Arc::clone(&options);
        // Not in a scope, which would wait for the thread also after a failure. Here the
        // panic lets go of whatever the thread waits for.
        std::thread::spawn(move || {
            let report = engine.transcribe_range(&clip, len / 4..len, &options, Cancel::never());
            drop(send.send(report.expect("the other caller")));
        });
        let report = done
            .recv_timeout(Duration::from_secs(20))
            .expect("the other caller waits for something this one holds");
        assert_eq!(report.transcript, part.transcript);
        false
    };
    let report = engine
        .transcribe_range(&clip, 0..len, &options, Cancel::when(&wait))
        .expect("nobody stops it");
    assert_eq!(report.transcript, whole.transcript);
    assert!(asked.get() > 10, "{}", asked.get());
}

#[test]
fn overlapping_calls_can_both_return_their_workspace() {
    let engine = engine(2);
    let options = engine.prepare_options(options(FIT)).expect("options");
    let samples = sound(60);
    let run = |audio: &[f32], cancel| engine.transcribe(audio, &options, cancel).expect("clip");
    let outer = run(&samples, Cancel::never());
    let shorter = &samples[samples.len() / 2..];
    let inner = run(shorter, Cancel::never());

    // Wait until the outer call has taken the warm workspace. The nested call
    // has to allocate its own and returns it before the outer one finishes.
    let nested = Cell::new(false);
    let overlap = || {
        if !nested.get() && engine.spare.try_lock().expect("unlocked").is_none() {
            nested.set(true);
            assert_eq!(run(shorter, Cancel::never()), inner);
        }
        false
    };
    assert_eq!(run(&samples, Cancel::when(&overlap)), outer);
    assert!(nested.get());
    assert_eq!(run(shorter, Cancel::never()), inner);
}

/// The normal run starts first and is far from done when the urgent one comes.
#[test]
fn an_urgent_run_ends_before_one_that_is_under_way() {
    use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
    use std::sync::mpsc;

    let engine = engine(2);
    let options = engine.prepare_options(options(FIT)).expect("options");
    let samples = sound(60);
    let run = |run: Run<'_>| engine.transcribe(&samples, &options, run).expect("clip");
    let expected = run(Cancel::never().into());
    let (started, wait) = mpsc::sync_channel(1);
    let urgent_asked = AtomicUsize::new(0);
    let asked = Cell::new(0);
    let seen_last = Cell::new(0);
    std::thread::scope(|scope| {
        let (run, urgent_asked) = (&run, &urgent_asked);
        let urgent = scope.spawn(move || {
            wait.recv().expect("started");
            let question = || {
                urgent_asked.fetch_add(1, SeqCst);
                false
            };
            run(Run::urgent(Cancel::when(&question)))
        });
        let question = || {
            asked.set(asked.get() + 1);
            if asked.get() == 2 {
                started.send(()).expect("it waits");
                // It may even be over before this thread looks.
                let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
                while engine.turns.runs() < 2 && urgent_asked.load(SeqCst) == 0 {
                    assert!(std::time::Instant::now() < deadline, "it never came");
                    std::thread::yield_now();
                }
            }
            seen_last.set(urgent_asked.load(SeqCst));
            false
        };
        assert_eq!(run(Cancel::when(&question).into()), expected);
        assert_eq!(urgent.join().expect("no panic"), expected);
    });
    assert!(asked.get() > 10);
    // Had they taken turns, the one that was ahead would have asked its last question first.
    assert_eq!(seen_last.get(), urgent_asked.into_inner());
}

#[test]
fn an_engine_and_a_clip_can_be_shared_between_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<Engine>();
    shared::<GrowingClip>();
}

#[cfg(feature = "bench")]
#[test]
fn repeated_mel_requests_and_projection_trace() {
    let engine = engine(2);
    let samples = sound(157);
    let length = ContextLength::try_from(101usize).expect("positions");
    let cases = spectrogram(&engine, &samples, length).expect("spectrogram");
    assert_eq!(cases.len(), 4);
    for [a, b] in cases.as_chunks::<2>().0 {
        assert!(!a.repeated && b.repeated);
        assert_eq!(a.samples, b.samples);
        assert_eq!(a.reused + a.computed, b.reused + b.computed);
        assert!(a.reused < b.reused);
        assert_eq!(a.copy_read, (a.reused + a.computed) * a.bins * 4);
        assert_eq!(b.copy_written, 202 * b.bins * 4);
    }
    let options = engine.prepare_options(options(fixed())).expect("options");
    for cold in [true, false] {
        let (result, trace) =
            crate::bench::observe(true, |cancel| engine.transcribe(&samples, &options, cancel));
        result.expect("never cancelled");
        assert!(trace.checks > 1);
        assert_eq!(trace.projections.first().map(|p| p.0), Some(cold));
        assert!(!trace.bands.is_empty());
    }
}
