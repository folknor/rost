use std::cell::Cell;
use std::f64::consts::PI;

use super::*;
use crate::error::Error;
use crate::reference::compute;

/// Samples in 30 s.
const WINDOW: usize = 480_000;

#[test]
fn windows_end_in_silence() {
    let mel = Mel::new(2, Frames::new(2), -1.5, vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    assert_eq!(
        (mel.audio_frames(), mel.stored_frames()),
        (Frames::new(2), Frames::new(3))
    );
    let window = |first: usize, frames: usize| {
        let mut out = vec![0.0; frames * mel.bins()];
        mel.after(Frames::new(first)).copy_to(&mut out);
        out
    };
    assert_eq!(window(0, 2), [1.0, 2.0, 3.0, 4.0]);
    assert_eq!(window(2, 2), [5.0, 6.0, -1.5, -1.5]);
    assert_eq!(window(9, 1), [-1.5, -1.5]);
    assert_eq!(window(usize::MAX / 2 + 1, 1), [-1.5, -1.5]);
}

/// Triangles over all frequencies, both ends included, and one filter that is all zeros.
fn filters() -> MelFilters {
    let bins = 7u16;
    let weights = (0..bins)
        .flat_map(|bin| {
            (0..=200u16).map(move |k| (1.0 - f32::from(k.abs_diff(40 * bin)) / 40.0).max(0.0))
        })
        .collect();
    MelFilters::new(bins.into(), FREQUENCIES, weights).expect("valid filters")
}

fn mel_of(samples: &[f32]) -> Mel {
    log_mel(&filters(), &compute(4), samples, Cancel::never()).expect("a spectrogram")
}

/// Numbers from -1 to 1 that look random and are always the same.
fn noise(count: usize) -> Vec<f32> {
    crate::stimulus::noise(count, 1)
}

/// The definition, with 30 s of actual zeros after the clip and a plain Fourier sum.
fn by_definition(filters: &MelFilters, samples: &[f32]) -> Vec<f64> {
    let mut clip: Vec<f64> = samples.iter().copied().map(f64::from).collect();
    clip.resize(samples.len() + WINDOW + HALF, 0.0);
    let mut padded: Vec<f64> = clip[1..=HALF].iter().rev().copied().collect();
    padded.append(&mut clip);

    let turn = |i: u32| 2.0 * PI * f64::from(i) / 400.0;
    let (cos, sin): (Vec<f64>, Vec<f64>) = (0..400).map(|i| (turn(i).cos(), turn(i).sin())).unzip();
    let mut mel = Vec::new();
    for frame in 0..(samples.len() + WINDOW) / SAMPLES_PER_FRAME {
        let frame = &padded[frame * SAMPLES_PER_FRAME..][..FFT_SIZE];
        if frame.iter().all(|&x| x.abs() <= 0.0) {
            mel.resize(mel.len() + filters.bins(), -10.0);
            continue;
        }
        let power: Vec<f64> = (0..FREQUENCIES)
            .map(|k| {
                let (mut re, mut im) = (0.0, 0.0);
                for (i, x) in frame.iter().enumerate() {
                    let x = x * 0.5 * (1.0 - cos[i]);
                    re += x * cos[i * k % FFT_SIZE];
                    im -= x * sin[i * k % FFT_SIZE];
                }
                re * re + im * im
            })
            .collect();
        for weights in filters.weights().as_chunks::<FREQUENCIES>().0 {
            let products = weights.iter().zip(&power).map(|(&w, p)| f64::from(w) * p);
            mel.push(products.sum::<f64>().max(1e-10).log10());
        }
    }
    let max = mel.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for x in &mut mel {
        *x = (x.max(max - 8.0) + 4.0) / 4.0;
    }
    mel
}

#[test]
fn any_length_matches_the_definition() {
    let noise = noise(WINDOW + 1234);
    let short = [
        0, 1, 2, 39, 40, 41, 120, 121, 159, 160, 161, 199, 200, 201, 202, 399, 400, 401, 5000,
    ];
    for length in short.into_iter().chain([WINDOW, WINDOW + 1234]) {
        // A loud start and a quiet end, so that some of it falls below the range.
        let samples: Vec<f32> = noise[..length]
            .iter()
            .enumerate()
            .map(|(i, x)| if i < 1000 { *x } else { x * 1e-4 })
            .collect();
        let mel = mel_of(&samples);
        assert_eq!(mel.audio_frames(), Frames::whole_in(length));
        let expected = by_definition(&filters(), &samples);
        let mut got = vec![0.0; expected.len()];
        mel.after(Frames::ZERO).copy_to(&mut got);
        for (i, (&got, expected)) in got.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(got) - expected).abs() < 1e-5,
                "{length} samples, value {i}: {got} is not {expected}"
            );
        }
    }
}

#[test]
fn a_section_keeps_the_scale_but_excludes_neighbouring_frames() {
    let mel = Mel::new(1, Frames::new(5), -1.0, vec![1., 2., 3., 4., 5., 6.]);
    let mut values = [0.; 4];
    let section = |start, end| mel.section(Frames::new(start)..Frames::new(end));
    section(1, 3).copy_to(&mut values);
    assert_eq!(values, [2., 3., -1., -1.]);
    section(3, 5).copy_to(&mut values);
    assert_eq!(values, [4., 5., 6., -1.]);
}

#[test]
fn the_loudest_point_of_the_whole_clip_counts() {
    let mut samples = noise(WINDOW + 8000);
    for x in &mut samples {
        *x *= 1e-3;
    }
    let quiet = mel_of(&samples);
    samples[WINDOW + 4000] = 1000.0;
    let loud = mel_of(&samples);
    let first = |mel: &Mel| {
        let mut out = vec![0.0; mel.bins()];
        mel.after(Frames::ZERO).copy_to(&mut out);
        out[0]
    };
    assert!(first(&loud) > first(&quiet) + 0.1);
}

#[test]
fn sound_at_the_end_of_30_s_reaches_the_frames_after() {
    let mut samples = vec![0.0; WINDOW];
    samples[WINDOW - 1] = 1.0;
    let mel = mel_of(&samples);
    let expected = by_definition(&filters(), &samples);
    let mut got = vec![0.0; 4 * mel.bins()];
    mel.after(Frames::new(2999)).copy_to(&mut got);
    for (&got, expected) in got.iter().zip(&expected[2999 * mel.bins()..]) {
        assert!((f64::from(got) - expected).abs() < 1e-5);
    }
    let loudest = |frame: usize| {
        let row = &got[frame * mel.bins()..][..mel.bins()];
        row.iter().copied().fold(f32::NEG_INFINITY, f32::max)
    };
    assert!(loudest(1) > loudest(0) && loudest(2) > mel.silence);
    assert!((loudest(3) - mel.silence).abs() <= 0.0);
}

#[test]
fn every_section_has_its_own_edges_and_peak() {
    let compute = compute(3);
    let filters = filters();
    let mut audio = noise(12137);
    for x in &mut audio[..8000] {
        *x *= 1e-6;
    }
    audio[4000] = f32::NAN;
    audio[8031] = 999.0;
    let mut stream = Spectrogram::default();
    let cancel = Cancel::never();
    let check = |stream: &Spectrogram, range: std::ops::Range<usize>, filters: &MelFilters| {
        let section = stream
            .section(range.clone(), filters, &compute, cancel)
            .expect("section");
        let samples = &audio[range];
        // By their bits, since one of the samples is not a number.
        let bits = |samples: &[f32]| samples.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(section.samples), bits(samples));
        let (got, work) = (section.mel, section.work);
        let fresh = log_mel(filters, &compute, samples, cancel).expect("fresh");
        assert_eq!(
            work.reused_frames + work.computed_frames,
            fresh.stored_frames().get()
        );
        assert_eq!(got.audio_frames, fresh.audio_frames);
        assert_eq!(got.silence.to_bits(), fresh.silence.to_bits());
        assert!(
            got.data
                .iter()
                .map(|x| x.to_bits())
                .eq(fresh.data.iter().map(|x| x.to_bits()))
        );
        work.reused_frames
    };
    for end in [
        0,
        1,
        199,
        200,
        201,
        359,
        360,
        361,
        1000,
        7879,
        8031,
        8032,
        8210,
        audio.len(),
    ] {
        stream.append(&audio[stream.samples().len()..end]);
        check(&stream, 0..end, &filters);
    }
    // A late peak must not raise the floor of an earlier candidate.
    assert_eq!(check(&stream, 0..8000, &filters), 49);
    for end in 8000..8160 {
        check(&stream, 0..end, &filters);
    }
    // A detector frame is 512 samples, off the 160-sample mel grid.
    assert_eq!(check(&stream, 512..5000, &filters), 0);
    assert!(check(&stream, 512..10000, &filters) > 0);
    let filters = MelFilters::new(
        filters.bins(),
        FREQUENCIES,
        vec![0.0; filters.weights().len()],
    )
    .expect("valid filters");
    assert_eq!(check(&stream, 512..10000, &filters), 0);
}

#[test]
fn cancelled_growth_does_not_publish_unfinished_frames() {
    let compute = compute(2);
    let filters = filters();
    let samples = noise(WINDOW + 1234);
    for limit in 1..=4 {
        let mut stream = Spectrogram::default();
        stream.append(&samples);
        let asked = Cell::new(0);
        let stop = || asked.replace(asked.get() + 1) == limit;
        let section = |cancel| stream.section(0..samples.len(), &filters, &compute, cancel);
        assert!(matches!(
            section(Cancel::when(&stop)),
            Err(Error::Cancelled)
        ));
        let resumed = section(Cancel::never()).expect("resumed");
        assert_eq!(resumed.mel, mel_of(&samples));
    }
}

#[test]
fn a_panicking_caller_leaves_the_frames_that_were_complete() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let compute = compute(2);
    let filters = filters();
    let samples = noise(4000);
    // Whole windows that end at 2000 samples, and at 4000.
    let (early, late) = (12, 24);
    // At the start, before the only batch, and before scaling, when the frames are published.
    for (question, reused) in [(0, early), (1, early), (2, late)] {
        let mut stream = Spectrogram::default();
        stream.append(&samples);
        let section = |end, cancel| {
            stream
                .section(0..end, &filters, &compute, cancel)
                .expect("section")
        };
        section(2000, Cancel::never());
        let asked = Cell::new(0);
        let interrupt = || {
            assert!(stream.cache.try_lock().is_ok(), "asked under the lock");
            assert_ne!(asked.replace(asked.get() + 1), question, "interrupt");
            false
        };
        let interrupted = AssertUnwindSafe(|| section(4000, Cancel::when(&interrupt)));
        assert!(catch_unwind(interrupted).is_err());
        assert_eq!(asked.get(), question + 1, "it stopped at another assertion");
        let next = section(4000, Cancel::never());
        assert_eq!(next.mel, mel_of(&samples));
        assert_eq!(next.work.reused_frames, reused);
    }
}

/// The other reader works while the first is asked whether to stop, so their order is fixed.
#[test]
fn readers_at_the_same_time_keep_their_own_result_and_the_longest_prefix() {
    let compute = compute(2);
    let filters = filters();
    let samples = noise(4000);
    let mut stream = Spectrogram::default();
    stream.append(&samples);
    let section = |range: Range<usize>, cancel: Cancel<'_>| {
        let found = stream
            .section(range.clone(), &filters, &compute, cancel)
            .expect("section");
        assert_eq!(found.mel, mel_of(&samples[range]));
        found.work.reused_frames
    };
    let during = |other: &(dyn Fn() + Sync), range| {
        let asked = Cell::new(0);
        let meanwhile = || {
            // The second question comes after the first look at the cache.
            if asked.replace(asked.get() + 1) == 1 {
                // The scope would otherwise wait for a thread that waits for this one.
                assert!(stream.cache.try_lock().is_ok(), "asked under the lock");
                std::thread::scope(|scope| {
                    scope.spawn(other);
                });
            }
            false
        };
        section(range, Cancel::when(&meanwhile))
    };
    let never = Cancel::never;

    assert_eq!(section(0..1000, never()), 0);
    let longer = || assert_eq!(section(0..4000, never()), 6);
    assert_eq!(during(&longer, 0..2000), 6);
    assert_eq!(section(0..4000, never()), 24);

    // Another start takes over the cache. A reader with nothing to add does not take it back.
    let elsewhere = || assert_eq!(section(512..4000, never()), 0);
    assert_eq!(during(&elsewhere, 0..4000), 24);
    assert_eq!(section(512..4000, never()), 21);
    // With two new starts it goes to the reader that ends last.
    let beginning = || assert_eq!(section(0..4000, never()), 0);
    assert_eq!(during(&beginning, 1024..4000), 0);
    assert_eq!(section(1024..4000, never()), 18);
}

#[test]
fn threads_do_not_change_the_result() {
    let samples = noise(WINDOW + 777);
    let with = |threads| {
        let mel = log_mel(&filters(), &compute(threads), &samples, Cancel::never())
            .expect("a spectrogram");
        let values = mel.data.iter().chain([&mel.silence]);
        values.map(|x| x.to_bits()).collect::<Vec<_>>()
    };
    assert!(with(1) == with(5));
}

#[test]
fn no_sample_gives_a_value_that_is_not_finite() {
    let mut samples = noise(2000);
    samples[700..703].fill(0.0);
    let zeros = mel_of(&samples);
    samples[700..703].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
    assert_eq!(mel_of(&samples), zeros);

    samples.fill(f32::MAX);
    let mel = mel_of(&samples);
    assert!(mel.silence.is_finite() && mel.data.iter().all(|x| x.is_finite()));
}

#[test]
fn impossible_filters_are_refused() {
    use crate::error::MelFilterError;

    let filters = filters();
    for weight in [f32::NAN, f32::INFINITY, -1.0] {
        let mut weights = filters.weights().to_vec();
        weights[3] = weight;
        assert!(matches!(
            MelFilters::new(filters.bins(), FREQUENCIES, weights),
            Err(MelFilterError::Weight { index: 3, .. })
        ));
    }
    for (bins, frequencies) in [(8, FREQUENCIES), (FREQUENCIES, 7), (0, FREQUENCIES)] {
        assert!(matches!(
            MelFilters::new(bins, frequencies, filters.weights().to_vec()),
            Err(MelFilterError::Shape { .. })
        ));
    }
}

#[test]
fn the_caller_can_stop_it_at_any_point() {
    let samples = vec![0.0; 2 * WINDOW];
    let compute = compute(2);
    let run = |allowed: usize| {
        let asked = Cell::new(0);
        let stop = || {
            asked.set(asked.get() + 1);
            asked.get() > allowed
        };
        let result = log_mel(&filters(), &compute, &samples, Cancel::when(&stop));
        (asked.get(), result)
    };
    let (questions, result) = run(usize::MAX);
    // Once at the start and before each batch of transforms and of scaling.
    assert!(result.is_ok());
    assert_eq!(
        questions,
        1 + 2 * stored_frames(samples.len()).div_ceil(BATCH_FRAMES)
    );
    for allowed in 0..questions {
        assert!(matches!(run(allowed), (_, Err(Error::Cancelled))));
    }
}

#[test]
fn forked_clips_share_only_the_original_stable_frames() {
    let compute = compute(1);
    let filters = filters();
    let read = |stream: &Spectrogram| {
        let samples = stream.samples();
        let section = stream
            .section(0..samples.len(), &filters, &compute, Cancel::never())
            .expect("section");
        assert_eq!(section.mel, mel_of(samples));
        section.work.reused_frames
    };
    let mut original = Spectrogram::default();
    original.append(&noise(2000));
    assert_eq!(read(&original), 0);
    let fork = original.extended(&noise(2000));
    original.append(&[0.0; 2000]);
    assert_eq!(read(&fork), 12);
    assert_eq!(read(&original), 12);
    assert_eq!(read(&fork), 24);
}
