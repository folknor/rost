//! The loop over the windows of a clip.

use super::pause::Power;
use crate::decoding::{DecodedWindow, Window};
use crate::error::Result;
use crate::{AudioContext, Frames, Transcript, WindowReport};

/// A full window can leave just the quiet end of a word or the recording's post-roll
/// to be decoded on its own. Look for an earlier end before decoding either part.
#[derive(Clone, Copy)]
pub(crate) struct TailPolicy {
    pub below: Frames,
    pub force: bool,
    #[cfg(feature = "bench")]
    pub observe_cut: Option<crate::bench::CutObserver>,
}

impl TailPolicy {
    pub(super) const OFF: Self = Self {
        below: Frames::ZERO,
        force: false,
        #[cfg(feature = "bench")]
        observe_cut: None,
    };

    pub(super) const DEFAULT: Self = Self {
        below: Frames::from_secs(1),
        ..Self::OFF
    };

    fn plan(self, window: Window, context: AudioContext, samples: &[f32]) -> Window {
        let tail = window.remaining - window.longest_advance();
        if tail >= self.below
            || !Window::can_start(tail)
            || matches!(context, AudioContext::Fixed(_))
        {
            return window;
        }
        // The last two windows together have just over 30 s. Leave at least 4 s for
        // the last, including activity before the short tail if a pause allows it.
        let power = Power::new(&samples[window.start.samples()..]);
        let centres = Frames::from_secs(20).get()..=Frames::from_secs(26).get();
        let Some(span) = power.quietest(centres, self.force) else {
            return window;
        };
        #[cfg(feature = "bench")]
        if let Some(observe) = self.observe_cut {
            observe(window.start, span, power.depth_db(span));
        }
        Window::new(window.start, context, span)
    }
}

/// What the windows of a clip gave together.
#[derive(Debug, Default)]
pub(super) struct Windows {
    pub transcript: Transcript,
    /// One per window, in order.
    pub reports: Vec<WindowReport>,
}

/// Goes through a clip, and puts the segments of its windows on one clock.
pub(super) fn transcribe_windows(
    samples: &[f32],
    context: AudioContext,
    policy: TailPolicy,
    mut transcribe: impl FnMut(Window) -> Result<DecodedWindow>,
) -> Result<Windows> {
    let frames = Frames::whole_in(samples.len());
    let mut windows = Windows::default();
    let mut start = Frames::ZERO;
    let mut seen = Frames::ZERO;
    while let Some(window) = Window::starting_at(start, frames, context) {
        // A shorter advance leaves the unfinished audio for a fresh plan on the next turn.
        let window = policy.plan(window, context, samples);
        let end = start + window.longest_advance();
        // An unfinished segment can move the next start back into audio already encoded.
        // With small and medium q5_0, the transcribe bench's long and npsc-long clips
        // each took two windows with zero overlap. Advancing farther could drop speech.
        let overlap = seen.min(end).saturating_sub(start);
        seen = seen.max(end);
        let decoded = transcribe(window)?;
        // Anything else would repeat audio for ever, skip some, or run past the end.
        assert!(decoded.advance > Frames::ZERO && decoded.advance <= window.longest_advance());
        windows
            .transcript
            .segments
            .extend(decoded.segments.into_iter().map(|s| s.on_clip(start)));
        windows.reports.push(WindowReport {
            overlap_frames: overlap.get(),
            ..decoded.report
        });
        start += decoded.advance;
    }
    Ok(windows)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::Error;
    use crate::report::WindowSegment;
    use crate::{ContextLength, Positions, SAMPLES_PER_FRAME};

    fn fixed() -> AudioContext {
        AudioContext::Fixed(50.try_into().expect("positions"))
    }

    const FIT: AudioContext = AudioContext::Fit {
        margin: Positions::new(5),
        minimum: None,
    };

    /// What a scripted window gives: its segments in frames from its start, and its advance.
    type Scripted<'a> = (&'a [(usize, usize, &'a str)], usize);

    /// The windows that were asked for, as first frame, frames encoded and frames remaining, and the
    /// segments of the clip in frames.
    type Asked = (Vec<(usize, usize, usize)>, Vec<(u128, u128, String)>);

    /// A window without text.
    fn silent(advance: Frames) -> DecodedWindow {
        DecodedWindow {
            report: WindowReport::default(),
            segments: Vec::new(),
            tokens: Vec::new(),
            advance,
        }
    }

    fn scripted(frames: usize, context: AudioContext, script: &[Scripted<'_>]) -> Asked {
        let samples = vec![0.; Frames::new(frames).samples()];
        scripted_on(&samples, context, TailPolicy::DEFAULT, script)
    }

    fn scripted_on(
        samples: &[f32],
        context: AudioContext,
        policy: TailPolicy,
        script: &[Scripted<'_>],
    ) -> Asked {
        let mut asked = Vec::new();
        let windows = transcribe_windows(samples, context, policy, |window| {
            let (segments, advance) = script[asked.len()];
            asked.push((
                window.start.get(),
                window.length.frames().get(),
                window.remaining.get(),
            ));
            let segments = segments.iter().map(|&(start, end, text)| WindowSegment {
                start: Frames::new(start),
                end: Frames::new(end),
                text: text.to_owned(),
                no_speech_prob: 0.0,
                avg_logprob: 0.0,
            });
            Ok(DecodedWindow {
                segments: segments.collect(),
                ..silent(Frames::new(advance))
            })
        })
        .expect("it decodes");
        assert_eq!(asked.len(), script.len(), "windows");
        assert_eq!(windows.reports.len(), script.len(), "reports");
        let frames = |time: std::time::Duration| time.as_millis() / 10;
        let segments = windows.transcript.segments.into_iter();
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
            (&[], 2971),
            (&[(2, 30, " d")], 30),
        ];
        let (asked, segments) = scripted(3141, FIT, &script);
        assert_eq!(
            asked,
            [
                (0, 3000, 3141),
                (40, 3000, 3101),
                (140, 3000, 3001),
                (3111, 40, 30)
            ]
        );
        let expected = [
            (0, 20, " a"),
            (24, 40, " b"),
            (60, 100, " c"),
            (3113, 3141, " d"),
        ];
        assert_eq!(segments, expected.map(|(a, b, t)| (a, b, t.to_owned())));
    }

    #[test]
    fn ten_frames_are_too_short_for_a_window() {
        for frames in 0..=10 {
            assert_eq!(scripted(frames, FIT, &[]), (Vec::new(), Vec::new()));
            let (asked, _) = scripted(100 + frames, fixed(), &[(&[], 100)]);
            assert_eq!(asked, [(0, 100, 100 + frames)]);
        }
        assert_eq!(scripted(11, FIT, &[(&[], 11)]).0, [(0, 22, 11)]);
        let two = scripted(111, fixed(), &[(&[], 100), (&[], 11)]).0;
        assert_eq!(two, [(0, 100, 111), (100, 100, 11)]);
    }

    #[test]
    fn a_window_that_fails_ends_the_transcription() {
        let mut windows = 0;
        let samples = sound(3025, &[2400]);
        let result = transcribe_windows(&samples, FIT, TailPolicy::DEFAULT, |window| {
            windows += 1;
            if windows == 2 {
                assert_eq!(window.start, Frames::new(2400));
                return Err(Error::Cancelled);
            }
            Ok(silent(window.longest_advance()))
        });
        assert!(matches!(result, Err(Error::Cancelled)));
        assert_eq!(windows, 2);
    }

    #[test]
    fn overlap_counts_real_frames_seen_again_but_never_silence() {
        // The third window hears some frames for the third time, and ends in silence.
        let mut advances = [20, 20, 60, 15].map(Frames::new).into_iter();
        let samples = vec![0.; Frames::new(115).samples()];
        let windows = transcribe_windows(&samples, fixed(), TailPolicy::DEFAULT, |_| {
            Ok(silent(advances.next().expect("four windows")))
        })
        .expect("windows");
        let overlaps: Vec<_> = windows.reports.iter().map(|r| r.overlap_frames).collect();
        assert_eq!(overlaps, [0, 80, 75, 15]);
    }

    /// Alternating levels with one exact 200 ms gap at each requested centre.
    fn sound(frames: usize, gaps: &[usize]) -> Vec<f32> {
        let mut samples: Vec<_> = (0..frames)
            .flat_map(|i| [if i.is_multiple_of(2) { 0.1 } else { 0.01 }; SAMPLES_PER_FRAME])
            .collect();
        for &i in gaps {
            samples[(i - 10) * SAMPLES_PER_FRAME..(i + 10) * SAMPLES_PER_FRAME].fill(0.);
        }
        samples
    }

    fn first(samples: &[f32], context: AudioContext, policy: TailPolicy) -> Window {
        let window = Window::new(Frames::ZERO, context, Frames::whole_in(samples.len()));
        policy.plan(window, context, samples)
    }

    #[test]
    fn only_tails_that_get_a_window_and_fall_below_the_threshold_move_the_boundary() {
        let samples = sound(3301, &[2400]);
        for limit in [50, 100, 300] {
            for force in [false, true] {
                let policy = TailPolicy {
                    below: Frames::new(limit),
                    force,
                    #[cfg(feature = "bench")]
                    observe_cut: None,
                };
                for tail in (0..=11).chain([25, limit - 1, limit, limit + 1]) {
                    let clip = &samples[..Frames::new(3000 + tail).samples()];
                    let expected = if tail > 10 && tail < limit {
                        2400
                    } else {
                        3000
                    };
                    for context in [FIT, AudioContext::Full] {
                        let window = first(clip, context, policy);
                        assert_eq!(window.longest_advance().get(), expected);
                        assert_eq!(window.length, context.length(window.remaining));
                    }
                }
            }
        }
        let clip = &samples[..Frames::new(3025).samples()];
        for context in [fixed(), AudioContext::Fixed(ContextLength::FULL)] {
            let window = first(clip, context, TailPolicy::DEFAULT);
            assert_eq!(window.remaining.get(), 3025);
        }
        assert_eq!(first(clip, FIT, TailPolicy::OFF).remaining.get(), 3025);
    }

    #[test]
    fn quietest_point_needs_a_pause_and_activity_on_both_sides_unless_forced() {
        let span = |samples: &[f32], policy| first(samples, FIT, policy).longest_advance().get();
        let normal = TailPolicy::DEFAULT;
        let force = TailPolicy {
            force: true,
            ..normal
        };
        let mut samples = sound(3025, &[]);
        // A dip at 23 s is the quietest place but less than 10 dB down.
        for x in &mut samples[2290 * SAMPLES_PER_FRAME..2310 * SAMPLES_PER_FRAME] {
            *x *= 0.5;
        }
        assert_eq!(span(&samples, normal), 3000);
        assert_eq!(span(&samples, force), 2300);
        for mute in [0..2400, 2400..3025] {
            let mut samples = sound(3025, &[2400]);
            samples[mute.start * SAMPLES_PER_FRAME..mute.end * SAMPLES_PER_FRAME].fill(0.);
            assert_eq!(span(&samples, normal), 3000);
        }
        assert_eq!(span(&sound(3025, &[1900, 2600, 2700]), normal), 2600);
        assert_eq!(span(&sound(3025, &[2000, 2600]), normal), 2000);
    }

    #[cfg(feature = "bench")]
    #[test]
    fn cut_depth_is_relative_to_loud_frames_in_the_remaining_audio() {
        use std::cell::Cell;

        thread_local! {
            static DEPTH: Cell<Option<f32>> = const { Cell::new(None) };
        }
        let policy = TailPolicy {
            observe_cut: Some(|start, span, depth| {
                assert_eq!(start, Frames::ZERO);
                assert_eq!(span, Frames::from_secs(24));
                DEPTH.set(depth);
            }),
            ..TailPolicy::DEFAULT
        };
        let mut samples = sound(3025, &[2400]);
        first(&samples, FIT, policy);
        assert!(DEPTH.take().expect("silent pause").is_infinite());
        // The loud frames have amplitude 0.1, twenty times that in the pause.
        samples[2390 * SAMPLES_PER_FRAME..2410 * SAMPLES_PER_FRAME].fill(0.005);
        first(&samples, FIT, policy);
        let depth = DEPTH.take().expect("measurable pause");
        assert!((depth - 26.0206).abs() < 0.001, "{depth} dB");
    }

    #[test]
    fn only_the_last_two_windows_share_the_tail_on_one_clock() {
        let mut samples = sound(6025, &[2400, 5401]);
        samples.extend([0.; 96]); // 60.256 s, including a partial mel frame.
        let script: [Scripted<'_>; 3] = [
            (&[(0, 3000, " a")], 3000),
            (&[(0, 2401, " b")], 2401),
            (&[(0, 624, " c")], 624),
        ];
        let (asked, text) = scripted_on(&samples, FIT, TailPolicy::DEFAULT, &script);
        assert_eq!(
            asked,
            [(0, 3000, 6025), (3000, 2412, 2401), (5401, 634, 624)]
        );
        let expected = [(0, 3000, " a"), (3000, 5401, " b"), (5401, 6025, " c")];
        assert_eq!(text, expected.map(|(a, b, t)| (a, b, t.to_owned())));
        let baseline = scripted_on(
            &samples,
            FIT,
            TailPolicy::OFF,
            &[(&[], 3000), (&[], 3000), (&[], 25)],
        );
        assert_eq!(
            baseline.0,
            [(0, 3000, 6025), (3000, 3000, 3025), (6000, 36, 25)]
        );
    }

    #[test]
    fn a_short_tail_created_by_the_decoder_is_still_decoded() {
        // Exactly 60 s. No cut was planned, but the second window left 12 frames.
        let samples = sound(6000, &[2400, 5400]);
        let script: [Scripted<'_>; 3] = [
            (&[], 3000),
            (&[(0, 2988, " a")], 2988),
            (&[(0, 12, " b")], 12),
        ];
        let (asked, text) = scripted_on(&samples, FIT, TailPolicy::DEFAULT, &script);
        assert_eq!(asked, [(0, 3000, 6000), (3000, 3000, 3000), (5988, 22, 12)]);
        assert_eq!(
            text,
            [(3000, 5988, " a".to_owned()), (5988, 6000, " b".to_owned())]
        );
    }

    #[test]
    fn an_unfinished_segment_before_the_cut_reopens_the_entire_suffix() {
        let samples = sound(3025, &[2401]);
        let mut asked = Vec::new();
        let windows = transcribe_windows(&samples, FIT, TailPolicy::DEFAULT, |window| {
            asked.push((window.start.get(), window.remaining.get()));
            if window.start == Frames::ZERO {
                // End timestamps use the local cut, including rounding to positions.
                assert_eq!(window.first_clip_end(), Positions::new(1196));
                Ok(silent(Frames::new(2300)))
            } else {
                Ok(silent(window.longest_advance()))
            }
        })
        .expect("it decodes");
        assert_eq!(asked, [(0, 2401), (2300, 725)]);
        assert_eq!(windows.reports[1].overlap_frames, 101);
    }
}
