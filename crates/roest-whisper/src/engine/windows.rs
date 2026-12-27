//! The loop over the windows of a clip.

use super::pause::Power;
use crate::cancel::Cancel;
use crate::decoding::{DecodedWindow, Window};
use crate::error::Result;
use crate::{AudioContext, Frames, Recovery, Segment, TranscriptionReport, WindowReport};

/// A full window can leave just the quiet end of a word or the recording's post-roll
/// to be decoded on its own. Look for an earlier end before decoding either part.
#[derive(Clone, Copy)]
pub(crate) struct TailPolicy {
    pub below: Frames,
    pub force: bool,
}

impl TailPolicy {
    pub(super) const OFF: Self = Self {
        below: Frames::ZERO,
        force: false,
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
        Window::new(window.start, context, span)
    }
}

/// A window that was gone through, and where its part of the results ends.
#[derive(Clone, Copy, Debug)]
pub(super) struct Step {
    window: Window,
    advance: Frames,
    /// How many segments the transcript had after it.
    segments: usize,
}

/// What the windows of a clip gave together.
#[derive(Debug, Default)]
pub(super) struct Windows {
    pub report: TranscriptionReport,
    /// One per window, as in the report.
    pub steps: Vec<Step>,
}

/// What another attempt with the same input and search gave in its own audio context.
#[derive(Clone, Copy)]
pub(super) struct Earlier<'a> {
    pub windows: &'a Windows,
    pub context: AudioContext,
}

impl Earlier<'_> {
    /// Which of its steps gives what decoding `window` in `context` would.
    ///
    /// The search of a window depends on nothing else, and neither does the choice to try it
    /// again in two parts. But the parts are shorter, so their length can still differ. Such a
    /// window is decoded again whole, since the text from before the parts is not kept.
    fn find(self, window: Window, context: AudioContext) -> Option<usize> {
        let steps = &self.windows.steps;
        // Every window starts after the one before it.
        let i = steps
            .binary_search_by_key(&window.start, |step| step.window.start)
            .ok()?;
        let whole = self.windows.report.windows[i].recovery == Recovery::NotAttempted;
        (steps[i].window == window && (whole || self.context.always_as(context))).then_some(i)
    }
}

/// Goes through a clip, and puts the segments of its windows on one clock.
pub(super) struct Walk<'a> {
    samples: &'a [f32],
    context: AudioContext,
    policy: TailPolicy,
    /// Where the next window starts.
    start: Frames,
    /// How far any window reached.
    seen: Frames,
    done: Windows,
}

impl<'a> Walk<'a> {
    pub fn new(samples: &'a [f32], context: AudioContext, policy: TailPolicy) -> Self {
        Self {
            samples,
            context,
            policy,
            start: Frames::ZERO,
            seen: Frames::ZERO,
            done: Windows::default(),
        }
    }

    /// The next window that has to be decoded, after taking over all before it that `earlier` has.
    /// It stays the next one until its result is there.
    pub fn next(
        &mut self,
        earlier: Option<Earlier<'_>>,
        cancel: Cancel<'_>,
    ) -> Result<Option<Window>> {
        let frames = Frames::whole_in(self.samples.len());
        while let Some(window) = Window::starting_at(self.start, frames, self.context) {
            // A shorter advance leaves the unfinished audio for a fresh plan on the next turn.
            let window = self.policy.plan(window, self.context, self.samples);
            let Some((earlier, i)) =
                earlier.and_then(|e| Some((e.windows, e.find(window, self.context)?)))
            else {
                return Ok(Some(window));
            };
            cancel.check()?;
            #[cfg(feature = "bench")]
            crate::bench::stage("window planning");
            // The two transcripts can have different numbers of segments before this window.
            let from = i.checked_sub(1).map_or(0, |i| earlier.steps[i].segments);
            let Step {
                advance, segments, ..
            } = earlier.steps[i];
            let report = WindowReport {
                reused: true,
                ..earlier.report.windows[i]
            };
            // They are on the clock of the clip already.
            let segments = &earlier.report.transcript.segments[from..segments];
            self.add(window, advance, report, segments.iter().cloned());
        }
        Ok(None)
    }

    /// Goes on to the end of the clip.
    pub fn finish(
        mut self,
        earlier: Option<Earlier<'_>>,
        cancel: Cancel<'_>,
        mut decode: impl FnMut(Window) -> Result<DecodedWindow>,
    ) -> Result<Windows> {
        while let Some(window) = self.next(earlier, cancel)? {
            let decoded = decode(window)?;
            let segments = decoded.segments.into_iter();
            self.add(
                window,
                decoded.advance,
                decoded.report,
                segments.map(|s| s.on_clip(window.start)),
            );
        }
        Ok(self.done)
    }

    fn add(
        &mut self,
        window: Window,
        advance: Frames,
        report: WindowReport,
        segments: impl Iterator<Item = Segment>,
    ) {
        // Anything else would repeat audio for ever, skip some, or run past the end.
        assert!(advance > Frames::ZERO && advance <= window.longest_advance());
        let end = window.start + window.longest_advance();
        // An unfinished segment can move the next start back into audio already encoded.
        // With small and medium q5_0, the transcribe bench's long and npsc-long clips
        // each took two windows with zero overlap. Advancing farther could drop speech.
        let overlap = self.seen.min(end).saturating_sub(window.start);
        self.seen = self.seen.max(end);
        self.start = window.start + advance;
        let Windows {
            report: whole,
            steps,
        } = &mut self.done;
        whole.transcript.segments.extend(segments);
        whole.windows.push(WindowReport {
            overlap_frames: overlap.get(),
            ..report
        });
        steps.push(Step {
            window,
            advance,
            segments: whole.transcript.segments.len(),
        });
    }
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

    fn whole(
        samples: &[f32],
        context: AudioContext,
        decode: impl FnMut(Window) -> Result<DecodedWindow>,
    ) -> Result<Windows> {
        Walk::new(samples, context, TailPolicy::DEFAULT).finish(None, Cancel::never(), decode)
    }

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
        let windows = Walk::new(samples, context, policy)
            .finish(None, Cancel::never(), |window| {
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
        let report = windows.report;
        assert_eq!(report.windows.len(), script.len(), "reports");
        let frames = |time: std::time::Duration| time.as_millis() / 10;
        let segments = report.transcript.segments.into_iter();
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
        let result = whole(&samples, FIT, |window| {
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
        let windows = whole(&samples, fixed(), |_| {
            Ok(silent(advances.next().expect("four windows")))
        })
        .expect("windows");
        let overlaps: Vec<_> = windows
            .report
            .windows
            .iter()
            .map(|r| r.overlap_frames)
            .collect();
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

    #[test]
    fn cut_depth_is_relative_to_loud_frames_in_the_remaining_audio() {
        let depth = |samples: &[f32]| {
            let power = Power::new(samples);
            let cut = Frames::from_secs(24);
            power.depth_db(cut).expect("measurable reference")
        };
        let mut samples = sound(3025, &[2400]);
        assert!(depth(&samples).is_infinite());
        // The loud frames have amplitude 0.1, twenty times that in the pause.
        samples[2390 * SAMPLES_PER_FRAME..2410 * SAMPLES_PER_FRAME].fill(0.005);
        let depth = depth(&samples);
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
        let windows = whole(&samples, FIT, |window| {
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
        assert_eq!(windows.report.windows[1].overlap_frames, 101);
    }

    const FULL: AudioContext = AudioContext::Full;
    const FIXED_FULL: AudioContext = AudioContext::Fixed(ContextLength::FULL);
    /// Fits the audio only in name.
    const WIDE: AudioContext = AudioContext::Fit {
        margin: crate::WINDOW_POSITIONS,
        minimum: None,
    };

    /// Goes through `samples` again after `earlier`. The new windows get `script`.
    fn again(
        samples: &[f32],
        earlier: Earlier<'_>,
        context: AudioContext,
        script: &[(usize, &[&str], Recovery)],
    ) -> Windows {
        let mut script = script.iter();
        let windows = Walk::new(samples, context, TailPolicy::DEFAULT)
            .finish(Some(earlier), Cancel::never(), |_| {
                let &(advance, texts, recovery) = script.next().expect("a window to reuse");
                Ok(spoken(advance, texts, recovery))
            })
            .expect("it decodes");
        assert_eq!(script.len(), 0, "windows not decoded");
        assert_eq!(windows.steps.len(), windows.report.windows.len());
        windows
    }

    fn spoken(advance: usize, texts: &[&str], recovery: Recovery) -> DecodedWindow {
        let segment = |text: &&str| WindowSegment {
            start: Frames::ZERO,
            end: Frames::new(10),
            text: (*text).to_owned(),
            no_speech_prob: 0.0,
            avg_logprob: 0.0,
        };
        DecodedWindow {
            report: WindowReport {
                recovery,
                ..WindowReport::default()
            },
            segments: texts.iter().map(segment).collect(),
            ..silent(Frames::new(advance))
        }
    }

    fn reused(windows: &Windows) -> Vec<bool> {
        windows.report.windows.iter().map(|w| w.reused).collect()
    }

    #[test]
    fn a_window_is_taken_over_only_if_everything_it_depends_on_is_the_same() {
        // The first window has the full context either way, the last 12 frames do not.
        let samples = sound(3000, &[]);
        let nothing = Windows::default();
        let first = |context, recovery| {
            let none = Earlier {
                windows: &nothing,
                context,
            };
            let script: [(usize, &[&str], Recovery); 2] = [
                (2988, &[" a", " b"], recovery),
                (12, &[" c"], Recovery::NotAttempted),
            ];
            again(&samples, none, context, &script)
        };
        let plain = Recovery::NotAttempted;
        // The parts of a window that was tried in two get another length than before.
        for (before, after, recovery, expected) in [
            (FIT, FULL, plain, [true, false]),
            (FIT, FULL, Recovery::UncredibleHalf, [false, false]),
            (FULL, FIT, Recovery::Accepted, [false, false]),
            (FIT, FIT, Recovery::Accepted, [true, true]),
            (WIDE, FULL, Recovery::Accepted, [true, true]),
            (FIXED_FULL, FULL, Recovery::Accepted, [true, true]),
        ] {
            let windows = first(before, recovery);
            let earlier = Earlier {
                windows: &windows,
                context: before,
            };
            let mut script: Vec<(usize, &[&str], Recovery)> = Vec::new();
            if !expected[0] {
                script.push((2988, &[" a", " b"], recovery));
            }
            if !expected[1] {
                script.push((12, &[" d"], plain));
            }
            let second = again(&samples, earlier, after, &script);
            assert_eq!(reused(&second), expected, "{before:?} {after:?}");
            let last = if expected[1] { "c" } else { "d" };
            assert_eq!(second.report.transcript.text(), format!("a b {last}"));
            // The last window covers 12 frames that the first encoded, wherever that was.
            let overlaps: Vec<_> = second
                .report
                .windows
                .iter()
                .map(|w| w.overlap_frames)
                .collect();
            assert_eq!(overlaps, [0, 12]);
            let work = second.report.work();
            let decoded = expected.iter().filter(|reused| !**reused).count();
            assert_eq!(work.windows, decoded);
            assert_eq!(work.overlap_frames, if expected[1] { 0 } else { 12 });
        }
    }

    #[test]
    fn windows_meet_again_after_another_text() {
        // Only the full context ends the first window at the pause. Both then move on to the same
        // place, with different numbers of segments before it.
        let samples = sound(3025, &[2400]);
        let none = Earlier {
            windows: &Windows::default(),
            context: FIXED_FULL,
        };
        let plain = Recovery::NotAttempted;
        let first = again(
            &samples,
            none,
            FIXED_FULL,
            &[
                (2300, &[" a", " b", " c"], plain),
                (725, &[" d", " e"], plain),
            ],
        );
        let earlier = Earlier {
            windows: &first,
            context: FIXED_FULL,
        };
        let second = again(&samples, earlier, FULL, &[(2300, &[" x"], plain)]);
        assert_eq!(reused(&second), [false, true]);
        assert_eq!(second.report.transcript.text(), "x d e");
        assert_eq!(
            second.report.transcript.segments[1..],
            first.report.transcript.segments[3..]
        );
        // What the first window covered differs, and so does the overlap with it.
        let overlap = |windows: &Windows| windows.report.windows[1].overlap_frames;
        assert_eq!((overlap(&first), overlap(&second)), (700, 100));
        // The second can be the earlier one of a third.
        let earlier = Earlier {
            windows: &second,
            context: FULL,
        };
        let third = again(&samples, earlier, FULL, &[]);
        assert_eq!(third.report.transcript, second.report.transcript);
    }
}
