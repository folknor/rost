//! The loop over the windows of a clip.

use crate::decoding::{DecodedWindow, Window};
use crate::error::Result;
use crate::transcript::Transcript;
use crate::{AudioContext, Frames, WindowReport};

/// What the windows of a clip gave together.
#[derive(Debug, Default)]
pub(super) struct Windows {
    pub transcript: Transcript,
    /// One per window, in order.
    pub reports: Vec<WindowReport>,
}

/// Goes through a clip of `frames`, and puts the segments of its windows on one clock.
pub(super) fn transcribe_windows(
    frames: Frames,
    context: AudioContext,
    mut transcribe: impl FnMut(Window) -> Result<DecodedWindow>,
) -> Result<Windows> {
    let mut windows = Windows::default();
    let mut start = Frames::ZERO;
    let mut seen = Frames::ZERO;
    while let Some(window) = Window::starting_at(start, frames, context) {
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
    use crate::Positions;
    use crate::error::Error;
    use crate::transcript::WindowSegment;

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
        let mut asked = Vec::new();
        let windows = transcribe_windows(Frames::new(frames), context, |window| {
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
        let result = transcribe_windows(Frames::new(300), fixed(), |window| {
            windows += 1;
            if windows == 2 {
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
        let windows = transcribe_windows(Frames::new(115), fixed(), |_| {
            Ok(silent(advances.next().expect("four windows")))
        })
        .expect("windows");
        let overlaps: Vec<_> = windows.reports.iter().map(|r| r.overlap_frames).collect();
        assert_eq!(overlaps, [0, 80, 75, 15]);
    }
}
