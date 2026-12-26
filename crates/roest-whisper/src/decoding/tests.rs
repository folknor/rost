use std::cell::Cell;
use std::num::NonZeroUsize;

use super::plan::prompt;
use super::*;
use crate::kernels::Isa;
use crate::language::Language;
use crate::options::{AverageLogProb, PreviewOptions, Prompt, TemperatureLadder, Timing};
use crate::token_model::scoring::{Last, Progress, Rules, index};
use crate::token_model::{Answer, Feed, Row, Selection, Want};
use crate::vocab::SpecialTokens;
use crate::{Frames, Positions};

fn limited_to(max: usize) -> Timing {
    Timing::Timed {
        max_tokens: NonZeroUsize::new(max),
    }
}

fn ladder(values: Vec<f32>) -> TemperatureLadder {
    TemperatureLadder::new(values).expect("temperatures")
}

const BLANK: u32 = 0;
const A: u32 = 1;
const B: u32 = 2;
const C: u32 = 3;
const D: u32 = 4;
const PAREN: u32 = 5;
/// The first half of a letter.
const HALF: u32 = 6;
const END: u32 = 10;
const SPECIAL: SpecialTokens = SpecialTokens {
    end_of_text: END,
    start_of_transcript: 11,
    languages: 30,
    transcribe: 43,
    previous_text: 45,
    no_speech: 46,
    no_timestamps: 47,
    timestamp_begin: 48,
};
const NORWEGIAN: u32 = 41;
/// Timestamps up to 3 s.
const VOCAB: usize = 48 + 151;

/// The timestamp at `frame`.
fn t(frame: u32) -> u32 {
    SPECIAL.timestamp_begin + frame / 2
}

fn vocab() -> Vocab {
    let pieces = [
        &b" "[..],
        b" a",
        b" b",
        b" c",
        b" d",
        b" (",
        b" r\xc3",
        b"\xe2\x99",
        b" -",
        b"-",
    ];
    Vocab::scripted(pieces.map(<[u8]>::to_vec).to_vec(), SPECIAL)
}

/// A model whose probabilities follow from the text so far. What the script leaves out is next to
/// impossible.
struct Scripted<F> {
    script: F,
    context: usize,
    live: Vec<Vec<u32>>,
    answers: Vec<Answer>,
    no_speech: f32,
    prompts: Vec<Vec<u32>>,
    widest: usize,
    steps: usize,
    /// What each prompt asked, see [`asked`].
    opened: Vec<Vec<Option<(u8, Last)>>>,
    /// What each row of each step asked.
    asked: Vec<Vec<Option<(u8, Last)>>>,
    capacity: usize,
}

impl<F: Fn(&[u32]) -> Vec<(u32, f32)>> Scripted<F> {
    fn new(script: F) -> Self {
        Self {
            script,
            context: 448,
            live: Vec::new(),
            answers: Vec::new(),
            no_speech: 0.1,
            prompts: Vec::new(),
            widest: 0,
            steps: 0,
            opened: Vec::new(),
            asked: Vec::new(),
            capacity: 5,
        }
    }

    fn scores(likely: &[(u32, f32)]) -> Vec<f32> {
        let mut scores = vec![1e-9f32.ln(); VOCAB];
        for &(token, p) in likely {
            scores[index(token)] = p.ln();
        }
        scores
    }

    /// The prompt ends with the last token that is neither text nor a time. What comes after it is a
    /// draft.
    fn read(&mut self, tokens: &[u32], want: &[Want<'_>]) {
        assert!(!tokens.is_empty() && tokens.len() <= self.context);
        let special =
            |&id: &u32| (SPECIAL.start_of_transcript..SPECIAL.timestamp_begin).contains(&id);
        let len = tokens.iter().rposition(special).expect("a prompt") + 1;
        let (prompt, draft) = tokens.split_at(len);
        self.prompts.push(prompt.to_vec());
        self.live = vec![draft.to_vec()];
        self.answers = want
            .iter()
            .map(|want| {
                let at = want.position;
                // The start of the transcript can also be the last position.
                let scores = if let Selection::NoSpeech(_) = want.selection {
                    assert_eq!(tokens[at], SPECIAL.start_of_transcript);
                    Self::scores(&[
                        (SPECIAL.no_speech, self.no_speech),
                        (A, 1.0 - self.no_speech),
                    ])
                } else {
                    Self::scores(&(self.script)(&tokens[len..=at]))
                };
                want.selection.whole(Isa::detect(), &scores)
            })
            .collect();
        self.opened
            .push(want.iter().map(|w| asked(&w.selection)).collect());
    }

    /// Answers under the rules and the progress that each row came with.
    fn step(&mut self, rows: &[Row<'_>]) {
        assert!((1..=5).contains(&rows.len()));
        let prompt = self.prompts.last().expect("a prompt").len();
        assert!(prompt + self.live[0].len() < self.context, "no room");
        self.live = rows
            .iter()
            .map(|row| [&self.live[row.parent][..], &[row.token]].concat())
            .collect();
        self.answers = rows
            .iter()
            .zip(&self.live)
            .map(|(row, text)| {
                let scores = Self::scores(&(self.script)(text));
                row.selection.whole(Isa::detect(), &scores)
            })
            .collect();
        self.asked
            .push(rows.iter().map(|row| asked(&row.selection)).collect());
        self.widest = self.widest.max(rows.len());
        self.steps += 1;
    }
}

/// How many texts a question ranks for and what its text ends with. `None` for raw scores and for the
/// question whether anyone speaks.
fn asked(selection: &Selection<'_>) -> Option<(u8, Last)> {
    match selection {
        Selection::Rank(rank) => Some((rank.beam.get(), rank.progress.last)),
        Selection::Raw | Selection::NoSpeech(_) => None,
    }
}

impl<F: Fn(&[u32]) -> Vec<(u32, f32)>> TokenModel for Scripted<F> {
    fn reductions(&self) -> Isa {
        Isa::detect()
    }

    fn context_limit(&self) -> usize {
        self.context
    }

    fn max_beams(&self) -> usize {
        self.capacity
    }

    fn run(&mut self, feed: Feed<'_>, cancel: Cancel<'_>) -> Result<()> {
        cancel.check()?;
        match feed {
            Feed::Prompt { tokens, want } => self.read(tokens, want),
            Feed::Extend { tokens, selection } => {
                assert_eq!(self.live.len(), 1);
                self.widest = self.widest.max(1);
                self.steps += 1;
                self.answers.clear();
                for token in tokens {
                    self.live[0].push(token);
                    assert!(
                        self.prompts.last().expect("a prompt").len() + self.live[0].len()
                            <= self.context
                    );
                    let scores = Self::scores(&(self.script)(&self.live[0]));
                    self.answers.push(selection.whole(Isa::detect(), &scores));
                }
            }
            Feed::Rows(rows) => self.step(&rows),
        }
        Ok(())
    }

    fn rewind(&mut self, len: usize) {
        self.live.truncate(1);
        self.live[0].truncate(len - self.prompts.last().expect("prompt").len());
        self.answers.clear();
    }

    fn answer(&self, i: usize) -> &Answer {
        &self.answers[i]
    }
}

fn options() -> TranscribeOptions {
    TranscribeOptions {
        fallback: TemperatureLadder::OFF,
        ..TranscribeOptions::new(Language::NORWEGIAN)
    }
}

fn beam(width: u8) -> TranscribeOptions {
    TranscribeOptions {
        beam: width.try_into().expect("width"),
        ..options()
    }
}

/// A window at the start of a clip, in frames.
fn window(encoded: usize, remaining: usize) -> Window {
    Window {
        start: Frames::ZERO,
        length: Positions::covering(Frames::new(encoded))
            .try_into()
            .expect("a context length"),
        remaining: Frames::new(remaining),
    }
}

/// All three seconds that the vocabulary has timestamps for.
fn whole() -> Window {
    window(300, 300)
}

fn decode(
    model: &mut dyn TokenModel,
    options: &TranscribeOptions,
    window: Window,
) -> DecodedWindow {
    let cancel = Cancel::never();
    decode_window(model, &vocab(), options, window, cancel).expect("it decodes")
}

/// Says `tokens` one after another, then ends.
fn says(tokens: &[u32]) -> impl Fn(&[u32]) -> Vec<(u32, f32)> + '_ {
    |text| vec![(tokens.get(text.len()).copied().unwrap_or(END), 0.99)]
}

/// Each segment as its start and end in frames, and its text.
fn pieces(decoded: &DecodedWindow) -> Vec<(usize, usize, &str)> {
    decoded
        .segments
        .iter()
        .map(|s| (s.start.get(), s.end.get(), s.text.as_str()))
        .collect()
}

#[test]
fn a_pair_checks_each_winner_once_before_running_another_pass() {
    let vocab = vocab();
    let cancel = Cancel::never();
    let mut options = beam(1);
    options.fallback = ladder(vec![0.2]);
    options.thresholds.avg_logprob = AverageLogProb::ALWAYS_SUSPECT;
    let plan = Plan::new(&vocab, options, 448).expect("plan");
    let short = [t(0), A, t(300)];
    let long = [t(0), A, B, C, t(300)];
    let longer = [t(0), A, B, C, D, t(300)];
    for reverse in [false, true] {
        // When the short retry ends, the long one has just started its retry.
        // With one more word it is still in its initial search.
        for (other, reject_after) in [
            (long.as_slice(), None),
            (long.as_slice(), Some(2)),
            (longer.as_slice(), Some(1)),
        ] {
            let mut scripts = [short.as_slice(), other];
            if reverse {
                scripts.reverse();
            }
            let mut models = scripts.map(|tokens| Scripted::new(says(tokens)));
            let [left, right] = models.each_mut().map(|model| {
                let search = Search::new(model.reductions(), &vocab, whole(), &plan);
                model
                    .run(Opening::new(&search, &[]).feed(), cancel)
                    .expect("prompt");
                Session::new(model, search, &[]).expect("session")
            });
            let checked = Cell::new(0);
            let result = batch::together(
                left,
                right,
                |winner, frames| {
                    assert_eq!(frames, Frames::new(300));
                    assert_eq!(winner.report.winning_temperature, 0.2);
                    checked.set(checked.get() + 1);
                    reject_after.is_none()
                },
                cancel,
                |steps| {
                    for step in steps {
                        if !step.is_idle() {
                            step.run(cancel)?;
                        }
                    }
                    Ok(())
                },
            );
            let mut counts = models.map(|model| model.steps);
            if reverse {
                counts.reverse();
            }
            if let Some(expected) = reject_after {
                assert!(
                    matches!(result, Err(PairStop::Rejected { fallbacks }) if fallbacks == expected)
                );
                assert_eq!(checked.get(), 1);
                assert_eq!(counts, [4, 4]);
            } else {
                assert!(result.is_ok());
                assert_eq!(checked.get(), 2);
                assert_eq!(counts, [4, 8]);
            }
        }
    }
}

#[test]
fn finished_segments_and_where_the_next_window_starts() {
    let wide = window(100, 240);
    // Frames, tokens, the segments, and the advance.
    type Case<'a> = (Window, &'a [u32], &'a [(usize, usize, &'a str)], usize);
    let cases: [Case<'_>; 8] = [
        (
            whole(),
            &[t(0), A, B, t(40), t(60), C, t(90)],
            &[(0, 40, " a b"), (60, 90, " c")],
            300,
        ),
        // Unfinished after a finished one: again in the next window, the gap included.
        (whole(), &[t(0), A, t(40), t(60), B], &[(0, 40, " a")], 40),
        (whole(), &[t(0), A, t(40), t(40)], &[(0, 40, " a")], 40),
        // Unfinished, but the only one.
        (whole(), &[t(20), A], &[(20, 300, " a")], 300),
        (whole(), &[A, t(40)], &[(0, 40, " a")], 300),
        (wide, &[t(0), A, t(100), t(100), B], &[(0, 100, " a")], 100),
        (wide, &[t(100), A], &[(100, 100, " a")], 100),
        (whole(), &[t(0)], &[], 300),
    ];
    for (window, tokens, segments, advance) in cases {
        let mut model = Scripted::new(says(tokens));
        let decoded = decode(&mut model, &options(), window);
        assert_eq!(pieces(&decoded), segments, "{tokens:?}");
        assert_eq!(decoded.advance.get(), advance, "{tokens:?}");
        assert_eq!(decoded.tokens, [tokens, &[END]].concat());
    }
}

#[test]
fn timestamps_preserve_the_bytes_and_spacing_between_words() {
    let vocab = Vocab::scripted(
        [b" ".as_slice(), b"A", b"B", b"\xc3", b"\xa5"]
            .map(<[u8]>::to_vec)
            .to_vec(),
        SPECIAL,
    );
    let run = |tokens: &[u32]| {
        let mut model = Scripted::new(says(tokens));
        decode_window(&mut model, &vocab, &options(), whole(), Cancel::never()).expect("decode")
    };
    let joined =
        |decoded: &DecodedWindow| crate::transcript::join(decoded.segments.iter().map(|s| &s.text));
    let spaced = run(&[A, t(40), t(40), BLANK, t(80), t(80), B, t(120)]);
    assert_eq!(pieces(&spaced), [(0, 40, "A"), (80, 120, " B")]);
    assert_eq!(joined(&spaced), "A B");

    let split = run(&[A, C, t(40), t(60), D, B, t(90)]);
    assert_eq!(pieces(&split), [(0, 40, "Aå"), (60, 90, "B")]);
    assert_eq!(joined(&split), "AåB");

    // A continuation left for the next window cannot complete a letter here.
    let deferred = run(&[A, C, t(40), t(60), D, B]);
    assert_eq!(pieces(&deferred), [(0, 40, "A")]);
    assert_eq!(deferred.advance.get(), 40);
    let trailing = run(&[A, t(40), t(40), BLANK, t(80)]);
    assert_eq!(pieces(&trailing), [(0, 40, "A ")]);
}

#[test]
fn end_token_and_clip_end_keep_the_same_complete_characters() {
    for (bytes, expected) in [
        (b"\xc3".as_slice(), ""),
        (b"A\xc3", "A"),
        (b"\xef\xbf\xbd", "\u{fffd}"),
        (b"\xef\xbf\xbd\xe2\x99", "\u{fffd}"),
        (b"A\xff", "A\u{fffd}"),
        (b"\xc3B\xe2", "\u{fffd}B"),
    ] {
        let vocab = Vocab::scripted(vec![vec![b' '], bytes.to_vec()], SPECIAL);
        // End immediately after the bytes, or after an earlier closing timestamp.
        for tokens in [
            &[A, END][..],
            &[A, t(300)],
            &[A, t(40), END],
            &[A, t(40), t(300)],
        ] {
            let mut model = Scripted::new(says(tokens));
            let decoded = decode_window(&mut model, &vocab, &options(), whole(), Cancel::never())
                .expect("decode");
            assert_eq!(decoded.tokens, tokens);
            assert_eq!(decoded.advance.get(), 300);
            assert_eq!(decoded.segments.len(), usize::from(!expected.is_empty()));
            assert_eq!(
                crate::transcript::join(decoded.segments.iter().map(|s| &s.text)),
                expected,
                "{bytes:?} with {tokens:?}"
            );
        }
    }
}

#[test]
fn a_blank_after_an_opening_does_not_rank_as_speech() {
    let script = |text: &[u32]| match text {
        [] => vec![(t(0), 1.0)],
        [_] => vec![(BLANK, 0.55), (A, 0.45)],
        _ => vec![(END, 1.0)],
    };
    let decoded = decode(&mut Scripted::new(script), &beam(2), whole());
    assert_eq!(decoded.tokens, [t(0), A, END]);
}

#[test]
fn a_timestamp_at_the_end_of_the_clip_ends_the_text() {
    let window = window(300, 61);
    for (said, kept, end) in [
        // In the last 100 ms, and in the silence after the clip.
        (&[t(0), A, t(52), t(52), B][..], 3, 52),
        (&[t(0), A, t(200), t(200), B], 3, 61),
        (&[A, t(52), t(52), B], 2, 52),
        // The next segment would start too late.
        (&[t(0), A, t(40), t(52), B], 4, 40),
    ] {
        let decoded = decode(&mut Scripted::new(says(said)), &options(), window);
        assert_eq!(decoded.tokens, said[..kept]);
        assert_eq!(decoded.report.stop, crate::StopReason::ClipEnd);
        assert_eq!(pieces(&decoded), [(0, end, " a")]);
        assert_eq!(decoded.advance.get(), 61);
    }
    // The first one is no reason to give up on the words.
    let decoded = decode(&mut Scripted::new(says(&[t(60), A])), &options(), window);
    assert_eq!(pieces(&decoded), [(60, 61, " a")]);
}

#[test]
fn rules_overrule_the_model() {
    let first = |likely: Vec<(u32, f32)>, options: &TranscribeOptions, window: Window| {
        let script = |text: &[u32]| {
            if text.is_empty() {
                likely.clone()
            } else {
                vec![(END, 1.0)]
            }
        };
        decode(&mut Scripted::new(script), options, window).tokens[0]
    };
    let usual = options();
    assert_eq!(first(vec![(BLANK, 0.5), (A, 0.1)], &usual, whole()), A);
    assert_eq!(first(vec![(END, 0.5), (A, 0.1)], &usual, whole()), A);
    assert_eq!(first(vec![(NORWEGIAN, 0.5), (A, 0.1)], &usual, whole()), A);
    assert_eq!(first(vec![(t(102), 0.5), (A, 0.1)], &usual, whole()), A);
    assert_eq!(
        first(vec![(t(100), 0.5), (A, 0.1)], &usual, whole()),
        t(100)
    );
    let short = window(80, 300);
    assert_eq!(first(vec![(t(82), 0.5), (A, 0.1)], &usual, short), A);
    assert_eq!(first(vec![(t(80), 0.5), (A, 0.1)], &usual, short), t(80));
    // Timestamps win together.
    let split = vec![(A, 0.4), (t(0), 0.25), (t(2), 0.3)];
    assert_eq!(first(split.clone(), &usual, whole()), t(2));
    let untimed = TranscribeOptions {
        timing: Timing::Untimed { max_tokens: None },
        ..options()
    };
    assert_eq!(first(split, &untimed, whole()), A);
    // Symbols only go when asked.
    let sounds = vec![(PAREN, 0.4), (7, 0.3), (8, 0.2), (9, 0.1)];
    assert_eq!(first(sounds.clone(), &usual, whole()), PAREN);
    let speech = TranscribeOptions {
        suppress_non_speech: true,
        ..options()
    };
    assert_eq!(first(sounds, &speech, whole()), 9);
}

#[test]
fn a_closing_timestamp_must_advance_from_zero() {
    // The model wants to close at the start, with and without an opening timestamp.
    for opening in [&[][..], &[t(0)]] {
        let script = |text: &[u32]| match text.len() - opening.len().min(text.len()) {
            0 if text.len() < opening.len() => vec![(opening[text.len()], 0.9)],
            0 => vec![(A, 0.9)],
            1 => vec![(t(0), 0.9), (t(2), 0.05)],
            2 => vec![(t(2), 0.9)],
            _ => vec![(B, 0.5), (END, 0.4)],
        };
        let limited = TranscribeOptions {
            timing: limited_to(5),
            ..options()
        };
        let decoded = decode(&mut Scripted::new(script), &limited, whole());
        assert_eq!(pieces(&decoded), [(0, 2, " a")]);
        assert_eq!(decoded.advance.get(), 2);
    }
}

#[test]
fn the_callers_text_comes_first_and_alone() {
    let special = SpecialTokens::for_vocab_size(51_865).expect("a Whisper size");
    let bytes = (0..=u8::MAX).map(|b| vec![b]).collect();
    let bytes = Vocab::new(bytes, special).expect("a piece for every byte");
    let with = |text: &str, limit| {
        let options = TranscribeOptions {
            prompt: Prompt::new(text),
            ..options()
        };
        prompt(&bytes, &options, limit)
    };
    let bare = prompt(&bytes, &options(), 448).expect("a prompt");
    assert_eq!(bare.start, 0);
    for blank in ["", " ", "\n\t "] {
        assert_eq!(with(blank, 448).expect("a prompt").tokens, bare.tokens);
    }
    let named = with(" Vigrestad ", 448).expect("a prompt");
    let text: Vec<u32> = b" Vigrestad".iter().map(|&b| u32::from(b)).collect();
    assert_eq!(named.tokens[0], special.previous_text);
    assert_eq!(named.tokens[1..=text.len()], text);
    assert_eq!(named.start, text.len() + 1);
    assert_eq!(named.tokens[named.start..], bare.tokens);
    // Ten tokens with a space, where a context of 22 takes ten and 20 nine.
    assert!(with("123456789", 22).is_ok());
    assert!(matches!(with("123456789", 20), Err(Error::Options(_))));
    let longest = with(&"a".repeat(222), 448).expect("longest permitted caller text");
    assert!(longest.tokens.len() <= 448);
    assert!(matches!(
        with(&"a".repeat(223), 448),
        Err(Error::Options(_))
    ));
}

#[test]
fn prompts_follow_the_options_and_the_model() {
    let mut model = Scripted::new(says(&[A]));
    decode(&mut model, &options(), whole());
    assert_eq!(model.prompts, [[11, NORWEGIAN, SPECIAL.transcribe]]);

    let untimed = TranscribeOptions {
        timing: Timing::Untimed { max_tokens: None },
        ..options()
    };
    let mut model = Scripted::new(says(&[A, B]));
    let decoded = decode(&mut model, &untimed, whole());
    let expected = [11, NORWEGIAN, SPECIAL.transcribe, SPECIAL.no_timestamps];
    assert_eq!(model.prompts, [expected]);
    assert_eq!(pieces(&decoded), [(0, 300, " a b")]);

    let special = SpecialTokens {
        languages: 0,
        ..SPECIAL
    };
    let pieces = (0..END).map(|id| vocab().piece(id).to_vec()).collect();
    let english = Vocab::scripted(pieces, special);
    let run = |language: Language| {
        // The start of the transcript is also the last position here.
        let mut model = Scripted::new(says(&[A]));
        let options = TranscribeOptions {
            language,
            ..options()
        };
        let cancel = Cancel::never();
        decode_window(&mut model, &english, &options, whole(), cancel).map(|_| model.prompts)
    };
    assert_eq!(run(Language::ENGLISH).ok(), Some(vec![vec![11]]));
    assert!(matches!(run(Language::NORWEGIAN), Err(Error::Options(_))));
}

#[test]
fn limits_keep_the_token_that_reached_them() {
    let endless = |text: &[u32]| vec![(if text.len() % 2 == 0 { A } else { B }, 0.9)];
    for width in [1, 3] {
        let limited = TranscribeOptions {
            timing: limited_to(3),
            ..beam(width)
        };
        let decoded = decode(&mut Scripted::new(endless), &limited, whole());
        assert_eq!(decoded.tokens, [A, B, A]);
        assert_eq!(decoded.report.stop, crate::StopReason::TokenLimit);
        assert_eq!(decoded.advance.get(), 300);

        // Three of the prompt and four more fit, and the last scores still give one.
        let mut model = Scripted::new(endless);
        model.context = 7;
        let decoded = decode(&mut model, &beam(width), whole());
        assert_eq!(decoded.tokens.len(), 5);
        assert_eq!(decoded.report.stop, crate::StopReason::ContextLimit);
        model.context = 3;
        assert_eq!(decode(&mut model, &beam(width), whole()).tokens, [A]);
    }
    // Half a letter is not text.
    let limited = TranscribeOptions {
        timing: limited_to(2),
        ..options()
    };
    let decoded = decode(&mut Scripted::new(says(&[A, HALF, A])), &limited, whole());
    assert_eq!(pieces(&decoded), [(0, 300, " a r")]);
}

#[test]
fn a_beam_keeps_looking_when_a_text_ends() {
    let script = |text: &[u32]| match text {
        [] => vec![(A, 0.55), (B, 0.45)],
        [A] => vec![(END, 0.40), (C, 0.39)],
        [B] => vec![(C, 0.47), (D, 0.46)],
        [B, C] => vec![(END, 0.99)],
        _ => vec![(A, 0.1), (B, 0.1), (C, 0.1), (D, 0.1)],
    };
    let mut model = Scripted::new(script);
    assert_eq!(decode(&mut model, &options(), whole()).tokens, [A, END]);
    assert_eq!(model.widest, 1);
    let mut model = Scripted::new(script);
    assert_eq!(decode(&mut model, &beam(2), whole()).tokens, [B, C, END]);
    assert_eq!(model.widest, 2);
}

#[test]
fn a_fork_below_one_percent_can_win_at_the_next_step() {
    // A is confident about the word but splits its mass across 150 possible
    // boundaries. B has just one successor, ahead of every one of them.
    // With the common prefix even the losing text passes the retry checks.
    let script = |text: &[u32]| match text.get(4..) {
        None => vec![(D, 1.0)],
        Some([]) => vec![(A, 0.991), (B, 0.009)],
        Some([A]) => (1..=150).map(|i| (t(i * 2), 1.0 / 150.0)).collect(),
        Some([B]) => vec![(C, 1.0)],
        _ => vec![(END, 1.0)],
    };
    for (width, expected) in [(1, [A, t(2), END]), (5, [B, C, END])] {
        let mut opts = beam(width);
        opts.fallback = TemperatureLadder::default();
        let decoded = decode(&mut Scripted::new(script), &opts, whole());
        assert_eq!(decoded.report.fallbacks, 0);
        assert_eq!(&decoded.tokens[4..], expected);
    }
}

#[test]
fn a_beam_of_one_is_greedy() {
    // The second choice would rank higher, as it has words, also where the limit ends every text.
    let script = |text: &[u32]| match text {
        [] => vec![(t(0), 0.9)],
        [_] => vec![(END, 0.5), (C, 0.45)],
        _ => vec![(END, 1.0)],
    };
    for max_tokens in [None, NonZeroUsize::new(2)] {
        let one = TranscribeOptions {
            timing: Timing::Timed { max_tokens },
            ..beam(1)
        };
        let decoded = decode(&mut Scripted::new(script), &one, whole());
        assert_eq!(decoded.tokens, [t(0), END]);
    }
}

#[test]
fn saying_nothing_does_not_win_by_being_short() {
    let script = |text: &[u32]| match text {
        [] => vec![(t(0), 0.9)],
        [_] => vec![(A, 0.35), (END, 0.3), (B, 0.1), (C, 0.1), (D, 0.1)],
        [_, A] => vec![(t(40), 0.4), (B, 0.2), (C, 0.2)],
        [_, A, time] if *time == t(40) => (0..34)
            .map(|i| (t(60 + 2 * i), 0.01))
            .chain([(END, 0.35)])
            .collect(),
        _ => vec![(A, 0.1), (B, 0.1), (C, 0.1), (D, 0.1)],
    };
    // The averages are -0.58 for nothing, and -0.61 for the words.
    let decoded = decode(&mut Scripted::new(script), &beam(2), whole());
    assert_eq!(pieces(&decoded), [(0, 40, " a")]);
}

#[test]
fn times_at_the_end_of_the_clip_do_not_fill_the_beam() {
    let window = window(300, 61);
    let script = |text: &[u32]| match text {
        [] => vec![(A, 0.6), (B, 0.4)],
        // All end the same text in the same way.
        [A] => vec![(t(52), 0.2), (t(54), 0.2), (t(60), 0.2), (END, 0.2)],
        [B] => vec![(C, 0.99)],
        _ => vec![(END, 0.99)],
    };
    let decoded = decode(&mut Scripted::new(script), &beam(2), window);
    assert_eq!(decoded.tokens, [B, C, END]);

    // Nor do they crowd out the way on of the same text.
    let said = [A, C, B, D, B];
    let script = |text: &[u32]| match text {
        [A] => vec![
            (END, 0.3),
            (t(52), 0.1),
            (t(54), 0.1),
            (t(56), 0.09),
            (C, 0.08),
        ],
        _ if said.starts_with(text) => says(&said)(text),
        _ => vec![(A, 0.99)],
    };
    let decoded = decode(&mut Scripted::new(script), &beam(2), window);
    assert_eq!(decoded.tokens, [A, C, B, D, B, END]);
}

#[test]
fn equivalent_endings_prefer_the_tail_that_passes_entropy() {
    for fallback in [TemperatureLadder::OFF, ladder(vec![1.0])] {
        let mut opts = beam(2);
        opts.fallback = fallback;
        // The word repeats, the timestamp brings the count to 33, and
        // only EOT qualifies for the short-text exemption.
        let script = |text: &[u32]| {
            if text.len() < 32 {
                vec![(A, 1.0)]
            } else {
                vec![(A, 0.50), (t(300), 0.30), (END, 0.20)]
            }
        };
        let decoded = decode(&mut Scripted::new(script), &opts, whole());
        let mut expected = vec![A; 32];
        expected.push(END);
        assert_eq!(decoded.tokens, expected);
        assert_eq!(decoded.report.fallbacks, 0);

        // After 33 tokens, EOT keeps 31 As and one B (0.14 nats).
        // The timestamp displaces an A, raising entropy to 0.28 nats.
        opts.thresholds.entropy = crate::Entropy::new(0.2).expect("threshold");
        let script = |text: &[u32]| match text.len() {
            0..32 => vec![(A, 1.0)],
            32 => vec![(B, 1.0)],
            _ => vec![(END, 0.55), (t(300), 0.45)],
        };
        let decoded = decode(&mut Scripted::new(script), &opts, whole());
        expected[32] = B;
        expected.push(t(300));
        assert_eq!(decoded.tokens, expected);
        assert_eq!(decoded.report.fallbacks, 0);
    }
}

#[test]
fn at_a_limit_the_best_text_wins_and_not_the_likeliest() {
    // Words win from saying nothing, although that is likelier in two ways.
    let script = |text: &[u32]| match text {
        [] => vec![(t(0), 0.55), (t(2), 0.45)],
        _ => vec![(END, 0.6), (A, 0.4)],
    };
    let limited = TranscribeOptions {
        timing: limited_to(2),
        ..beam(2)
    };
    let decoded = decode(&mut Scripted::new(script), &limited, whole());
    assert_eq!(decoded.tokens, [t(0), A]);

    // A loop can end in several equal ways, and loses all the same.
    let script = |text: &[u32]| match text {
        [] => vec![(A, 0.6), (B, 0.4)],
        [A, ..] => match text.len() {
            31 => vec![(t(40), 1.0)],
            32 => vec![(t(40), 0.55), (t(42), 0.45)],
            _ => vec![(A, 1.0)],
        },
        _ if text.len() == 32 => vec![(END, 0.6), (C, 0.4)],
        _ => vec![([A, B, C, D][text.len() * text.len() % 7 % 4], 1.0)],
    };
    let limited = TranscribeOptions {
        timing: limited_to(33),
        ..beam(2)
    };
    let decoded = decode(&mut Scripted::new(script), &limited, whole());
    assert_eq!((decoded.tokens[0], decoded.tokens.last()), (B, Some(&END)));
}

#[test]
fn an_ending_that_finishes_the_segment_stays_next_to_one_that_does_not() {
    let window = window(100, 100);
    let said = [t(0), A, t(40), t(40), B];
    let script = |text: &[u32]| match said.get(text.len()) {
        Some(&next) => vec![(next, 0.99)],
        None => vec![(END, 0.55), (t(92), 0.44)],
    };
    let vocab = vocab();
    let rules = Rules::new(&vocab, window, true, false);
    let mut progress = Progress::default();
    for token in said {
        progress.push(SPECIAL.classify(token));
    }
    let mut scores = Scripted::<fn(&[u32]) -> Vec<(u32, f32)>>::scores(&script(&said));
    assert!(rules.merge_clip_ends(0, &mut scores, &progress));
    assert!(scores[index(END)].is_finite() && scores[index(t(92))].is_finite());
    assert!(!scores[index(t(94))].is_finite());
}

/// Bad at first, and good when sampled: the first token is uncertain either way, but `B` goes on
/// with confidence.
fn better_when_sampled(text: &[u32]) -> Vec<(u32, f32)> {
    match text {
        [] => vec![(A, 0.5), (B, 0.49)],
        [A] => (0..30).map(|i| (t(20 + 2 * i), 0.03)).collect(),
        [A, ..] => vec![(END, 0.02), (t(200), 0.001)],
        [B, C] => vec![(END, 0.99)],
        _ => vec![(C, 0.99)],
    }
}

#[test]
fn a_bad_text_is_tried_again_at_each_temperature() {
    let retries = TranscribeOptions {
        fallback: ladder(vec![1.0; 40]),
        ..options()
    };
    let once = decode(&mut Scripted::new(better_when_sampled), &options(), whole());
    assert_eq!(once.tokens[0], A);
    assert!(once.segments[0].avg_logprob < -1.0);

    let mut model = Scripted::new(better_when_sampled);
    let decoded = decode(&mut model, &retries, whole());
    assert_eq!(decoded.tokens, [B, C, END]);
    assert_eq!(decoded.report.stop, crate::StopReason::EndToken);
    assert_eq!(
        decoded.report.winning_temperature.to_bits(),
        1.0f32.to_bits()
    );
    assert!(decoded.segments[0].avg_logprob > -1.0);
    assert_eq!(model.prompts.len(), 1);
    assert_eq!(model.widest, 2);
    let again = decode(&mut Scripted::new(better_when_sampled), &retries, whole());
    assert_eq!(again, decoded);

    // A good text is not tried again.
    let mut model = Scripted::new(says(&[A]));
    decode(&mut model, &retries, whole());
    assert_eq!(model.prompts.len(), 1);
}

#[test]
fn small_scores_in_one_lane_keep_silence_below_threshold() {
    let mut scores = vec![-100.0_f32; 51_865];
    let special = SpecialTokens::for_vocab_size(scores.len()).expect("vocab");
    let token = special.no_speech;
    scores[index(token)] = 0.0;
    for j in 1..=6250 {
        scores[2 + 8 * j] = -18.0;
    }
    scores[2] = -0.405_535_1;
    let expected = 1.0 / scores.iter().map(|&x| f64::from(x).exp()).sum::<f64>();
    assert!(expected < 0.6);
    for at in [2, 2 + 8 * 6250, 3] {
        scores.swap(2, at);
        for isa in Isa::all() {
            let got = Selection::NoSpeech(&special).whole(isa, &scores);
            let got = got.no_speech().expect("valid");
            assert!(got < 0.6 && (f64::from(got) - expected).abs() < 1e-7);
        }
        scores.swap(2, at);
    }
}

#[test]
fn tied_no_speech_is_half_at_any_offset() {
    let special = SpecialTokens {
        end_of_text: 0,
        no_speech: 1,
        ..SPECIAL
    };
    for isa in Isa::all() {
        for offset in [0.0, 16_777_216.0, f32::MAX, f32::MIN] {
            let got = Selection::NoSpeech(&special).whole(isa, &[offset; 2]);
            let got = got.no_speech().expect("valid");
            assert_eq!(got.to_bits(), 0.5_f32.to_bits());
        }
    }
}

#[test]
fn silence_needs_both_signs() {
    let retries = TranscribeOptions {
        fallback: ladder(vec![1.0; 3]),
        ..options()
    };
    // Unlikely text in a silent window is dropped, without trying again.
    let mut model = Scripted::new(better_when_sampled);
    model.no_speech = 0.7;
    let decoded = decode(&mut model, &retries, whole());
    assert_eq!((decoded.segments.len(), decoded.advance.get()), (0, 300));
    assert!(decoded.report.dropped_as_silence);
    assert_eq!(decoded.tokens[0], A);
    assert_eq!(model.prompts.len(), 1);

    // Confident text is kept.
    let mut model = Scripted::new(says(&[A]));
    model.no_speech = 0.7;
    let decoded = decode(&mut model, &retries, whole());
    assert!((decoded.segments[0].no_speech_prob - 0.7).abs() < 1e-3);
}

#[test]
fn repetition_stops_early_and_is_tried_again() {
    let endless = |text: &[u32]| vec![([A, B, C][text.len() % 3], 0.99)];
    let mut model = Scripted::new(endless);
    let decoded = decode(&mut model, &options(), whole());
    assert_eq!((decoded.tokens.len(), model.steps), (33, 32));
    assert_eq!(decoded.report.stop, crate::StopReason::Repetition);

    let retries = TranscribeOptions {
        fallback: ladder(vec![0.5, 1.0]),
        ..options()
    };
    let mut model = Scripted::new(endless);
    model.no_speech = 0.9;
    decode(&mut model, &retries, whole());
    assert_eq!(model.prompts.len(), 1);
    assert_eq!(model.widest, 1);
    assert_eq!(model.steps, 64);

    let unchecked = TranscribeOptions {
        stop_on_repetition: false,
        timing: limited_to(100),
        ..options()
    };
    let decoded = decode(&mut Scripted::new(endless), &unchecked, whole());
    assert_eq!(decoded.tokens.len(), 100);
}

#[test]
fn a_beam_prefers_a_less_likely_text_to_a_loop() {
    let script = |text: &[u32]| match text {
        [] => vec![(A, 0.6), (B, 0.4)],
        [A, ..] => vec![(A, 0.99)],
        [.., B] => vec![(C, 0.6)],
        [.., C] => vec![(END, 0.6)],
        _ => vec![(END, 0.6)],
    };
    let decoded = decode(&mut Scripted::new(script), &beam(2), whole());
    assert_eq!(decoded.tokens, [B, C, END]);
}

#[test]
fn broken_scores_are_an_error() {
    let window = Window {
        start: Frames::new(120),
        ..whole()
    };
    for bad in [f32::NAN, f32::INFINITY] {
        let script = |text: &[u32]| vec![(A, if text.len() == 1 { bad } else { 0.9 })];
        let mut model = Scripted::new(script);
        let cancel = Cancel::never();
        let result = decode_window(&mut model, &vocab(), &options(), window, cancel);
        assert!(matches!(
            result,
            Err(Error::Scores {
                window_start,
                step: 1,
                row: 0
            }) if window_start == window.start
        ));
    }
    let mut model = Scripted::new(says(&[A]));
    model.no_speech = f32::NAN;
    let cancel = Cancel::never();
    let result = decode_window(&mut model, &vocab(), &options(), window, cancel);
    assert!(matches!(
        result,
        Err(Error::NoSpeechScores { window_start }) if window_start == window.start
    ));
}

#[test]
fn a_sampling_error_keeps_its_attempt_when_the_row_changes() {
    let mut opts = options();
    opts.fallback = ladder(vec![0.5, 0.5]);
    opts.thresholds.avg_logprob = AverageLogProb::ALWAYS_SUSPECT;
    // The initial search and first draw end after B. The second draw continues
    // from row one with A, then encounters bad scores in the only row left.
    let mut model = Scripted::new(|text| match text {
        [] => vec![(A, 0.45), (B, 0.55)],
        [B] => vec![(END, 1.0)],
        [A] => vec![(C, 1.0)],
        _ => vec![(C, f32::NAN)],
    });
    let error = decode_window(&mut model, &vocab(), &opts, whole(), Cancel::never())
        .expect_err("second fallback failed");
    assert!(matches!(
        error,
        Error::SamplingScores {
            step: 2,
            row: 0,
            attempt: 2,
            temperature,
            ..
        } if temperature.to_bits() == 0.5_f32.to_bits()
    ));
    assert!(error.to_string().contains("renumbered"));
}

#[test]
fn a_context_without_room_for_the_prompt_is_an_error() {
    let mut model = Scripted::new(says(&[A]));
    model.context = 2;
    let cancel = Cancel::never();
    let result = decode_window(&mut model, &vocab(), &options(), whole(), cancel);
    assert!(matches!(
        result,
        Err(Error::Options(crate::OptionError::TextContext {
            required: 3,
            available: 2
        }))
    ));
}

#[test]
fn it_can_be_cancelled_at_every_token() {
    // As many questions as it takes to finish, then one fewer each time.
    let asked = Cell::new(0);
    let run = |limit: usize| {
        asked.set(0);
        let stop = || {
            asked.set(asked.get() + 1);
            asked.get() > limit
        };
        let mut model = Scripted::new(better_when_sampled);
        let retries = TranscribeOptions {
            fallback: ladder(vec![1.0; 3]),
            ..options()
        };
        let cancel = Cancel::when(&stop);
        decode_window(&mut model, &vocab(), &retries, whole(), cancel).map(|_| ())
    };
    assert!(run(usize::MAX).is_ok());
    let total = asked.get();
    assert!(total > 4);
    for limit in 0..total {
        assert!(matches!(run(limit), Err(Error::Cancelled)), "{limit}");
    }
}

/// A search that asked for the wrong kind of scores would still find its text, only slower.
#[test]
fn each_row_asks_for_what_its_text_needs_next() {
    let rank = |width, last| Some((width, last));
    let said = [A, t(40), t(60), B];
    let mut model = Scripted::new(says(&said));
    decode(&mut model, &options(), whole());
    let ends = [Last::Words, Last::Closing, Last::Opening, Last::Words];
    assert_eq!(model.asked, ends.map(|last| vec![rank(1, last)]));
    // Whether anyone speaks, and the first token. Without retries nothing needs raw scores.
    assert_eq!(model.opened, [[None, rank(1, Last::Nothing)]]);

    let mut model = Scripted::new(says(&[A]));
    decode(&mut model, &beam(3), whole());
    assert!(!model.asked.is_empty());
    let mut rows = model.asked.iter().flatten();
    assert!(rows.all(|row| matches!(row, Some((3, _)))));

    // Two draws after a greedy text that is not good enough.
    let mut opts = options();
    opts.fallback = ladder(vec![1.0; 2]);
    opts.thresholds.avg_logprob = AverageLogProb::ALWAYS_SUSPECT;
    let mut model = Scripted::new(says(&[A]));
    let asked = Cell::new(0);
    let question = || {
        asked.set(asked.get() + 1);
        false
    };
    let cancel = Cancel::when(&question);
    decode_window(&mut model, &vocab(), &opts, whole(), cancel).expect("decode");
    assert_eq!(model.opened, [[None, rank(1, Last::Nothing), None]]);
    assert_eq!(model.asked, [vec![rank(1, Last::Words)], vec![None]]);
    // Once for the prompt and each step, and once for each token that an attempt picks.
    assert_eq!(asked.get(), 3 + 2 * 3);
}

#[test]
fn retries_share_a_stem_and_stay_apart_after_a_fork() {
    let mut opts = options();
    opts.fallback = ladder(vec![0.5, 0.75, 1.0]);
    opts.thresholds.avg_logprob = AverageLogProb::ALWAYS_SUSPECT;
    // All draw A. Their second random numbers are 0.43, 0.55 and 0.73.
    // Even a common D after the split must keep the two histories separate.
    let script = |text: &[u32]| match text {
        [] => vec![(A, 1.0)],
        [A] => vec![(B, 0.5), (C, 0.5)],
        [A, _] => vec![(D, 1.0)],
        [A, token, D] => vec![(*token, 1.0)],
        _ => vec![(END, 1.0)],
    };
    let mut model = Scripted::new(script);
    let result = decode(&mut model, &opts, whole());
    assert_eq!(result.tokens, [A, C, D, C, END]);
    assert_eq!(result.report.fallbacks, 3);
    let widths: Vec<_> = model.asked.iter().map(Vec::len).collect();
    assert_eq!(widths, [1, 1, 1, 1, 1, 2, 2, 2]);
    let mut serial = Scripted::new(script);
    serial.capacity = 1;
    assert_eq!(decode(&mut serial, &opts, whole()), result);
    assert_eq!(serial.asked.len(), 4 + 12);
    assert_eq!(serial.widest, 1);
}

#[test]
fn sampling_is_independent_of_batch_capacity_and_keeps_ladder_order() {
    let mut opts = options();
    opts.fallback = ladder(vec![1.0; 13]);
    opts.timing = limited_to(7);
    let run = |capacity, options: &TranscribeOptions| {
        let mut model = Scripted::new(|text| match text.first() {
            None => vec![(A, 0.45), (B, 0.3), (C, 0.25)],
            Some(&C) if text.len() < 5 => vec![(C, 1.0)],
            Some(&A) => vec![(A, 0.35), (B, 0.3), (C, 0.35)],
            _ => vec![(END, 1.0)],
        });
        model.capacity = capacity;
        let mut decoded = decode(&mut model, options, whole());
        assert_eq!(model.prompts.len(), 1);
        // How many draws start is about capacity, unlike what is chosen.
        let started = std::mem::take(&mut decoded.report.fallbacks);
        (decoded, started)
    };
    // The first draw takes longer to finish than the second.
    opts.thresholds.avg_logprob = AverageLogProb::new(-0.9).expect("threshold");
    let (first, started) = run(1, &opts);
    assert_eq!(first.tokens, [C, C, C, C, C, END]);
    assert_eq!(started, 1);
    for capacity in [2, 3, 5] {
        assert_eq!(run(capacity, &opts), (first.clone(), capacity));
    }
    // No draw passes. Even in the last partial batch the same seed wins.
    opts.thresholds.avg_logprob = AverageLogProb::ALWAYS_SUSPECT;
    for capacity in [2, 3, 5] {
        assert_eq!(run(capacity, &opts), run(1, &opts));
    }
}

fn decode_window_with_draft(
    model: &mut dyn TokenModel,
    vocab: &Vocab,
    options: &PreviewOptions,
    window: Window,
    draft: &[u32],
    cancel: Cancel<'_>,
) -> Result<DecodedWindow> {
    let plan = Plan::for_model(model, vocab, options.clone().into_options())?;
    let draft = Draft::new(vocab.special(), draft);
    decode_one(model, vocab, &plan, window, &draft, cancel)
}

#[test]
fn draft_verification_uses_the_greedy_rules_even_after_a_mismatch() {
    let opts = TranscribeOptions {
        timing: Timing::Untimed { max_tokens: None },
        ..options()
    };
    let tokens = [A, B, C, D];
    let expected = decode(&mut Scripted::new(says(&tokens)), &opts, whole());
    let opts = PreviewOptions::from(&opts);
    for (draft, steps) in [
        (&[B, C, D][..], 3),
        (&[A, C, D], 3),
        (&[A, D, C, D], 1),
        (&[B, B, C, D], 1),
        (&[A, B], 2),
        (&[A, B, C, D], 0),
        (&[A, B, C, D, A, B], 0),
        (&[A, B, END], 2),
        (&[A, B, u32::MAX], 2),
    ] {
        let mut model = Scripted::new(says(&tokens));
        let result =
            decode_window_with_draft(&mut model, &vocab(), &opts, whole(), draft, Cancel::never())
                .expect("verified");
        assert_eq!(result, expected);
        assert_eq!(model.prompts.len(), 1);
        assert_eq!(model.steps, steps);
        // Each token of the draft is ranked in advance.
        let kept = draft.iter().take_while(|&&id| SPECIAL.is_text(id)).count();
        let after = vec![Some((1, Last::Words)); kept];
        let opened = [&[None, Some((1, Last::Nothing))][..], &after].concat();
        assert_eq!(model.opened, [opened]);
    }
    // One question for the prompt, and one for each token and the end. There is no seventh.
    for limit in 0..=6 {
        let asked = Cell::new(0);
        let stop = || asked.replace(asked.get() + 1) == limit;
        let mut model = Scripted::new(says(&tokens));
        let result = decode_window_with_draft(
            &mut model,
            &vocab(),
            &opts,
            whole(),
            &tokens,
            Cancel::when(&stop),
        );
        assert_eq!(matches!(result, Err(Error::Cancelled)), limit < 6);
        assert_eq!(result.is_ok(), limit == 6);
    }
}

/// Decodes with any options after a draft, and checks that it gives what it gives without one.
fn check_draft(
    script: impl Fn(&[u32]) -> Vec<(u32, f32)>,
    options: &TranscribeOptions,
    draft: &[u32],
    saved: usize,
) -> DecodedWindow {
    let mut plain = Scripted::new(&script);
    let expected = decode(&mut plain, options, whole());
    let mut model = Scripted::new(&script);
    let vocab = vocab();
    let plan = Plan::for_model(&model, &vocab, options.clone()).expect("plan");
    let draft = Draft::new(vocab.special(), draft);
    let decoded = decode_one(&mut model, &vocab, &plan, whole(), &draft, Cancel::never());
    assert_eq!(decoded.expect("decode"), expected);
    assert_eq!(model.steps, plain.steps - saved);
    assert_eq!(model.widest, plain.widest);
    expected
}

#[test]
fn a_beam_can_follow_a_draft_until_it_branches() {
    // Nothing but A can start the text. A beam of three has a single text until then.
    let script = |text: &[u32]| match text {
        [] => (0..)
            .take(VOCAB)
            .map(|id| (id, f32::from(u8::from(id == A))))
            .collect(),
        [A] => vec![(B, 0.4), (C, 0.35), (D, 0.25)],
        [A, C] => vec![(END, 0.99)],
        [A, _] => vec![(A, 0.5), (B, 0.3), (END, 0.2)],
        _ => vec![(END, 0.6), (A, 0.4)],
    };
    let decoded = check_draft(script, &beam(3), &[A, B, A], 1);
    assert_eq!(decoded.tokens, [A, C, END]);
}

#[test]
fn a_text_from_a_draft_is_tried_again_like_any_other() {
    let script = |text: &[u32]| match text {
        [] => vec![(A, 0.5), (B, 0.49)],
        [A, ..] if text.len() < 3 => vec![(C, 0.28), (D, 0.24), (B, 0.24), (A, 0.24)],
        [A, ..] if text.len() == 3 => vec![(END, 0.28), (D, 0.24), (B, 0.24), (A, 0.24)],
        [B] => vec![(C, 0.99)],
        _ => vec![(END, 0.99)],
    };
    let retries = TranscribeOptions {
        fallback: ladder(vec![1.0; 8]),
        ..options()
    };
    let decoded = check_draft(script, &retries, &[A, C, C], 3);
    assert_eq!(decoded.tokens, [B, C, END]);
    assert!(decoded.report.fallbacks >= 2);
}

#[test]
fn an_error_after_a_draft_names_the_row_of_the_text() {
    let script = |text: &[u32]| match text {
        [A, B] => vec![(C, f32::NAN)],
        _ => says(&[A, B, C])(text),
    };
    let preview = PreviewOptions::from(&options());
    for draft in [&[][..], &[A], &[A, B, C]] {
        let mut model = Scripted::new(script);
        let cancel = Cancel::never();
        let result =
            decode_window_with_draft(&mut model, &vocab(), &preview, whole(), draft, cancel);
        assert!(matches!(
            result,
            Err(Error::Scores {
                step: 2,
                row: 0,
                ..
            })
        ));
    }
}

/// What the model says after words that the search does not take is of no interest.
#[test]
fn an_error_in_a_draft_that_is_left_does_not_count() {
    let script = |text: &[u32]| match text {
        [A, C, ..] => vec![(D, f32::NAN)],
        _ => says(&[A, B, C])(text),
    };
    let decoded = check_draft(script, &options(), &[A, C, D], 1);
    assert_eq!(decoded.tokens, [A, B, C, END]);
}

#[test]
fn beam_width_beyond_model_capacity_returns_an_options_error() {
    let mut model = Scripted::new(|_| vec![]);
    model.capacity = 1;
    let result = decode_window(&mut model, &vocab(), &beam(2), whole(), Cancel::never());
    assert!(matches!(result, Err(Error::Options(_))));
}

#[test]
fn draft_and_search_share_the_limit_and_context_wins_a_tie() {
    let tokens = [A, B, C, D];
    // The untimed prompt fills four positions. Its last score can
    // still choose the first token even with no cache room left.
    for (context, cap, count, reason) in [
        (4, 1, 1, crate::StopReason::ContextLimit),
        (6, 3, 3, crate::StopReason::ContextLimit),
        (7, 3, 3, crate::StopReason::TokenLimit),
        (7, 1, 1, crate::StopReason::TokenLimit),
    ] {
        let mut model = Scripted::new(says(&tokens));
        model.context = context;
        let preview = PreviewOptions {
            max_tokens: NonZeroUsize::new(cap),
            ..PreviewOptions::from(&options())
        };
        let result = decode_window_with_draft(
            &mut model,
            &vocab(),
            &preview,
            whole(),
            &tokens,
            Cancel::never(),
        )
        .expect("limited draft");
        assert_eq!(result.tokens, tokens[..count]);
        assert_eq!(result.report.stop, reason);
        assert_eq!(model.steps, 0);
    }
}

#[test]
fn a_wider_beam_does_not_start_extra_draws() {
    let mut opts = beam(2);
    opts.timing = limited_to(2);
    opts.fallback = ladder(vec![1.0; 4]);
    // The beam follows A and B. The first draw starts with C and passes.
    let mut model = Scripted::new(|text| match text {
        [] => vec![(A, 0.35), (B, 0.34), (C, 0.31)],
        [C] => vec![(END, 1.0)],
        _ => vec![(A, 0.25), (B, 0.25), (C, 0.25), (END, 0.25)],
    });
    let vocab = vocab();
    let mut plan = Plan::for_model(&model, &vocab, opts).expect("plan");
    plan.retry_batch = 1;
    assert_eq!(plan.capacity(), 2);
    let decoded = decode_one(
        &mut model,
        &vocab,
        &plan,
        whole(),
        &Draft::default(),
        Cancel::never(),
    )
    .expect("decode");
    assert_eq!(model.widest, 2);
    assert_eq!(decoded.tokens, [C, END]);
    assert_eq!(decoded.report.fallbacks, 1);
}

#[test]
fn plan_reserves_the_larger_of_the_beam_and_a_fallback_batch() {
    for (width, attempts, capacity) in [(1, 0, 1), (5, 2, 5), (2, 5, 5), (2, 40, 8)] {
        let options = TranscribeOptions {
            fallback: ladder(vec![0.5; attempts]),
            ..beam(width)
        };
        let plan = Plan::new(&vocab(), options, 448).expect("plan");
        assert_eq!(plan.capacity(), capacity);
        assert!(plan.recover && plan.timestamps);
    }
}

#[test]
fn draft_resumes_after_insertions_deletions_and_the_first_block() {
    let mut preview = PreviewOptions::from(&options()).into_options();
    let tokens = [A, B, C, D, A, C, B];
    for draft in [&[A, C, D, A, C, B][..], &[A, D, B, C, D, A, C, B]] {
        // After A the correction B goes with a wrong suffix. The pair B C
        // locates the continuation when present, otherwise C D does.
        let saved = if draft.len() > tokens.len() { 5 } else { 4 };
        check_draft(says(&tokens), &preview, draft, saved);
    }

    let words = [A, B, C, D].repeat(12);
    preview.stop_on_repetition = false;
    check_draft(says(&words), &preview, &words, words.len() - 1);
}

#[test]
fn draft_realigns_only_on_a_unique_pair_and_fits_the_remaining_room() {
    let preview = PreviewOptions::from(&options());
    let tokens = [A, B, C, D, A, A, C, D];
    let mut model = Scripted::new(says(&tokens));
    model.context = 11;
    // The draft skips B. C D occurs twice, so only D A locates the next block.
    let draft = [A, C, D, A, A, C, D];
    let result = decode_window_with_draft(
        &mut model,
        &vocab(),
        &preview,
        whole(),
        &draft,
        Cancel::never(),
    )
    .expect("verified");
    assert_eq!(result.tokens, tokens);
    assert_eq!(result.report.stop, crate::StopReason::ContextLimit);
    assert_eq!(model.steps, 4);
}

#[test]
fn a_draft_extension_can_be_cancelled_and_only_accepted_scores_count() {
    let tokens = [A, B, C, D];
    let script = |text: &[u32]| match text {
        [A, B, A, ..] => vec![(D, f32::NAN)],
        _ => says(&tokens)(text),
    };
    let preview = PreviewOptions::from(&options());
    let draft = [A, D, A, D];
    // Prompt, A, B, extension, C, step, D, step, end. Cancellation still reaches each pick.
    for limit in 0..=9 {
        let calls = Cell::new(0);
        let stop = || calls.replace(calls.get() + 1) == limit;
        let mut model = Scripted::new(script);
        let result = decode_window_with_draft(
            &mut model,
            &vocab(),
            &preview,
            whole(),
            &draft,
            Cancel::when(&stop),
        );
        if limit < 9 {
            assert!(matches!(result, Err(Error::Cancelled)));
        } else {
            assert_eq!(result.expect("verified").tokens, [A, B, C, D, END]);
        }
    }
}
