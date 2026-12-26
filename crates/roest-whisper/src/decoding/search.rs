//! One attempt at the text of a window.
//!
//! Greedy decoding, beam search and sampling are one loop with the same rules for when a text ends.
//! Beam search is OpenAI's: `width` texts go on at every step, texts that end are set aside, and
//! the search stops when `width` of them have. With a width of 1 that is greedy decoding, and
//! sampling differs only in how it picks the next token.
//!
//! The loop is adapted from svod. The repetition check on the last 32 tokens follows
//! whisper.cpp. See `THIRD-PARTY-NOTICES.md`.

use std::borrow::Cow;

use super::{Plan, Window};
use crate::error::Result;
use crate::kernels::{Isa, LogMass};
use crate::token_model::scoring::{Last, Progress, RankRequest, Rules, index};
use crate::token_model::{Answer, InvalidScores, Ranked, Row, Selection};
use crate::vocab::{Token, Vocab};
use crate::{BeamWidth, StopReason};

/// The last tokens of a text, where repetition is looked for. A text of 32 counted tokens or fewer
/// passes both the repetition stop and the entropy test, and that is on purpose: token repetition
/// alone cannot tell a loop from something really said several times, and in a short text the two
/// look the same. "Hallo, hører du meg?" said three times and then a closing sentence is about 25
/// tokens, and must survive. Lowering this limit for short texts was considered and refused.
///
/// A short, confident loop can pass this check. The speech-rate ceiling in
/// [`crate::MAX_LETTERS_PER_SECOND`] can flag some of these loops.
const TAIL: usize = 32;

/// The longest phrase whose repetition stops a text. A tail of at most this many different tokens
/// has an entropy of at most ln 8 = 2.08, so the default threshold always rejects such a text.
const LONGEST_PHRASE: usize = 8;

// Ranking reserves one slot per parent for repetition. If the previous TAIL - 1 tokens
// have periods p and q, both predict the same next token: the tokens p and q places
// back each equal the one p + q places back (by periods q and p respectively).
const _: () = assert!(2 * LONGEST_PHRASE < TAIL);

/// A completed text, materialized only for ranking and output.
#[derive(Default)]
pub(super) struct Text {
    pub stop: StopReason,
    pub temperature: f32,
    /// Every token chosen, the end token included.
    pub tokens: Vec<u32>,
    /// The log-probabilities of the tokens, added up.
    sum: f64,
}

impl Text {
    /// The average log-probability per token.
    pub fn avg_logprob(&self) -> f64 {
        // At most a few hundred tokens, so the conversion is exact.
        #[allow(clippy::cast_precision_loss)]
        let count = self.tokens.len().max(1) as f64;
        self.sum / count
    }

    /// What texts of one search are compared by. A text without words is so short that its average
    /// would win from real speech, so it has to do with the sum.
    fn rank(&self, rules: &Rules<'_>) -> f64 {
        if super::segments::has_words(self.counted(), rules.vocab, rules.window) {
            self.avg_logprob()
        } else {
            self.sum
        }
    }

    /// The tokens without the end token.
    pub fn counted(&self) -> &[u32] {
        match self.tokens.split_last() {
            Some((_, rest)) if self.stop == StopReason::EndToken => rest,
            _ => &self.tokens,
        }
    }
}

/// Equal prefixes have the same masks and unscaled probabilities. Each
/// temperature still needs its own softmax and draw, in ladder order.
#[derive(Default)]
pub(super) struct Sampling {
    rows: Vec<Scores>,
    weights: Vec<f32>,
}

#[derive(Default)]
struct Scores {
    masked: Vec<f32>,
    summary: Option<(LogMass, f32)>,
}

impl Scores {
    fn prepare(
        &mut self,
        search: &Search<'_>,
        progress: Progress,
        answer: &Answer,
    ) -> std::result::Result<(LogMass, f32), InvalidScores> {
        if let Some(summary) = self.summary {
            return Ok(summary);
        }
        self.masked.clear();
        self.masked.extend_from_slice(answer.raw());
        let distribution = search
            .rules
            .restrict(search.reductions, &mut self.masked, &progress)?;
        // The total includes words even if timestamps alone may be drawn.
        // Scale the draw by the maximum that survives that last mask.
        let summary = (distribution.total, maximum(&self.masked));
        self.summary = Some(summary);
        Ok(summary)
    }
}

impl Sampling {
    pub fn begin_step(&mut self) {
        for scores in &mut self.rows {
            scores.summary = None;
        }
    }

    fn row(&mut self, row: usize) -> (&mut Scores, &mut Vec<f32>) {
        if row >= self.rows.len() {
            self.rows.resize_with(row + 1, Scores::default);
        }
        (&mut self.rows[row], &mut self.weights)
    }
}

/// How an attempt picks tokens.
pub(super) enum Choice {
    /// The likeliest, for this many texts side by side.
    Likeliest(BeamWidth),
    /// At random, for a single text.
    Draw {
        attempt: usize,
        temperature: f32,
        random: Random,
    },
}

impl Choice {
    fn failure(&self, window_start: crate::Frames, step: usize, row: usize) -> crate::Error {
        match *self {
            Self::Likeliest(_) => crate::Error::Scores {
                window_start,
                step,
                row,
            },
            Self::Draw {
                attempt,
                temperature,
                ..
            } => crate::Error::SamplingScores {
                window_start,
                step,
                row,
                attempt,
                temperature,
            },
        }
    }

    /// What to ask about the scores after a text that has come this far. [`Self::pick`] takes the answer.
    pub fn selection<'r>(&self, rules: &'r Rules<'_>, progress: Progress) -> Selection<'r> {
        match *self {
            Self::Likeliest(beam) => Selection::Rank(RankRequest {
                rules,
                progress,
                beam,
            }),
            Self::Draw { .. } => Selection::Raw,
        }
    }

    /// The tokens to go on with, from the answer to [`Self::selection`].
    fn pick<'s>(
        &mut self,
        search: &Search<'_>,
        progress: Progress,
        row: usize,
        answer: &'s Answer,
        sampling: &mut Sampling,
    ) -> std::result::Result<Cow<'s, Ranked>, InvalidScores> {
        match self {
            Self::Likeliest(_) => answer.ranked().map(Cow::Borrowed),
            Self::Draw {
                temperature,
                random,
                ..
            } => {
                let (scores, weights) = sampling.row(row);
                let (total, highest) = scores.prepare(search, progress, answer)?;
                let token = draw(
                    search.reductions,
                    &scores.masked,
                    highest,
                    *temperature,
                    random,
                    weights,
                )?;
                Ok(Cow::Owned(Ranked {
                    total,
                    best: vec![(scores.masked[index(token)], token)],
                }))
            }
        }
    }
}

/// A way to continue a live text.
struct Candidate {
    parent: usize,
    token: u32,
    sum: f64,
}

pub(super) struct Search<'a> {
    pub reductions: Isa,
    pub rules: Rules<'a>,
    pub plan: &'a Plan,
}

/// One append to the attempt's token arena. Forks keep the same
/// parent index. Repetition checks walk back at most TAIL links.
struct Node {
    parent: Option<usize>,
    token: u32,
}

#[derive(Default)]
struct Path {
    last: Option<usize>,
    sum: f64,
    progress: Progress,
}

impl Path {
    fn suffix(&self, arena: &[Node], out: &mut [u32]) {
        let mut link = self.last;
        for token in out.iter_mut().rev() {
            let node = &arena[link.expect("one node per token")];
            *token = node.token;
            link = node.parent;
        }
    }

    fn finish(&self, arena: &[Node], len: usize, stop: StopReason) -> Text {
        let mut tokens = vec![0; len];
        self.suffix(arena, &mut tokens);
        Text {
            tokens,
            stop,
            temperature: 0.0,
            sum: self.sum,
        }
    }
}

/// A beam with contiguous rows or one sample that can share its row with other samples.
pub(super) struct Attempt {
    choice: Choice,
    live: Vec<Path>,
    // At most one beam width of survivors per depth, plus endings. Fewer than a
    // beam width have ended before the last step, which can end every candidate
    // (including EOT, a clip ending and a repetition). The text context bounds the depth.
    arena: Vec<Node>,
    /// How many tokens every live text has.
    pub depth: usize,
    ended: Vec<Text>,
    /// The first of its rows in the last pass, one per live text.
    pub row: usize,
}

impl Attempt {
    pub fn new(choice: Choice) -> Self {
        Self {
            choice,
            live: vec![Path::default()],
            arena: Vec::new(),
            depth: 0,
            ended: Vec::new(),
            row: 0,
        }
    }

    /// Whether it is a retry that has not drawn yet. All of those draw from the same scores.
    pub fn starts_over(&self) -> bool {
        self.depth == 0 && matches!(self.choice, Choice::Draw { .. })
    }

    /// Takes the answer for each live text, in their order. Appends to `rows` only the texts that need
    /// another pass, each with what this attempt will ask of its scores. A sampling attempt never
    /// competes with its neighbours.
    pub fn pick<'s, 'r>(
        &mut self,
        search: &'r Search<'_>,
        answer: impl Fn(usize) -> &'s Answer,
        sampling: &mut Sampling,
        rows: &mut Vec<Row<'r>>,
    ) -> Result<Option<Text>> {
        let width = match self.choice {
            Choice::Likeliest(beam) => usize::from(beam.get()),
            Choice::Draw { .. } => 1,
        };
        let mut candidates = Vec::new();
        for (parent, text) in self.live.iter().enumerate() {
            let picked = self.choice.pick(
                search,
                text.progress,
                self.row + parent,
                answer(parent),
                sampling,
            );
            let ranked = picked.map_err(|_| {
                self.choice
                    .failure(search.rules.window.start, self.depth, self.row + parent)
            })?;
            let skip = search.duplicate(text, self.depth, &self.arena, &ranked);
            for &(score, token) in &ranked.best {
                if Some(token) != skip {
                    candidates.push(Candidate {
                        parent,
                        token,
                        sum: text.sum + ranked.total.log_probability(score),
                    });
                }
            }
        }
        // Timestamps compete for places just like words. Even a near tie for the first
        // segment end can change how many repetitions the model hears much later. On
        // nb-whisper medium, two such paths cover the same audio but differ by a whole
        // phrase before segment cutting. See reference/whisper-omissions.md.
        // Keep the full width even across a large gap. A leader can split over
        // many timestamps and lose to a word below one percent on the next step.
        // Either result can pass the retry checks.
        candidates.sort_by(|a, b| b.sum.total_cmp(&a.sum));

        // Every ending on the way counts, also more than needed. When a limit ends all of them,
        // the best by rank need not be among the first by sum.
        let mut next = Vec::new();
        let first = rows.len();
        self.depth += 1;
        for candidate in candidates {
            if next.len() == width {
                break;
            }
            let parent = &self.live[candidate.parent];
            let mut text = Path {
                last: Some(self.arena.len()),
                sum: candidate.sum,
                progress: parent.progress,
            };
            self.arena.push(Node {
                parent: parent.last,
                token: candidate.token,
            });
            let token = search.rules.vocab.special().classify(candidate.token);
            let stop = if token == Token::EndOfText {
                Some(StopReason::EndToken)
            } else {
                text.progress.push(token);
                search.stop(&text, self.depth, &self.arena)
            };
            if let Some(stop) = stop {
                self.ended.push(text.finish(&self.arena, self.depth, stop));
            } else {
                rows.push(Row {
                    parent: self.row + candidate.parent,
                    token: candidate.token,
                    selection: self.choice.selection(&search.rules, text.progress),
                });
                next.push(text);
            }
        }
        // A non-loop could also win outright if every live sum divided by the
        // maximum final length fell below its rank. That saved no passes on
        // the recordings in reference/performance.md.
        if next.is_empty() || self.ended.len() >= width {
            rows.truncate(first);
            let mut text = search.best(std::mem::take(&mut self.ended));
            if let Choice::Draw { temperature, .. } = self.choice {
                text.temperature = temperature;
            }
            return Ok(Some(text));
        }
        self.row = match self.choice {
            Choice::Likeliest(_) => first,
            Choice::Draw { .. } => share_last(rows),
        };
        self.live = next;
        Ok(None)
    }
}

/// Keep one row per distinct prefix in a batch of draws. The parent identifies
/// the entire preceding text, even after two branches draw the same token again.
fn share_last(rows: &mut Vec<Row<'_>>) -> usize {
    let (child, earlier) = rows.split_last().expect("one row from the draw");
    let shared = earlier
        .iter()
        .position(|row| row.parent == child.parent && row.token == child.token);
    if let Some(row) = shared {
        rows.pop();
        row
    } else {
        earlier.len()
    }
}

impl<'a> Search<'a> {
    pub fn new(reductions: Isa, vocab: &'a Vocab, window: Window, plan: &'a Plan) -> Self {
        Self {
            reductions,
            rules: Rules::new(vocab, window, plan.timestamps, plan.suppress_non_speech),
            plan,
        }
    }

    /// Count a pair of equivalent endings just once towards stopping the beam.
    /// Both have the same length for ranking, but only the timestamp counts
    /// towards entropy. Prefer a non-loop, then the earlier entry in score order.
    fn duplicate(&self, path: &Path, depth: usize, arena: &[Node], ranked: &Ranked) -> Option<u32> {
        // With unfinished words after a finished segment, EOT leaves those
        // words to the next window and a closing timestamp keeps them.
        if ranked.best.len() < 2
            || (path.progress.last == Last::Words && path.progress.finished.is_some())
        {
            return None;
        }
        let special = self.rules.vocab.special();
        let end = special.end_of_text;
        let eot = ranked.best.iter().position(|&(_, id)| id == end)?;
        let clip = ranked
            .best
            .iter()
            .position(|&(_, id)| match special.classify(id) {
                Token::Timestamp(time) => self.rules.window.is_clip_end(time),
                _ => false,
            })?;
        let timestamp = ranked.best[clip].1;
        if depth >= TAIL {
            let mut tail = [0; TAIL + 1];
            path.suffix(arena, &mut tail[..TAIL]);
            tail[TAIL] = timestamp;
            let before = self.loop_tail(depth, &tail[..TAIL]);
            let after = self.loop_tail(depth + 1, &tail[1..]);
            if before != after {
                return Some(if before { end } else { timestamp });
            }
        }
        Some(if eot < clip { timestamp } else { end })
    }

    /// Whether nothing may follow the last token of `text`.
    fn stop(&self, text: &Path, count: usize, arena: &[Node]) -> Option<StopReason> {
        if let Some(reason) = self.plan.limit.stop(count) {
            return Some(reason);
        }
        let progress = &text.progress;
        // Not if the first token is such a timestamp: it can be wrong, and the words come after it.
        let at_clip_end = count > 1
            && matches!(progress.last, Last::Opening | Last::Closing)
            && self.rules.window.is_clip_end(progress.time);
        if at_clip_end {
            return Some(StopReason::ClipEnd);
        }
        if self.plan.stop_on_repetition && count > TAIL {
            let mut tail = [0; TAIL];
            text.suffix(arena, &mut tail);
            if repeats_tail(&tail) {
                return Some(StopReason::Repetition);
            }
        }
        None
    }

    /// Whether `text` fails the threshold for its average log-probability.
    pub fn is_unlikely(&self, text: &Text) -> bool {
        text.avg_logprob() < f64::from(self.plan.thresholds.avg_logprob.get())
    }

    /// Whether `text` fails the entropy threshold.
    pub fn is_loop(&self, text: &Text) -> bool {
        let counted = text.counted();
        self.loop_tail(counted.len(), counted)
    }

    fn loop_tail(&self, count: usize, tokens: &[u32]) -> bool {
        let threshold = f64::from(self.plan.thresholds.entropy.get());
        count > TAIL && entropy(&tokens[tokens.len() - TAIL..]) < threshold
    }

    /// The highest ranked text, or among equals the first. A repetition loop has confident tokens,
    /// so it only wins from other loops.
    fn best(&self, mut ended: Vec<Text>) -> Text {
        // Greedy decoding and sampling usually have no rival to render for ranking.
        if ended.len() == 1 {
            return ended.pop().expect("one ending");
        }
        ended
            .into_iter()
            .map(|text| ((!self.is_loop(&text), text.rank(&self.rules)), text))
            .reduce(|best, other| {
                let order = other.0.0.cmp(&best.0.0);
                if order.then(other.0.1.total_cmp(&best.0.1)).is_gt() {
                    other
                } else {
                    best
                }
            })
            .map(|(_, text)| text)
            .unwrap_or_default()
    }
}

/// Whether the tail is one short phrase over and over. Timestamps count as tokens, and they only go
/// up. So something that is really said many times can be told from a loop if the model times it.
fn repeats_tail(tail: &[u32]) -> bool {
    (1..=LONGEST_PHRASE).any(|phrase| tail[phrase..] == tail[..TAIL - phrase])
}

/// The entropy of how often each token occurs, in nats.
fn entropy(tokens: &[u32]) -> f64 {
    let mut sorted = tokens.to_vec();
    sorted.sort_unstable();
    // At most a few hundred tokens, so the conversions are exact.
    #[allow(clippy::cast_precision_loss)]
    let share = |count: usize| count as f64 / tokens.len() as f64;
    sorted
        .chunk_by(|a, b| a == b)
        .map(|same| share(same.len()))
        .map(|p| -p * p.ln())
        .sum()
}

fn maximum(scores: &[f32]) -> f32 {
    scores.iter().copied().fold(f32::NEG_INFINITY, f32::max)
}

/// A random token, as likely as its score at `temperature` makes it.
fn draw(
    isa: Isa,
    scores: &[f32],
    highest: f32,
    temperature: f32,
    random: &mut Random,
    weights: &mut Vec<f32>,
) -> std::result::Result<u32, InvalidScores> {
    // Subtract before scaling for cold draws. Opposite finite extremes can overflow
    // the difference in f32 even when a hot draw gives both tokens appreciable mass.
    let highest = f64::from(highest);
    let temperature = f64::from(temperature);
    weights.clear();
    #[allow(clippy::cast_possible_truncation)]
    weights.extend(
        scores
            .iter()
            .map(|&score| ((f64::from(score) - highest) / temperature) as f32),
    );
    isa.softmax(weights);
    let mut left = random.next() * weights.iter().map(|&w| f64::from(w)).sum::<f64>();
    let mut token = None;
    for (&weight, id) in weights.iter().zip(0..).filter(|(weight, _)| **weight > 0.0) {
        token = Some(id);
        left -= f64::from(weight);
        if left < 0.0 {
            break;
        }
    }
    token.ok_or(InvalidScores)
}

/// Random numbers that are the same every time: the splitmix64 generator.
pub(super) struct Random(u64);

impl Random {
    const INCREMENT: u64 = 0x9e37_79b9_7f4a_7c15;

    /// Reserve a full context of draws for each ladder position. There
    /// is at least one prompt token, so even the last choice fits.
    pub fn for_attempt(index: usize, context: usize) -> Self {
        let skip = (index as u64).wrapping_mul(context as u64);
        Self::new(Self::INCREMENT.wrapping_mul(skip))
    }

    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// From 0 up to but not including 1.
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(Self::INCREMENT);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        x ^= x >> 31;
        // The upper 53 bits, which a double holds exactly.
        #[allow(clippy::cast_precision_loss)]
        let bits = (x >> 11) as f64;
        bits / 9_007_199_254_740_992.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::tests::compute;
    use crate::kernels::{Linear, Rows};
    use crate::token_model::Window;
    use crate::token_model::scoring::{Question, Tiles};
    use crate::vocab::{SpecialTokens, Vocab};
    use crate::{Frames, Language, Positions, TranscribeOptions};

    #[test]
    fn a_large_offset_keeps_the_parent_and_the_cost_of_a_tie() {
        let size = 51_865;
        let special = SpecialTokens::for_vocab_size(size).expect("vocab");
        let vocab = Vocab::scripted(Vec::new(), special);
        let window = Window {
            start: Frames::ZERO,
            length: Positions::new(50).try_into().expect("context"),
            remaining: Frames::new(100),
        };
        let options = TranscribeOptions::new(Language::NORWEGIAN);
        let plan = Plan::new(&vocab, options, 448).expect("plan");
        for reductions in Isa::all() {
            let search = Search {
                reductions,
                rules: Rules::new(&vocab, window, false, false),
                plan: &plan,
            };
            for offset in [0.0, 16_777_216.0, 100_000_000.0, f32::MAX, f32::MIN] {
                let mut scores = vec![f32::NEG_INFINITY; size];
                scores[1..=4].fill(offset);
                let mut attempt = Attempt::new(Choice::Likeliest(BeamWidth::GREEDY));
                attempt.live[0].sum = -10.0;
                let selection = attempt.choice.selection(&search.rules, Progress::default());
                let answer = selection.whole(reductions, &scores);
                let result = attempt.pick(
                    &search,
                    |_| &answer,
                    &mut Sampling::default(),
                    &mut Vec::new(),
                );
                assert!(result.expect("valid").is_none());
                assert!((attempt.live[0].sum + 10.0 + 4.0_f64.ln()).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn whole_and_tiled_beams_match_an_exhaustive_step_past_three_stops() {
        let size = 51865;
        let special = SpecialTokens::for_vocab_size(size).expect("vocab");
        let vocab = Vocab::scripted(Vec::new(), special);
        let window = Window {
            start: Frames::ZERO,
            length: Positions::new(50).try_into().expect("context"),
            remaining: Frames::new(100),
        };
        let beam = BeamWidth::new(4).expect("width");
        let mut options = TranscribeOptions::new(Language::NORWEGIAN);
        options.beam = beam;
        let plan = Plan::new(&vocab, options, 448).expect("plan");
        // All finite tokens are legal, in descending score order. Token 1 completes a
        // repetition. All five word candidates share a unit.
        let ids = [
            special.end_of_text,
            special.timestamp_begin + 46,
            1,
            2,
            3,
            4,
            5,
        ];
        let best: Vec<_> = (1u8..=7).rev().map(f32::from).zip(ids).collect();
        let mut scores = vec![f32::NEG_INFINITY; size];
        for &(score, id) in &best {
            scores[index(id)] = score;
        }
        for reductions in Isa::all() {
            let search = Search {
                reductions,
                rules: Rules::new(&vocab, window, true, false),
                plan: &plan,
            };
            let run = |answer: &Answer| {
                let mut attempt = Attempt::new(Choice::Likeliest(beam));
                attempt.live.clear();
                for first in 6..10 {
                    let mut path = Path {
                        sum: if first == 6 { -0.01 } else { -10.0 },
                        ..Path::default()
                    };
                    let time = special.timestamp_begin + 20;
                    for token in [first, time, time].into_iter().chain([1; TAIL - 1]) {
                        path.progress.push(special.classify(token));
                        attempt.arena.push(Node {
                            parent: path.last,
                            token,
                        });
                        path.last = Some(attempt.arena.len() - 1);
                    }
                    attempt.live.push(path);
                }
                attempt.depth = TAIL + 2;
                let mut rows = Vec::new();
                let result = attempt.pick(&search, |_| answer, &mut Sampling::default(), &mut rows);
                assert!(result.expect("scores").is_none());
                assert_eq!(attempt.ended.len(), 3);
                rows.iter()
                    .map(|row| (row.parent, row.token))
                    .unzip::<_, _, Vec<_>, Vec<_>>()
            };
            let exhaustive = Answer::Ranked(Ok(Ranked {
                total: reductions.log_mass(&scores),
                best: best.clone(),
            }));
            let expected = run(&exhaustive);
            assert_eq!(expected, (vec![0; 4], vec![2, 3, 4, 5]));
            let selection = Selection::Rank(RankRequest {
                rules: &search.rules,
                progress: Progress {
                    last: Last::Words,
                    time: Positions::new(20),
                    finished: Some(Positions::new(20)),
                },
                beam,
            });
            assert_eq!(run(&selection.whole(reductions, &scores)), expected);
            let c = compute(reductions, 1);
            let layer = Linear {
                weight: c.matrix_f32(size, 1, &vec![0.; size]).expect("matrix"),
                bias: Some(scores.clone()),
            };
            let question = Question { row: 0, selection };
            let input = Rows::dense(&[1.], 1);
            let mut tiles = Tiles::default();
            let answers = tiles.score(&c, &layer, input, &[question], Vec::new());
            assert_eq!(run(&answers[0]), expected);
        }
    }

    #[test]
    fn each_temperature_has_its_own_context_of_draws() {
        let mut sequence = Random::new(0);
        for index in 0..5 {
            let mut attempt = Random::for_attempt(index, 448);
            for _ in 0..448 {
                assert_eq!(attempt.next().to_bits(), sequence.next().to_bits());
            }
        }
    }

    fn draw_once(
        isa: Isa,
        scores: &[f32],
        temperature: f32,
        random: &mut Random,
    ) -> std::result::Result<u32, InvalidScores> {
        draw(
            isa,
            scores,
            maximum(scores),
            temperature,
            random,
            &mut Vec::new(),
        )
    }

    #[test]
    fn opposite_extremes_keep_their_mass_at_maximum_temperature() {
        let isa = Isa::detect();
        let mut random = Random::new(1);
        let scores = [f32::MAX, f32::NEG_INFINITY, -f32::MAX];
        let mut low = 0;
        for _ in 0..4000 {
            match draw_once(isa, &scores, f32::MAX, &mut random).expect("positive weights") {
                0 => (),
                2 => low += 1,
                _ => panic!("masked token"),
            }
        }
        // 1 / (1 + exp(2)) gives about 477 draws.
        assert!((390..570).contains(&low), "{low}");
    }

    #[test]
    fn draws_follow_the_scores_and_the_temperature() {
        let scores = [0.0, f32::NEG_INFINITY, 3.0f32.ln()];
        let count = |temperature: f32| {
            let mut random = Random::new(1);
            let mut counts = [0u32; 3];
            for _ in 0..4000 {
                counts[index(
                    draw_once(Isa::detect(), &scores, temperature, &mut random)
                        .expect("positive weights"),
                )] += 1;
            }
            counts
        };
        let [first, masked, last] = count(1.0);
        assert!((900..1100).contains(&first), "{first}");
        assert_eq!((masked, first + last), (0, 4000));
        // Three to one becomes nine to one.
        let [first, _, _] = count(0.5);
        assert!((330..470).contains(&first), "{first}");
        assert_eq!(count(1e-40), [0, 0, 4000]);
        let mut random = Random::new(1);
        let mut scores = [f32::NEG_INFINITY; 3];
        assert!(draw_once(Isa::detect(), &scores, 1.0, &mut random).is_err());
        scores[2] = 0.0;
        assert_eq!(
            draw_once(Isa::detect(), &scores, 1.0, &mut random).ok(),
            Some(2)
        );
    }

    #[test]
    fn entropy_counts_how_often_tokens_occur() {
        assert!(entropy(&[7; 32]).abs() < 1e-12);
        assert!((entropy(&[1, 2, 1, 2]) - 2.0f64.ln()).abs() < 1e-12);
    }

    #[test]
    fn tail_detects_exact_repetition() {
        let cycle =
            |phrase: u32, count: usize| -> Vec<u32> { (0..phrase).cycle().take(count).collect() };
        assert!(repeats_tail(&cycle(1, TAIL)));
        assert!(repeats_tail(&cycle(8, TAIL)));
        assert!(!repeats_tail(&cycle(9, TAIL)));
        let mut broken = cycle(4, 40);
        broken[30] = 99;
        assert!(!repeats_tail(&broken[broken.len() - TAIL..]));
    }
}
