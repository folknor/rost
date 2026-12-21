//! One attempt at the text of a window.
//!
//! Greedy decoding, beam search and sampling are one loop with the same rules for when a text ends.
//! Beam search is OpenAI's: `width` texts go on at every step, texts that end are set aside, and
//! the search stops when `width` of them have. With a width of 1 that is greedy decoding, and
//! sampling differs only in how it picks the next token.
//!
//! The loop is adapted from svod, `likeliest` and its unit test from oxinfer. That low entropy of the
//! last 32 tokens means repetition follows whisper.cpp. See `THIRD-PARTY-NOTICES.md`.

use super::head::{Ranked, Selection};
use super::rules::{Last, Progress, Rules, index};
use crate::StopReason;
use crate::error::Result;
use crate::kernels::Isa;
use crate::options::TranscribeOptions;
use crate::token_model::Step;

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

/// A completed text, materialized only for ranking and output.
#[derive(Default)]
pub(super) struct Text {
    pub stop: StopReason,
    pub temperature: f32,
    /// Every token chosen, the end token included.
    pub tokens: Vec<u32>,
    /// The log-probabilities of the tokens, added up.
    sum: f64,
    progress: Progress,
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
    fn rank(&self) -> f64 {
        let has_words = self.progress.finished.is_some() || self.progress.last == Last::Words;
        if has_words {
            self.avg_logprob()
        } else {
            self.sum
        }
    }

    /// The tokens without the end token.
    pub fn counted(&self, rules: &Rules<'_>) -> &[u32] {
        match self.tokens.split_last() {
            Some((&last, rest)) if last == rules.end_of_text() => rest,
            _ => &self.tokens,
        }
    }
}

/// How an attempt picks tokens.
pub(super) enum Choice {
    /// The likeliest, for this many texts side by side.
    Likeliest { width: usize },
    /// At random, for a single text.
    Draw { temperature: f32, random: Random },
}

/// A way to continue a live text.
struct Candidate {
    parent: usize,
    token: u32,
    sum: f64,
}

pub(super) struct Search<'a> {
    pub isa: Isa,
    pub rules: Rules<'a>,
    pub options: &'a TranscribeOptions,
    pub room: usize,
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
    ranked: Option<std::result::Result<Ranked, super::rules::InvalidScores>>,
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
            progress: self.progress,
        }
    }
}

/// A beam or one independent sample. Its rows are contiguous in the
/// window's cache and get new indices whenever other samples finish.
pub(super) struct Attempt {
    choice: Choice,
    live: Vec<Path>,
    arena: Vec<Node>,
    depth: usize,
    ended: Vec<Text>,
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

    pub fn selections<'a>(
        &'a mut self,
        rules: &'a Rules<'_>,
        isa: Isa,
    ) -> impl Iterator<Item = Selection<'a>> {
        let width = match self.choice {
            Choice::Likeliest { width } => width,
            Choice::Draw { .. } => 0,
        };
        self.live.iter_mut().map(move |path| Selection {
            rules,
            isa,
            progress: path.progress,
            width,
            answer: &mut path.ranked,
        })
    }

    /// Consume one row of scores per live text. Append only the rows that
    /// need another pass. A sampling attempt never competes with its neighbours.
    pub fn pick<'a>(
        &mut self,
        search: &Search<'_>,
        first_row: usize,
        logits: impl Fn(usize) -> &'a [f32],
        scores: &mut Vec<f32>,
        step: &mut Step,
    ) -> Result<Option<Text>> {
        let width = match self.choice {
            Choice::Likeliest { width } => width,
            Choice::Draw { .. } => 1,
        };
        let mut candidates = Vec::new();
        for (parent, text) in self.live.iter_mut().enumerate() {
            let locate = |error: super::rules::InvalidScores| {
                error.at(search.rules.window_start, self.depth, first_row + parent)
            };
            if let Some(ranked) = text.ranked.take() {
                let Ranked { total, best } = ranked.map_err(locate)?;
                candidates.extend(best.into_iter().map(|(score, token)| Candidate {
                    parent,
                    token,
                    sum: text.sum + f64::from(score) - f64::from(total),
                }));
                continue;
            }
            scores.clear();
            scores.extend_from_slice(logits(parent));
            let total = search
                .rules
                .restrict(search.isa, scores, &text.progress)
                .map_err(locate)?;
            let picked = match &mut self.choice {
                Choice::Likeliest { width: 1 } => likeliest(scores, 1),
                Choice::Likeliest { width } => {
                    search.rules.merge_endings(0, scores, &text.progress);
                    // One more than needed, as one of them can be the end token.
                    likeliest(scores, *width + 1)
                }
                Choice::Draw {
                    temperature,
                    random,
                } => vec![draw(search.isa, scores, *temperature, random).map_err(locate)?],
            };
            candidates.extend(picked.into_iter().map(|token| Candidate {
                parent,
                token,
                sum: text.sum + f64::from(scores[index(token)]) - f64::from(total),
            }));
        }
        // Timestamps compete for places just like words. Even a near tie for the first
        // segment end can change how many repetitions the model hears much later. On
        // nb-whisper medium, two such paths cover the same audio but differ by a whole
        // phrase before segment cutting. See reference/whisper-omissions.md.
        candidates.sort_by(|a, b| b.sum.total_cmp(&a.sum));

        // Every ending on the way counts, also more than needed. When a limit ends all of them,
        // the best by rank need not be among the first by sum.
        let mut next = Vec::new();
        let first = step.tokens.len();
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
                ranked: None,
            };
            self.arena.push(Node {
                parent: parent.last,
                token: candidate.token,
            });
            let end = candidate.token == search.rules.end_of_text();
            if !end {
                text.progress.push(search.rules.time(candidate.token));
            }
            let stop = if end {
                Some(StopReason::EndToken)
            } else {
                search.stop(&text, self.depth, &self.arena)
            };
            if let Some(stop) = stop {
                self.ended.push(text.finish(&self.arena, self.depth, stop));
            } else {
                step.parents.push(self.row + candidate.parent);
                step.tokens.push(candidate.token);
                next.push(text);
            }
        }
        if next.is_empty() || self.ended.len() >= width {
            step.parents.truncate(first);
            step.tokens.truncate(first);
            let mut text = search.best(std::mem::take(&mut self.ended));
            if let Choice::Draw { temperature, .. } = self.choice {
                text.temperature = temperature;
            }
            return Ok(Some(text));
        }
        self.row = first;
        self.live = next;
        Ok(None)
    }
}

impl Search<'_> {
    /// Whether nothing may follow the last token of `text`.
    fn stop(&self, text: &Path, count: usize, arena: &[Node]) -> Option<StopReason> {
        if count > self.room {
            return Some(StopReason::ContextLimit);
        }
        if self.options.max_tokens.is_some_and(|most| count >= most) {
            return Some(StopReason::TokenLimit);
        }
        let progress = &text.progress;
        // Not if the first token is such a timestamp: it can be wrong, and the words come after it.
        let at_clip_end = count > 1
            && matches!(progress.last, Last::Opening | Last::Closing)
            && self.rules.is_clip_end(progress.time);
        if at_clip_end {
            return Some(StopReason::ClipEnd);
        }
        if self.options.stop_on_repetition && count > TAIL {
            let mut tail = [0; TAIL];
            text.suffix(arena, &mut tail);
            if repeats_tail(&tail) {
                return Some(StopReason::Repetition);
            }
        }
        None
    }

    /// Whether `text` fails the entropy threshold.
    pub fn is_loop(&self, text: &Text) -> bool {
        let counted = text.counted(&self.rules);
        counted.len() > TAIL
            && entropy(&counted[counted.len() - TAIL..])
                < f64::from(self.options.thresholds.entropy)
    }

    /// The highest ranked text, or among equals the first. A repetition loop has confident tokens,
    /// so it only wins from other loops.
    fn best(&self, ended: Vec<Text>) -> Text {
        ended
            .into_iter()
            .map(|text| ((!self.is_loop(&text), text.rank()), text))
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

/// The tokens with the `count` highest scores, highest first, and among equals the lowest id first.
/// Fewer if the others are negative infinity.
fn likeliest(scores: &[f32], count: usize) -> Vec<u32> {
    let mut best = Vec::with_capacity(count + 1);
    extend_best(&mut best, count, scores.iter().copied().zip(0..));
    best.into_iter().map(|(_, id)| id).collect()
}

/// Tiles arrive in token order. Inserting after equals preserves the
/// lower token id on a tie, including across a tile boundary.
pub(super) fn extend_best(
    best: &mut Vec<(f32, u32)>,
    count: usize,
    scores: impl Iterator<Item = (f32, u32)>,
) {
    let mut lowest = if best.len() == count {
        best[count - 1].0
    } else {
        f32::NEG_INFINITY
    };
    for (score, id) in scores {
        if score > lowest {
            let at = best.partition_point(|&(other, _)| other >= score);
            best.insert(at, (score, id));
            best.truncate(count);
            if best.len() == count {
                lowest = best[count - 1].0;
            }
        }
    }
}

/// A random token, as likely as its score at `temperature` makes it.
fn draw(
    isa: Isa,
    scores: &[f32],
    temperature: f32,
    random: &mut Random,
) -> std::result::Result<u32, super::rules::InvalidScores> {
    let highest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    // The difference first, so that a low temperature cannot overflow the highest score.
    let mut weights: Vec<f32> = scores
        .iter()
        .map(|score| (score - highest) / temperature)
        .collect();
    isa.softmax(&mut weights);
    let mut left = random.next() * weights.iter().map(|&w| f64::from(w)).sum::<f64>();
    let mut token = None;
    for (&weight, id) in weights.iter().zip(0..).filter(|(weight, _)| **weight > 0.0) {
        token = Some(id);
        left -= f64::from(weight);
        if left < 0.0 {
            break;
        }
    }
    token.ok_or(super::rules::InvalidScores)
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

    #[test]
    fn the_likeliest_tokens_come_in_order() {
        let none = f32::NEG_INFINITY;
        let scores = [0.5, none, 2.0, 0.5, -1.0, 2.0];
        assert_eq!(likeliest(&scores, 1), [2]);
        assert_eq!(likeliest(&scores, 3), [2, 5, 0]);
        assert_eq!(likeliest(&scores, 6), [2, 5, 0, 3, 4]);
    }

    #[test]
    fn draws_follow_the_scores_and_the_temperature() {
        let scores = [0.0, f32::NEG_INFINITY, 3.0f32.ln()];
        let count = |temperature: f32| {
            let mut random = Random::new(1);
            let mut counts = [0u32; 3];
            for _ in 0..4000 {
                counts[index(
                    draw(Isa::detect(), &scores, temperature, &mut random)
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
        assert!(draw(Isa::detect(), &scores, 1.0, &mut random).is_err());
        scores[2] = 0.0;
        assert_eq!(draw(Isa::detect(), &scores, 1.0, &mut random).ok(), Some(2));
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
