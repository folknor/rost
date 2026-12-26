use super::*;
use crate::kernels::{Compute, Epilogue, Linear, Rows};
use crate::token_model::Window;
use crate::vocab::{SpecialTokens, Vocab};
use crate::{ContextLength, Frames, Positions};

#[test]
fn tiles_match_whole_rows_and_ties_including_mixed_draws() {
    for isa in Isa::all() {
        for threads in [1, 6] {
            let compute = crate::kernels::tests::compute(isa, threads);
            for size in [51864, 51865, 51866] {
                compare(&compute, size);
            }
        }
    }
}

fn compare(c: &Compute, size: usize) {
    let special = SpecialTokens::for_vocab_size(size).expect("vocab");
    let mut pieces = vec![b"a".to_vec(); 2050];
    pieces[1023] = b"(".to_vec();
    pieces[1024] = b" ".to_vec();
    let vocab = Vocab::scripted(pieces, special);
    let window = Window {
        start: Frames::ZERO,
        length: ContextLength::FULL,
        remaining: Frames::new(2181),
    };
    let mut bias: Vec<_> = (0..size)
        .map(|i| f32::from(u8::try_from(i % 193).expect("byte")) / 31.)
        .collect();
    for id in [1, 1023, 1024, 2047, 4096] {
        bias[id] = 15.;
    }
    // EOT and both clip-ending timestamps tie. After a finished
    // segment, EOT leaves the last words for the next window.
    bias[index(special.end_of_text)] = 12.;
    bias[index(special.timestamp_begin) + 1086] = 12.;
    bias[size - 1] = 12.;
    let layer = Linear {
        weight: c.matrix_f32(size, 1, &vec![0.; size]).expect("matrix"),
        bias: Some(bias),
    };
    let mut tiles = Tiles::default();
    for suppress in [false, true] {
        let rules = Rules::new(&vocab, window, true, suppress);
        let rank = |last, width, finished: Option<usize>| {
            Selection::Rank(RankRequest {
                rules: &rules,
                progress: Progress {
                    last,
                    time: Positions::new(5),
                    finished: finished.map(Positions::new),
                },
                beam: BeamWidth::new(width).expect("width"),
            })
        };
        let closing = rank(Last::Closing, 5, Some(5));
        for requests in [
            vec![
                Selection::Raw,
                rank(Last::Words, 8, None),
                rank(Last::Words, 8, Some(4)),
                rank(Last::Opening, 1, None),
                rank(Last::Nothing, 5, None),
                closing,
                Selection::Raw,
            ],
            vec![closing],
            vec![rank(Last::Opening, 5, None), rank(Last::Words, 1, None)],
        ] {
            let x = vec![1.; requests.len()];
            let input = Rows::dense(&x, 1);
            let mut raw = vec![0.; size * x.len()];
            c.linear(&layer, input, &mut raw, Epilogue::Store);
            let questions: Vec<_> = (0..)
                .zip(&requests)
                .map(|(row, &selection)| Question { row, selection })
                .collect();
            let asked = requests.iter().filter(|r| matches!(r, Selection::Raw));
            let kept = asked.map(|_| Vec::new()).collect();
            let answers = c
                .pool()
                .region(|| tiles.score(c, &layer, input, &questions, kept));
            assert_eq!(answers.len(), requests.len());
            for (i, (request, answer)) in requests.iter().zip(answers).enumerate() {
                let row = &raw[i * size..][..size];
                match (request, answer) {
                    (Selection::Raw, Answer::Raw(scores)) => assert_eq!(row, scores),
                    (Selection::Rank(rank), Answer::Ranked(result)) => {
                        let expected = rank.whole(c.isa(), row).expect("whole");
                        let got = result.expect("valid");
                        assert_eq!(expected.total.to_bits(), got.total.to_bits());
                        assert_eq!(expected.best, got.best);
                        if rank.progress.last == Last::Words && rank.beam.get() == 8 {
                            let has = |token| got.best.iter().any(|&(_, id)| id == token);
                            assert_eq!(has(1023), !suppress);
                            assert!(has(special.end_of_text));
                            assert!(has(special.timestamp_begin + 1086));
                            assert!(!has(special.timestamp_begin + 1500));
                        }
                    }
                    _ => panic!("wrong row kind"),
                }
            }
        }
    }
}

/// What a rank request means, on the whole row at once: every step in its order, and a full sort.
fn by_the_rules(rank: &RankRequest<'_>, scores: &[f32]) -> Vec<(f32, u32)> {
    let none = f32::NEG_INFINITY;
    let mut scores = scores.to_vec();
    let (end, times) = (rank.rules.end_token(0), rank.rules.timestamps(0));
    rank.rules.mask_suffix(0, &mut scores, &rank.progress);
    let word = scores[..times].iter().copied().fold(none, f32::max);
    let mass: f64 = scores[times..]
        .iter()
        .map(|&x| (f64::from(x) - f64::from(word)).exp())
        .sum();
    if mass > 1.0 {
        scores[..times].fill(none);
    }
    let mut count = rank.count();
    let sorted = |scores: &[f32], first: usize| {
        let mut all: Vec<_> = scores.iter().copied().zip(ids(first)).collect();
        all.retain(|x| x.0 > none);
        // The two zeros tie, unlike in a total order.
        all.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("numbers"));
        all
    };
    let mut best = sorted(&scores[..end], 0);
    best.truncate(count);
    if rank.beam != BeamWidth::GREEDY {
        count += usize::from(rank.rules.merge_clip_ends(0, &mut scores, &rank.progress));
        count += usize::from(scores[end].is_finite());
    }
    best.extend(sorted(&scores[end..], end));
    best.sort_by(|a, b| b.0.partial_cmp(&a.0).expect("numbers"));
    best.truncate(count);
    best
}

/// Few different scores, so that nearly all of them tie, over a vocabulary with several units of
/// words. Which kinds of tokens are likely changes from round to round, and some are ruled out. A draw
/// from the same row has the same total.
#[test]
fn candidates_are_those_of_a_full_sort() {
    let special = SpecialTokens::for_vocab_size(51_865).expect("vocab");
    let special = SpecialTokens {
        end_of_text: 600,
        no_timestamps: 611,
        timestamp_begin: 612,
        ..special
    };
    let vocab = Vocab::scripted(Vec::new(), special);
    let window = Window {
        start: Frames::ZERO,
        length: Positions::new(100).try_into().expect("context"),
        remaining: Frames::new(150),
    };
    let rules = Rules::new(&vocab, window, true, false);
    let size = 612 + 150;
    let random = crate::stimulus::random(5).map(|x| usize::try_from(x >> 8).expect("an index"));
    let mut random = random.into_iter();
    let mut next = |below: usize| random.next().expect("endless") % below;
    let isa = Isa::detect();
    let (mut only_times, mut empty) = (0, 0);
    for round in 0..4000 {
        let mut scores = vec![f32::NEG_INFINITY; size];
        // None at all, a few or most of the words, the end token and the timestamps.
        for (tokens, most) in [(0..600, 40), (600..601, 1), (612..size, 30)] {
            let base = next(5);
            let zero = [0.0, -0.0][next(2)];
            for _ in 0..next(most + 1) {
                let at = tokens.start + next(tokens.len());
                let score = f32::from(u8::try_from(base + next(3)).expect("small"));
                scores[at] = if score == 0.0 { zero } else { score };
            }
        }
        let last = [Last::Nothing, Last::Words, Last::Opening, Last::Closing][round % 4];
        let rank = RankRequest {
            rules: &rules,
            progress: Progress {
                last,
                time: Positions::new(if last == Last::Nothing { 0 } else { next(90) }),
                finished: None,
            },
            beam: BeamWidth::new([1, 2, 5][next(3)]).expect("width"),
        };
        if last == Last::Closing {
            // What is masked can be anything.
            scores[next(600)] = [f32::NAN, f32::INFINITY, f32::MAX][next(3)];
        }
        let expected = by_the_rules(&rank, &scores);
        let ranked = rank.whole(isa, &scores).ok();
        let best = ranked.as_ref().map(|ranked| ranked.best.clone());
        let possible = Some(expected.clone()).filter(|best| !best.is_empty());
        assert_eq!(best, possible, "{round}: {last:?}");
        let drawn = rules.restrict(isa, &mut scores, &rank.progress).ok();
        assert_eq!(
            drawn.map(|drawn| drawn.total.to_bits()),
            ranked.map(|ranked| ranked.total.to_bits()),
            "{round}: {last:?}"
        );
        empty += usize::from(expected.is_empty());
        only_times += usize::from(expected.first().is_some_and(|best| best.1 >= 612));
    }
    assert!(
        only_times > 500 && (50..2000).contains(&empty),
        "{only_times}, {empty}"
    );
}

#[test]
fn the_likeliest_tokens_come_in_order() {
    let likeliest = |scores: &[f32], count| {
        let mut best = Vec::new();
        extend_best(&mut best, count, scores.iter().copied().zip(0..));
        best.into_iter().map(|(_, id)| id).collect::<Vec<_>>()
    };
    let none = f32::NEG_INFINITY;
    let scores = [0.5, none, 2.0, 0.5, -1.0, 2.0];
    assert_eq!(likeliest(&scores, 1), [2]);
    assert_eq!(likeliest(&scores, 3), [2, 5, 0]);
    assert_eq!(likeliest(&scores, 6), [2, 5, 0, 3, 4]);
}
