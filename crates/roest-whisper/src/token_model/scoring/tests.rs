use super::*;
use crate::kernels::{Compute, Epilogue, Linear, Rows};
use crate::token_model::Window;
use crate::vocab::{SpecialTokens, Vocab};
use crate::{ContextLength, Frames, Positions};
use std::num::NonZeroUsize;

#[test]
fn tiles_match_raw_probabilities_and_ties_including_mixed_draws() {
    for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
        for threads in [1, 6] {
            let compute =
                Compute::new(isa, NonZeroUsize::new(threads).expect("threads")).expect("pool");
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
    let product = c.vector_product(&layer).expect("vector kernel");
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
            let answers = c
                .pool()
                .region(|| tiles.score(product, input, &requests))
                .expect("rank requests");
            assert_eq!(answers.len(), requests.len());
            for (i, (request, answer)) in requests.iter().zip(answers).enumerate() {
                let row = &mut raw[i * size..][..size];
                match (request, answer) {
                    (Selection::Raw, Output::Raw) => {
                        let mut got = vec![0.; size];
                        tiles.raw(i, &mut got);
                        assert_eq!(row, got);
                    }
                    (Selection::Rank(rank), Output::Ranked(result)) => {
                        let expected = rank.raw(c.isa(), row).expect("raw");
                        let got = result.expect("valid");
                        assert_eq!(expected.total.to_bits(), got.total.to_bits());
                        assert_eq!(expected.best, got.best);
                        if rank.progress.last == Last::Words && rank.beam.get() == 8 {
                            let has = |token| got.best.iter().any(|&(_, id)| id == token);
                            assert_eq!(has(1023), !suppress);
                            assert!(has(special.end_of_text));
                            assert_eq!(
                                has(special.timestamp_begin + 1086),
                                rank.progress.finished.is_some()
                            );
                            assert!(!has(special.timestamp_begin + 1500));
                        }
                    }
                    _ => panic!("wrong row kind"),
                }
            }
        }
    }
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
