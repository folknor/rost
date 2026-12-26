use super::*;

#[test]
fn attention_gives_each_run_its_own_view() {
    for isa in Isa::all() {
        let (heads, width) = (2, 3);
        let state = heads * width;
        let compute = compute(isa, 3);
        let source = |seed: u32| {
            let mut cache = compute.text_cache(CacheShape {
                heads,
                state,
                capacity: 8,
            });
            let rows = noise(5 * 2 * state, seed);
            cache.store(0, Rows::dense(&rows, 2 * state));
            (cache, rows)
        };
        let (a, a_rows) = source(6);
        let (b, b_rows) = source(7);
        let queries = noise(4 * state, 8);
        let runs = [a.causal(1, 3), b.first(5, 1)];
        let mut out = vec![9.0; 4 * state];
        compute.attention(Rows::dense(&queries, state), &runs, &mut out);

        let mut expected = Vec::new();
        let seen = [(&a_rows, 2), (&a_rows, 3), (&a_rows, 4), (&b_rows, 5)];
        for (query, (rows, seen)) in queries.chunks_exact(state).zip(seen) {
            for head in 0..heads {
                let part = head * width..(head + 1) * width;
                let q = &query[part.clone()];
                let rows: Vec<_> = rows.chunks_exact(2 * state).take(seen).collect();
                let weight = |row: &&[f32]| {
                    let k = &row[part.clone()];
                    let dot: f32 = q.iter().zip(k).map(|(a, b)| a * b).sum();
                    (dot / 3.0f32.sqrt()).exp()
                };
                let total: f32 = rows.iter().map(weight).sum();
                for i in part.clone() {
                    let sum: f32 = rows.iter().map(|r| weight(r) * r[state + i]).sum();
                    expected.push(sum / total);
                }
            }
        }
        assert_close(&out, &expected, 1e-5);
    }
}

#[test]
#[should_panic(expected = "of 2 positions")]
fn attention_cannot_see_unwritten_positions() {
    // The bounds check runs before dispatch to a kernel.
    let compute = compute(Isa::Scalar, 1);
    let mut cache = compute.text_cache(CacheShape {
        heads: 1,
        state: 2,
        capacity: 8,
    });
    cache.store(0, Rows::dense(&[0.0; 8], 4));
    let run = cache.first(3, 1);
    compute.attention(Rows::dense(&[0.0; 2], 2), &[run], &mut [0.0; 2]);
}

#[test]
fn a_short_neighbour_does_not_change_a_split_softmax() {
    // An uneven number of heads, clipped final panel and peaks far
    // apart. Only one position should contribute to the long query.
    let mut data = vec![0.0; 401 * 4];
    for row in data.as_chunks_mut::<4>().0 {
        row[2..].fill(0.25);
    }
    for peak in [10, 170, 400] {
        data[4 * peak..][..4].copy_from_slice(&[100., 100., 3., -2.]);
        for isa in Isa::all() {
            let serial = compute(isa, 1);
            let mut cache = serial.text_cache(CacheShape {
                heads: 2,
                state: 2,
                capacity: 401,
            });
            cache.store(0, Rows::dense(&data, 4));
            let run = |n| cache.first(n, 1);
            let queries = Rows::dense(&[1.0; 4], 2);
            let mut out = [0.; 4];
            compute(isa, 3).attention(queries, &[run(10), run(401)], &mut out);
            assert_close(&out, &[0.25, 0.25, 3., -2.], 1e-6);
            let mut alone = [0.; 2];
            serial.attention(queries.slice(0, 1), &[run(10)], &mut alone);
            assert_eq!(bits(&out[..2]), bits(&alone));
        }
        data[4 * peak..][..4].copy_from_slice(&[0., 0., 0.25, 0.25]);
    }
}

/// Whole and split histories in one block, split groups of several queries that do not start at
/// the first row, and as many groups as a block can have.
#[test]
fn runs_in_a_block_do_not_change_each_other() {
    let (heads, state) = (3, 60);
    let capacity = WHOLE + 44;
    let rows = noise(2 * state * capacity, 23);
    let data = noise(24 * state, 24);
    let queries = Rows::dense(&data, state);
    for isa in vectors() {
        let serial = compute(isa, 1);
        let mut cache = serial.text_cache(CacheShape {
            heads,
            state,
            capacity,
        });
        cache.store(0, Rows::dense(&rows, 2 * state));
        let each: Vec<Run<'_>> = (0..24).map(|i| cache.first(WHOLE - 6 + i, 1)).collect();
        let mixed = [
            cache.first(9, 3),
            cache.first(capacity, 4),
            cache.causal(capacity - 17, 10),
            cache.first(WHOLE, 2),
            cache.first(WHOLE + 1, 5),
        ];
        for runs in [&each[..], &mixed] {
            let mut expected = Vec::new();
            for run in runs {
                for i in 0..run.queries() {
                    let mut row = vec![0.0; state];
                    let query = queries.slice(expected.len() / state, 1);
                    let alone = cache.first(run.seen(i), 1);
                    serial.attention(query, &[alone], &mut row);
                    expected.extend(row);
                }
            }
            // From four threads on all 24 rows are one block. Heads divide evenly over three.
            for threads in [1, 3, 4, 5, 6] {
                let mut got = vec![0.0; expected.len()];
                compute(isa, threads).attention(queries, runs, &mut got);
                assert_eq!(bits(&got), bits(&expected), "{isa:?}, {threads} threads");
            }
        }
    }
}

#[test]
fn attention_of_any_shape_matches_the_scalar_kernels() {
    for (heads, width) in [(3, 20), (2, 64), (1, 1)] {
        for (count, len) in [
            (1, 1),
            (5, 16),
            (5, 281),
            (7, 17),
            (30, 150),
            (200, 33),
            (3, 280),
            (13, 265),
        ] {
            check_attention(heads, heads * width, count, len);
        }
    }
}

fn check_attention(heads: usize, state: usize, count: usize, len: usize) {
    let queries = noise(count * state, 19);
    let queries = Rows::dense(&queries, state);
    let rows = noise(2 * state * len, 20);
    let run = |isa, threads, seen| {
        let compute = compute(isa, threads);
        let mut cache = compute.text_cache(CacheShape {
            heads,
            state,
            capacity: 300,
        });
        // What an earlier use left behind must not be seen. It is finite, since a result that is not
        // makes the kernels replay the query from what is visible.
        let old = vec![1e12; 2 * state * 300];
        cache.store(0, Rows::dense(&old, 2 * state));
        cache.store(0, Rows::dense(&rows, 2 * state));
        let run = if let Some(before) = seen {
            cache.causal(before, count)
        } else {
            cache.first(len, count)
        };
        let mut out = vec![9.0; count * state];
        compute.attention(queries, &[run], &mut out);
        out
    };
    for seen in [None].into_iter().chain(len.checked_sub(count).map(Some)) {
        let expected = run(Isa::Scalar, 1, seen);
        for isa in vectors() {
            let got = run(isa, 1, seen);
            assert_close(&got, &expected, 1e-6);
            for threads in [2, 5] {
                assert_eq!(bits(&got), bits(&run(isa, threads, seen)));
            }
        }
    }
}

/// The same history must give the same bits as one contiguous cache, wherever
/// the prefix ends. A wide run is cut into different blocks by the two pools.
#[test]
fn shared_histories_match_independent_caches_bit_for_bit() {
    use crate::beams::BeamStorage;
    for isa in Isa::all() {
        let one = compute(isa, 1);
        let many = compute(isa, 4);
        for (heads, width, beams, shared, depth) in [
            (2, 64, 5, 399, 1),
            // Both boundaries inside ancestry panels, then one in
            // the prefix and one in a panel. Neither prefix is aligned.
            (2, 19, 5, 113, 287),
            (2, 19, 5, 177, 223),
            (3, 19, 5, 15, 18),
            (2, 64, 5, 64, 3),
            // Partial and full vectors after a panel, with nonadjacent siblings.
            (2, 64, 5, 36, 20),
            (2, 64, 5, 37, 24),
            (2, 64, 5, 37, 25),
            (2, 64, 5, 225, 32),
            // Split the same run across query tiles.
            (1, 64, 33, 37, 29),
            (1, 1, 2, 1, 1),
            (2, 9, 33, 17, 37),
            (2, 64, 5, 3, 128),
            (2, 64, 5, 3, 95),
        ] {
            let state = heads * width;
            let stride = state * 2;
            let queries = noise(state * beams, 43);
            let queries = Rows::dense(&queries, state);
            let common = noise(stride * shared, 44);
            let shape = CacheShape {
                heads,
                state,
                capacity: shared + depth,
            };
            let mut storage = BeamStorage::default();
            let mut cache = storage.texts(&one, beams, 1, shape);
            let mut prompt = cache.prompt(shared);
            prompt.layer(0, Rows::dense(&common, stride));
            prompt.finish().publish();
            let suffix = noise(stride * beams * depth, 45);
            let mut histories = vec![common];
            let mut got = vec![0.; state * beams];
            for (i, rows) in suffix.chunks_exact(stride * beams).enumerate() {
                // Keep two lineages alive across many panels, with siblings
                // sometimes adjacent and sometimes separated by other beams.
                let parents: Vec<_> = (0..beams)
                    .map(|b| match i {
                        0 => 0,
                        // Beam 0 and beam 1 keep distinct histories until the late collapse.
                        96 => 1,
                        _ if i.is_multiple_of(3) => b % 2,
                        _ if b < 2 => 1 - b,
                        _ => b,
                    })
                    .collect();
                let mut step = cache.begin(&many, &parents);
                histories = parents
                    .iter()
                    .zip(rows.chunks_exact(stride))
                    .map(|(&p, row)| {
                        let mut history = histories[p].clone();
                        history.extend_from_slice(row);
                        history
                    })
                    .collect();
                let run = step.layer(0, Rows::dense(rows, stride));
                if i + 1 == depth {
                    one.attention(queries, &[run], &mut got);
                    let mut parallel = vec![0.; got.len()];
                    many.attention(queries, &[run], &mut parallel);
                    assert_eq!(bits(&got), bits(&parallel));
                }
                step.finish().publish();
            }
            for (i, history) in histories.iter().enumerate() {
                let mut cache = one.text_cache(CacheShape {
                    heads,
                    state,
                    capacity: shared + depth,
                });
                cache.store(0, Rows::dense(history, stride));
                let run = cache.first(cache.len(), 1);
                let mut expected = vec![0.0; state];
                one.attention(queries.slice(i, 1), &[run], &mut expected);
                assert_eq!(
                    bits(&got[i * state..][..state]),
                    bits(&expected),
                    "{isa:?}, beam {i}, prefix {shared}"
                );
            }
        }
    }
}

/// Keys and values in 16 bits give what `f32` ones holding the same rounded values give, to the bit,
/// and the scalar kernels agree as they do for `f32`.
#[test]
fn attention_to_bf16_matches_rounded_floats() {
    use super::buffer::Bf16;
    for (heads, width) in [(3, 20), (2, 64), (1, 1)] {
        let state = heads * width;
        for (count, len) in [(1, 1), (5, 16), (7, 17), (3, 150), (5, 281), (6, 280)] {
            let queries = noise(count * state, 19);
            let queries = Rows::dense(&queries, state);
            let rows = noise(2 * state * len, 20);
            let rounded: Vec<f32> = rows.iter().map(|&x| f32::from(Bf16::from(x))).collect();
            let run = |isa, threads, format, rows: &[f32]| {
                let compute = compute(isa, threads);
                let mut cache = compute.audio_cache(
                    CacheShape {
                        heads,
                        state,
                        capacity: 300,
                    },
                    format,
                );
                let old = vec![-1e12; 2 * state * 300];
                cache.store(0, Rows::dense(&old, 2 * state));
                cache.store(0, Rows::dense(rows, 2 * state));
                let run = cache.all(count);
                let mut out = vec![9.0; count * state];
                compute.attention(queries, &[run], &mut out);
                out
            };
            let expected = run(Isa::Scalar, 1, CacheFormat::Bf16, &rows);
            assert_eq!(
                bits(&expected),
                bits(&run(Isa::Scalar, 1, CacheFormat::F32, &rounded))
            );
            for isa in vectors() {
                let got = run(isa, 1, CacheFormat::Bf16, &rows);
                assert_eq!(bits(&got), bits(&run(isa, 1, CacheFormat::F32, &rounded)));
                assert_close(&got, &expected, 1e-6);
            }
        }
    }
}

#[test]
fn flash_matches_scalar_across_tiles() {
    for (heads, width) in [(2, 64), (3, 17)] {
        let state = heads * width;
        let tile = POSITIONS;
        // Include the full Whisper window as well as the moving tile boundaries.
        for len in [tile - 1, tile, tile + 1, 2 * tile, 2 * tile + 1, 1500] {
            let capacity = len + HISTORY;
            let qkv = noise(len * 3 * state, 42);
            let run = |isa, threads| {
                let compute = compute(isa, threads);
                let mut window = compute.window_heads(CacheShape {
                    heads,
                    state,
                    capacity,
                });
                let old = vec![1e12; capacity * 3 * state];
                window.store(Rows::dense(&old, 3 * state));
                window.store(Rows::dense(&qkv, 3 * state));
                let mut out = vec![0.; len * state];
                compute.window_attention(&window, &mut out);
                out
            };
            let expected = run(Isa::Scalar, 1);
            for isa in vectors() {
                let got = run(isa, 1);
                assert_close(&got, &expected, 2e-6);
            }
        }
    }
}

#[test]
fn causal_tiles_follow_each_query_across_partition_boundaries() {
    const WIDTH: usize = 40;
    let before = WHOLE - 23;
    let capacity = before + 116;
    let values = noise(2 * WIDTH * capacity, 80);
    let data = noise(116 * WIDTH, 81);
    let queries = Rows::dense(&data, WIDTH);
    for isa in vectors() {
        let serial = compute(isa, 1);
        let mut cache = serial.text_cache(CacheShape {
            heads: 2,
            state: WIDTH,
            capacity,
        });
        cache.store(0, Rows::dense(&values, 2 * WIDTH));
        let mut expected = vec![0.; data.len()];
        for (i, row) in expected.as_chunks_mut::<WIDTH>().0.iter_mut().enumerate() {
            let run = cache.first(before + 1 + i, 1);
            serial.attention(queries.slice(i, 1), &[run], row);
        }
        for threads in [1, 3, 6] {
            let team = compute(isa, threads);
            let mut got = vec![0.; data.len()];
            let run = cache.causal(before, 116);
            team.pool()
                .region(|| team.attention(queries, &[run], &mut got));
            assert_eq!(bits(&expected), bits(&got));
        }
    }
}

#[test]
fn attention_keeps_finite_means_across_tiles_and_pieces() {
    // Head 0 overflows inside a tile or piece, head 1 only in the decoder
    // merge. Head 2 gets a new maximum after overflow, head 3 its first
    // finite score after a stretch of negative infinities.
    let queries = Rows::dense(&[0.0, 0.0, 1.0, 2.0], 4);
    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 3);
        for len in [10, POSITIONS, POSITIONS + 1, WHOLE - 1, WHOLE, WHOLE + 1] {
            let shape = CacheShape {
                heads: 4,
                state: 4,
                capacity: len,
            };
            let large = if len == 10 { f32::MAX } else { 1e37 };
            let mut data = vec![[0., 0., 0., f32::MIN, large, -2e36, 1e37, 1.]; len];
            data[len - 1] = [0., 0., 120., 0., large, -2e36, -3., 7.];
            let rows = Rows::dense(data.as_flattened(), 8);
            let mut window = serial.window_heads(shape);
            let with_queries: Vec<[f32; 12]> = data
                .iter()
                .map(|&[a, b, c, d, e, f, g, h]| [0., 0., 1., 2., a, b, c, d, e, f, g, h])
                .collect();
            window.store(Rows::dense(with_queries.as_flattened(), 12));
            let mut text = serial.text_cache(shape);
            text.store(0, rows);
            let run = |team: &Compute| {
                let mut out = [0.; 8];
                let mut all = vec![0.; 4 * len];
                team.window_attention(&window, &mut all);
                out[..4].copy_from_slice(&all[4 * (len - 1)..]);
                team.attention(queries, &[text.first(len, 1)], &mut out[4..]);
                out
            };
            let got = run(&serial);
            assert_eq!(bits(&got), bits(&run(&parallel)));
            for head in got.as_chunks::<4>().0 {
                assert_close(&[head[0] / large, head[1] / -2e36], &[1., 1.], 1e-5);
                assert_close(&head[2..], &[-3., 7.], 1e-5);
            }
        }
    }
}

#[test]
fn wide_attention_reads_the_last_strip_and_only_visible_positions() {
    let visible = WHOLE + 1;
    let shape = CacheShape {
        heads: 1,
        state: 19,
        capacity: visible + 1,
    };
    let mut data = vec![[0.; 38]; shape.capacity];
    let large = 2.0_f32.powi(123);
    for row in &mut data[..visible] {
        row[19] = 3.;
        row[37] = large;
    }
    data[visible].fill(f32::NAN);
    let queries = Rows::dense(&[0.; 19], 19);
    for isa in vectors() {
        let team = compute(isa, 3);
        let mut audio = team.audio_cache(shape, CacheFormat::Bf16);
        audio.store(0, Rows::dense(data[..visible].as_flattened(), 38));
        let mut text = team.text_cache(shape);
        text.store(0, Rows::dense(data.as_flattened(), 38));
        for run in [audio.all(1), text.causal(WHOLE, 1)] {
            let mut out = [0.; 19];
            team.attention(queries, &[run], &mut out);
            assert_eq!(bits(&out), bits(&data[0][19..]));
        }
    }
}

#[test]
fn wide_attention_follows_each_beam_through_panels_and_recent_rows() {
    for isa in vectors() {
        let team = compute(isa, 3);
        let shape = CacheShape {
            heads: 1,
            state: 1,
            capacity: WHOLE + 1,
        };
        let mut storage = crate::beams::BeamStorage::default();
        let mut beams = storage.texts(&team, 2, 1, shape);
        let prefix = [[0., 1e37]; WHOLE - HISTORY];
        let mut prompt = beams.prompt(prefix.len());
        prompt.layer(0, Rows::dense(prefix.as_flattened(), 2));
        prompt.finish().publish();
        // The prefix overflows. The next panel shares the maximum
        // with the newest row, but their values follow different parents.
        for i in 0..HISTORY {
            let mut step = beams.begin(&team, if i == 0 { &[0, 0] } else { &[0, 1] });
            step.layer(0, Rows::dense(&[120., 1., 120., -1.], 2));
            step.finish().publish();
        }
        let mut step = beams.begin(&team, &[1, 0]);
        let run = step.layer(0, Rows::dense(&[120., 33., 120., 18.], 2));
        let mut out = [0.; 2];
        team.attention(Rows::dense(&[1.; 2], 1), &[run], &mut out);
        assert_close(&out, &[1., 2.], 1e-6);
    }
}

/// The same window after one of large positive numbers and after one of large negative ones. With
/// queries of zeros every position counts the same, so one too many shows in the mean. The others like
/// the keys of one of the old windows best.
#[test]
fn a_shorter_window_shows_nothing_of_the_ones_before() {
    // Around a chunk, the tiles of the encoder and the split of the decoder.
    let cuts = [HISTORY, 2 * HISTORY, POSITIONS, WHOLE];
    let lengths = cuts.iter().flat_map(|&cut| [cut - 1, cut, cut + 1]);
    let lengths: Vec<_> = [1].into_iter().chain(lengths).collect();
    for (heads, width) in [(1, 1), (2, 17), (3, 19), (2, 32), (1, 51), (2, 64)] {
        for &len in &lengths {
            for isa in Isa::all() {
                let team = compute(isa, 2);
                for old in [1e12, -1e12] {
                    check_after_a_longer_window(&team, heads, width, len, old);
                }
            }
        }
    }
}

fn check_after_a_longer_window(team: &Compute, heads: usize, width: usize, len: usize, old: f32) {
    let state = heads * width;
    let shape = CacheShape {
        heads,
        state,
        capacity: len + 2 * HISTORY,
    };
    let old = vec![old; shape.capacity * 2 * state];
    let old = Rows::dense(&old, 2 * state);
    // Every key is zero, so no query tells them apart. The value is all that differs.
    let values: Vec<_> = (0..5u8)
        .cycle()
        .map(|x| f32::from(x) + 1.0)
        .take(len)
        .collect();
    let mut rows = vec![0.0; len * 2 * state];
    for (row, &value) in rows.chunks_exact_mut(2 * state).zip(&values) {
        row[state..].fill(value);
    }
    let rows = Rows::dense(&rows, 2 * state);
    let mean = |seen: usize| {
        let count = f32::from(u16::try_from(seen).expect("short"));
        values[..seen].iter().sum::<f32>() / count
    };
    let count = 3.min(len);

    let mut window = team.window_heads(shape);
    let mut text = team.text_cache(shape);
    text.store(0, old);
    text.store(0, rows);
    let audio = [CacheFormat::F32, CacheFormat::Bf16].map(|format| {
        let mut audio = team.audio_cache(shape, format);
        audio.store(0, old);
        audio.store(0, rows);
        audio
    });
    for query in [0.0, 1.0, -1.0] {
        let queries = vec![query; count * state];
        let queries = Rows::dense(&queries, state);
        let near = |out: &[f32], seen: &dyn Fn(usize) -> usize| {
            out.chunks_exact(state).enumerate().all(|(i, row)| {
                let expected = mean(seen(i));
                row.iter().all(|x| (x - expected).abs() < 1e-4)
            })
        };
        let context = format!("{:?}, {shape:?}, {len} seen, {query}", team.isa());
        // Not a value that a kernel could leave as it is.
        let blank = || vec![-7.0; count * state];

        // Every position asks, and what is left in the queries is as wrong as in the rest.
        let with_queries = |query: f32, rows: Rows<'_>| -> Vec<f32> {
            (0..rows.count())
                .flat_map(|i| std::iter::repeat_n(&query, state).chain(rows.row(i)))
                .copied()
                .collect()
        };
        window.store(Rows::dense(&with_queries(old.row(0)[0], old), 3 * state));
        window.store(Rows::dense(&with_queries(query, rows), 3 * state));
        let mut out = vec![-7.0; len * state];
        team.window_attention(&window, &mut out);
        assert!(near(&out, &|_| len), "window, {context}");
        for run in [
            audio[0].all(count),
            audio[1].all(count),
            text.first(len, count),
        ] {
            let mut out = blank();
            team.attention(queries, &[run], &mut out);
            assert!(near(&out, &|_| len), "whole, {context}");
            // With zeros this would show it if the kernels read one lane too many.
            let spare = team.isa() != Isa::Scalar && !len.is_multiple_of(HISTORY);
            if spare && query.abs() < 0.5 {
                let more = Run {
                    len: len + 1,
                    ..run
                };
                let mut out = blank();
                team.attention(queries, &[more], &mut out);
                assert!(!near(&out, &|_| len), "control, {context}");
            }
        }
        let before = len - count;
        let mut out = blank();
        team.attention(queries, &[text.causal(before, count)], &mut out);
        assert!(near(&out, &|i| before + i + 1), "causal, {context}");
    }
}
