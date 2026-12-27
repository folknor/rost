use super::super::{
    Isa,
    tests::{compute, noise},
};
use super::*;
use crate::Cancel;

/// Rows of 8 values, all different.
fn rows(count: u8) -> Vec<f32> {
    (0..count * 8).map(f32::from).collect()
}

/// What the cache keeps of `rows`.
fn kept(format: CacheFormat, rows: &[f32]) -> Vec<f32> {
    match format {
        CacheFormat::F32 => rows.to_vec(),
        CacheFormat::Bf16 => rows.iter().map(|&x| f32::from(Bf16::from(x))).collect(),
    }
}

#[test]
fn bf16_rounds_to_nearest_even_and_preserves_nan() {
    assert_eq!(Bf16::from(1.0), Bf16(0x3f80));
    // Halfway between two: to the even one, either way.
    assert_eq!(Bf16::from(f32::from_bits(0x3f80_8000)), Bf16(0x3f80));
    assert_eq!(Bf16::from(f32::from_bits(0x3f81_8000)), Bf16(0x3f82));
    assert_eq!(Bf16::from(f32::from_bits(0x3f80_8001)), Bf16(0x3f81));
    assert_eq!(Bf16::from(-0.0), Bf16(0x8000));
    assert_eq!(Bf16::from(f32::INFINITY), Bf16(0x7f80));
    assert_eq!(Bf16::from(f32::MAX), Bf16(0x7f80));
    assert!(f32::from(Bf16::from(f32::from_bits(0x7f80_0001))).is_nan());
    assert!(f32::from(Bf16::from(f32::NAN)).is_nan());
    for bits in [0x7f7f_7fff, 0x7f7f_8000, 0x7f80_0000, 0x7f80_0001] {
        for x in [f32::from_bits(bits), -f32::from_bits(bits)] {
            assert_eq!(
                CacheFormat::Bf16.keeps_finite(&[x]),
                f32::from(Bf16::from(x)).is_finite()
            );
        }
    }
    let mut line = Bf16Line::default();
    line.set(3, Bf16(0x1234));
    line.set(11, Bf16(0xabcd));
    assert_eq!(
        (line.get(3), line.get(11), line.0[3]),
        (Bf16(0x1234), Bf16(0xabcd), 0x1234_abcd)
    );
}

#[test]
fn rows_come_back_rounded_in_bf16() {
    let rows: Vec<f32> = rows(31).iter().map(|x| x * 1.001 + 0.3).collect();
    for isa in Isa::all() {
        for (first, count) in [(0, 31), (16, 15), (5, 7), (14, 17), (17, 1)] {
            let mut cache = compute(isa, 1).audio_cache(
                CacheShape {
                    heads: 2,
                    state: 4,
                    capacity: 33,
                },
                CacheFormat::Bf16,
            );
            cache.store(0, Rows::dense(&rows[..8 * first.max(1)], 8));
            let new: Vec<f32> = rows[..8 * count].iter().map(|x| -x).collect();
            cache.store(first, Rows::dense(&new, 8));
            let expected = [&rows[..8 * first], &new[..]].concat();
            check(cache.all(1), &[&kept(CacheFormat::Bf16, &expected)]);
        }
    }
}

fn check(cache: Run<'_>, expected: &[&[f32]]) {
    let expected = expected.concat();
    assert_eq!(cache.len * 8, expected.len());
    for (i, expected) in expected.as_chunks::<8>().0.iter().enumerate() {
        assert_eq!(cache.position(i), expected, "position {i}");
    }
}

#[test]
fn rows_come_back_wherever_the_chunks_are_cut() {
    let rows = rows(31);
    for isa in Isa::all() {
        for (first, count) in [(0, 31), (16, 15), (5, 7), (14, 17), (17, 1)] {
            let mut cache = compute(isa, 1).text_cache(CacheShape {
                heads: 2,
                state: 4,
                capacity: 33,
            });
            cache.store(0, Rows::dense(&rows[..8 * first.max(1)], 8));
            let new: Vec<f32> = rows[..8 * count].iter().map(|x| -x).collect();
            cache.store(first, Rows::dense(&new, 8));
            check(cache.first(cache.len(), 1), &[&rows[..8 * first], &new]);
        }
    }
}

#[test]
fn abandoned_writes_hide_the_suffix_and_can_be_retried() {
    let rows = rows(20);
    for isa in Isa::all() {
        let mut cache = compute(isa, 1).text_cache(CacheShape {
            heads: 2,
            state: 4,
            capacity: 33,
        });
        cache.store(0, Rows::dense(&rows, 8));
        {
            let mut abandoned = cache.0.begin(18, 15);
            abandoned.append(Rows::dense(&rows[..8 * 14], 8));
        }
        check(cache.first(cache.len(), 1), &[&rows[..8 * 18]]);
        cache.store(18, Rows::dense(&rows[..8], 8));
        check(cache.first(cache.len(), 1), &[&rows[..8 * 18], &rows[..8]]);
        cache.store(1, Rows::dense(&rows[..8], 8));
        check(cache.first(cache.len(), 1), &[&rows[..8], &rows[..8]]);
    }
}

#[test]
fn runs_can_be_cut_anywhere() {
    let mut cache = compute(Isa::detect(), 1).text_cache(CacheShape {
        heads: 1,
        state: 2,
        capacity: 9,
    });
    cache.store(0, Rows::dense(&[0.; 36], 4));
    let runs = [cache.causal(4, 3), cache.first(9, 0), cache.first(7, 2)];
    let seen = |runs: &[Run<'_>]| -> Vec<usize> {
        let each = runs
            .iter()
            .flat_map(|run| (0..run.queries).map(|i| run.seen(i)));
        each.collect()
    };
    for first in 0..5 {
        for end in first..=5 {
            let mut buf = runs;
            let some = Run::slice(&runs, first, end - first, &mut buf);
            assert_eq!(seen(some), [5, 6, 7, 7, 7][first..end]);
        }
    }
}

#[test]
fn only_chunks_that_were_written_are_initialized() {
    let rows = rows(20);
    for isa in Isa::all() {
        for format in [CacheFormat::F32, CacheFormat::Bf16] {
            let mut cache = compute(isa, 1).audio_cache(
                CacheShape {
                    heads: 2,
                    state: 4,
                    capacity: 1000,
                },
                format,
            );
            assert_eq!(cache.initialized(), 0);
            cache.store(0, Rows::dense(&rows, 8));
            let shape = *cache.all(1).shape;
            let elements = shape.size(20).0.next_multiple_of(LINE);
            assert_eq!(cache.initialized(), elements);
            // Used again, it keeps what it has and shows only what is written now.
            let other: Vec<f32> = rows[..24].iter().map(|x| -x).collect();
            cache.store(0, Rows::dense(&other, 8));
            assert_eq!(cache.initialized(), elements);
            let run = cache.all(1);
            check(run, &[&kept(format, &other)]);
            let visible = match run.source {
                Source::Rows(data) => data.len(),
                Source::Floats(data) => data.len() * LINE,
                Source::Audio(data) => data.lines() * LINE,
                #[cfg(feature = "bench")]
                Source::Adjacent(data) => data.lines() * LINE,
                Source::Bf16(data) => data.lines() * LINE,
            };
            assert_eq!(visible, shape.size(3).0);
        }
    }
}

/// The memory of a longer use is out of reach, but for lanes in the last chunk.
#[test]
fn views_end_with_the_chunk_of_the_last_visible_position() {
    let rows = vec![0.0; 8 * 100];
    let rows = Rows::dense(&rows, 8);
    let shape = CacheShape {
        heads: 2,
        state: 4,
        capacity: 100,
    };
    let elements = |run: Run<'_>| match run.source {
        Source::Rows(data) => data.len(),
        Source::Floats(data) => data.len() * LINE,
        #[cfg(feature = "bench")]
        Source::Adjacent(_) => unreachable!("text"),
        Source::Audio(_) | Source::Bf16(_) => unreachable!("text"),
    };
    for isa in Isa::all() {
        let compute = compute(isa, 1);
        let mut text = compute.text_cache(shape);
        text.store(0, rows);
        let size = |positions| text.shape().size(positions).0;
        for positions in [1, 16, 17, 40, 100] {
            assert_eq!(elements(text.first(positions, 2)), size(positions));
            assert_eq!(elements(text.causal(positions - 1, 1)), size(positions));
        }
        let sizes = [17, 3].map(size);
        for (positions, size) in [17, 3].into_iter().zip(sizes) {
            text.store(0, rows.slice(0, positions));
            assert_eq!(elements(text.causal(0, positions)), size);
            if isa != Isa::Scalar {
                assert_eq!(text.lines().len() * LINE, size);
            }
        }
    }
}

#[test]
#[should_panic(expected = "cannot fit")]
fn sizes_that_wrap_are_refused() {
    compute(Isa::detect(), 1).text_cache(CacheShape {
        heads: 1,
        state: usize::MAX,
        capacity: 1,
    });
}

#[test]
#[should_panic(expected = "missing")]
fn gaps_are_refused() {
    let mut cache = compute(Isa::detect(), 1).text_cache(CacheShape {
        heads: 1,
        state: 2,
        capacity: 3,
    });
    cache.store(1, Rows::dense(&[0.0; 4], 4));
}

/// Writes a whole window with `project`, as one product into all of `caches`.
fn project<const N: usize>(
    caches: &mut [AudioCache],
    positions: usize,
    compute: &Compute,
    per_loop: usize,
    project: impl Fn(&mut audio::AudioStrip<'_, '_, N>) + Sync,
) -> crate::Result<()> {
    let layers = caches.len();
    let mut window = AudioCache::begin(caches, positions);
    window
        .next(layers)
        .fill(compute.pool(), per_loop, Cancel::never(), project)?;
    window.publish();
    Ok(())
}

#[test]
fn each_strip_knows_its_columns_of_the_product() {
    const LAYERS: usize = 2;
    const HEADS: usize = 2;
    const STATE: usize = 4;
    for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
        let compute = compute(isa, 3);
        let mut caches = [(); LAYERS].map(|()| {
            compute.audio_cache(
                CacheShape {
                    heads: HEADS,
                    state: STATE,
                    capacity: 1,
                },
                CacheFormat::F32,
            )
        });
        let product = noise(LAYERS * 2 * STATE, 3);
        // Three heads in the first loop, one in the next.
        project::<2>(&mut caches, 1, &compute, 3, |strip| {
            let row = product[strip.source()..].first_chunk().expect("a strip");
            strip.write(0, row);
        })
        .expect("finite");
        for (cache, row) in caches.iter().zip(product.as_chunks::<{ 2 * STATE }>().0) {
            assert_eq!(cache.all(1).position(0), row);
        }
    }
}

/// Every way to leave a window incomplete, or to write more than it has, over a longer one.
#[test]
fn a_window_with_a_position_wrong_is_never_shown() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    type Strip<'h, 'a> = audio::AudioStrip<'h, 'a, 2>;
    // The last strip of the last head of the last layer, over 17 positions.
    let positions = |strip: &Strip<'_, '_>, last: &[usize]| {
        if strip.source() == 14 {
            last.to_vec()
        } else {
            (0..17).collect()
        }
    };
    let all: Vec<_> = (0..17).collect();
    let swapped: Vec<_> = (0..15).chain([16, 15]).collect();
    let twice: Vec<_> = (0..17).chain([16]).collect();
    let shape = CacheShape {
        heads: 2,
        state: 4,
        capacity: 33,
    };
    for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
        let compute = compute(isa, 1);
        let cases: [(&[usize], bool); 5] = [
            (&all, true),
            (&[], false),
            (&all[..16], false),
            (&swapped, false),
            (&twice, false),
        ];
        for format in [CacheFormat::F32, CacheFormat::Bf16] {
            for (last, good) in cases {
                let mut caches = [(); 2].map(|()| {
                    let mut cache = compute.audio_cache(shape, format);
                    cache.store(0, Rows::dense(&[1.0; 8 * 33], 8));
                    cache
                });
                let run = AssertUnwindSafe(|| {
                    project(&mut caches, 17, &compute, 2, |strip: &mut Strip<'_, '_>| {
                        for position in positions(strip, last) {
                            strip.write(position, &[2.0; 2]);
                        }
                        // Refused at once, though the last chunk has a lane for it.
                        let extra = AssertUnwindSafe(|| strip.write(17, &[9.0; 2]));
                        assert!(catch_unwind(extra).is_err());
                    })
                });
                assert_eq!(catch_unwind(run).is_ok(), good, "{last:?}");
                for cache in &caches {
                    assert_eq!(cache.len(), if good { 17 } else { 0 });
                }
            }
        }
    }
}

/// Neither a layer that no product took nor one with rows missing.
#[test]
fn a_window_is_shown_in_every_layer_or_in_none() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let product = noise(20 * 16, 9);
    let rows = Rows::dense(&product, 16);
    let shape = CacheShape {
        heads: 2,
        state: 4,
        capacity: 33,
    };
    for isa in Isa::all() {
        let compute = compute(isa, 1);
        for (layers, last, good) in [(2, 20, true), (2, 19, false), (1, 20, false)] {
            let mut caches = [(); 2].map(|()| {
                let mut cache = compute.audio_cache(shape, CacheFormat::Bf16);
                cache.store(0, Rows::dense(&[1.0; 8 * 33], 8));
                cache
            });
            let run = AssertUnwindSafe(|| {
                let mut window = AudioCache::begin(&mut caches, 20);
                for layer in 0..layers {
                    let rows = rows.columns(8 * layer, 8);
                    let mut to = window.next(1);
                    to.append(rows.slice(0, 7)).expect("finite");
                    let end = if layer == 1 { last } else { 20 };
                    to.append(rows.slice(7, end - 7)).expect("finite");
                }
                window.publish();
            });
            assert_eq!(catch_unwind(run).is_ok(), good);
            for (layer, cache) in caches.iter().enumerate() {
                assert_eq!(cache.is_empty(), !good);
                if good {
                    let own: Vec<_> = (0..20)
                        .flat_map(|i| rows.columns(8 * layer, 8).row(i))
                        .copied()
                        .collect();
                    check(cache.all(1), &[&kept(CacheFormat::Bf16, &own)]);
                }
            }
        }
    }
}

#[test]
fn a_row_without_room_is_refused() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    for layout in [Layout::Rows, Layout::Panels] {
        let shape = Shape::new(layout, 1, 19);
        let mut data = vec![0.0; shape.chunk().0];
        for (col, len, good) in [(0, 19, true), (17, 2, true), (17, 3, false), (19, 1, false)] {
            for key in [true, false] {
                let row = vec![1.0; len];
                let write = AssertUnwindSafe(|| {
                    Head::Floats(&mut data).write(shape, 0, col, key, &row);
                });
                assert_eq!(catch_unwind(write).is_ok(), good, "{col}, {len}");
            }
        }
        // Memory that is too short for the layout.
        let short = data.len() / 2;
        let write = AssertUnwindSafe(|| {
            Head::Floats(&mut data[..short / 2]).write(shape, 0, 0, true, &[1.0; 19]);
        });
        assert!(catch_unwind(write).is_err());
    }
}

#[test]
fn audio_strips_can_start_inside_a_line_and_leave_padding() {
    const STRIP: usize = 17;
    const WIDTH: usize = 3 * STRIP;
    const HEADS: usize = 2;
    const STATE: usize = HEADS * WIDTH;
    const COUNT: usize = LINE + 1;
    let rows: Vec<_> = (0..COUNT * 2 * STATE)
        .map(|i| f32::from(u16::try_from(i).expect("small")) / 3.0)
        .collect();
    for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
        let compute = compute(isa, 2);
        for format in [CacheFormat::F32, CacheFormat::Bf16] {
            let mut cache = compute.audio_cache(
                CacheShape {
                    heads: HEADS,
                    state: STATE,
                    capacity: COUNT,
                },
                format,
            );
            let caches = std::slice::from_mut(&mut cache);
            project::<STRIP>(caches, COUNT, &compute, HEADS, |strip| {
                for (position, row) in rows.as_chunks::<{ 2 * STATE }>().0.iter().enumerate() {
                    let part = row[strip.source()..].first_chunk().expect("a strip");
                    strip.write(position, part);
                }
            })
            .expect("finite");
            let run = cache.all(1);
            for (position, row) in kept(format, &rows)
                .as_chunks::<{ 2 * STATE }>()
                .0
                .iter()
                .enumerate()
            {
                assert_eq!(run.position(position), row);
            }
        }
    }
}

/// A head streams all positions of a strip, while text interleaves the
/// heads every 16 positions. Both must do exactly the same arithmetic.
#[test]
fn projected_planes_match_interleaved_attention_bit_for_bit() {
    const WIDTH: usize = 64;
    const STATE: usize = 3 * WIDTH;
    let shape = CacheShape {
        heads: 3,
        state: STATE,
        capacity: 513,
    };
    let product = noise(shape.capacity * 2 * STATE, 231);
    for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
        let team = compute(isa, 2);
        for format in [CacheFormat::F32, CacheFormat::Bf16] {
            let rows = kept(format, &product);
            let mut text = team.text_cache(shape);
            text.store(0, Rows::dense(&rows, 2 * STATE));
            let mut audio = team.audio_cache(shape, format);
            for (len, count) in [(513, 5), (257, 25), (32, 1), (17, 7)] {
                project::<32>(std::slice::from_mut(&mut audio), len, &team, 2, |strip| {
                    for (i, row) in product
                        .as_chunks::<{ 2 * STATE }>()
                        .0
                        .iter()
                        .take(len)
                        .enumerate()
                    {
                        strip.write(i, row[strip.source()..].first_chunk().expect("a strip"));
                    }
                })
                .expect("finite");
                let q = noise(count * STATE, 71);
                let attend = |run| {
                    let mut out = vec![0.; count * STATE];
                    team.attention(Rows::dense(&q, STATE), &[run], &mut out);
                    out.into_iter().map(f32::to_bits).collect::<Vec<_>>()
                };
                assert_eq!(attend(audio.all(count)), attend(text.first(len, count)));
            }
        }
    }
}
