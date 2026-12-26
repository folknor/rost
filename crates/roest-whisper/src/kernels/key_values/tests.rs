use super::super::{Isa, tests::compute};
use super::*;
use crate::Cancel;

/// Rows of 8 values, all different.
fn rows(count: u8) -> Vec<f32> {
    (0..count * 8).map(f32::from).collect()
}

/// What `cache`, with two heads of two values, holds at `position`, laid out as it was stored.
fn read(run: Run<'_>, position: usize) -> Vec<f32> {
    let shape = *run.shape;
    let lane = position % shape.lanes();
    let get = |i: usize, offset| {
        let at: usize = shape.head(i / 2, shape.slot(position)).0 + offset;
        match run.source {
            Source::Rows(data) => data[at],
            Source::Floats(data) => data[at / LINE].0[at % LINE],
            Source::Bf16(data) => f32::from(data[at / LINE].get(at % LINE)),
        }
    };
    let keys = (0..4).map(|i| get(i, shape.key(lane, i % 2)));
    let values = (0..4).map(|i| get(i, shape.value(lane, i % 2)));
    keys.chain(values).collect()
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
        assert_eq!(read(cache, i), expected, "position {i}");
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
            let _abandoned = cache.0.begin(18, 15);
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

/// Lines that are initialized.
fn touched(cache: &AudioCache) -> usize {
    match cache.source() {
        Source::Rows(data) => data.len().div_ceil(LINE),
        Source::Floats(data) => data.len(),
        Source::Bf16(data) => data.len(),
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
            assert_eq!(touched(&cache), 0);
            cache.store(0, Rows::dense(&rows, 8));
            let lines = cache.shape().size(20).0.div_ceil(LINE);
            assert_eq!(touched(&cache), lines);
            // Used again, it keeps what it has and shows only what is written now.
            let other: Vec<f32> = rows[..24].iter().map(|x| -x).collect();
            cache.store(0, Rows::dense(&other, 8));
            assert_eq!(touched(&cache), lines);
            check(cache.all(1), &[&kept(format, &other)]);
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

#[test]
fn each_destination_identifies_its_layer_head_and_roles() {
    for isa in Isa::all().filter(|isa| matches!(isa, Isa::Vector(_))) {
        let compute = compute(isa, 3);
        let mut caches = [(); 2].map(|()| {
            compute.audio_cache(
                CacheShape {
                    heads: 2,
                    state: 4,
                    capacity: 1,
                },
                CacheFormat::F32,
            )
        });
        // Three heads in the first loop, one in the next.
        AudioCache::write_heads(&mut caches, 1, compute.pool(), 3, Cancel::never(), |dst| {
            let key = [[11., 12.], [21., 22.]][dst.layer][dst.head];
            dst.write(0, 0, true, &[key; 2]);
            dst.write(0, 0, false, &[-key; 2]);
        })
        .expect("finite");
        assert_eq!(
            read(caches[0].all(1), 0),
            [11., 11., 12., 12., -11., -11., -12., -12.]
        );
        assert_eq!(
            read(caches[1].all(1), 0),
            [21., 21., 22., 22., -21., -21., -22., -22.]
        );
    }
}

#[test]
fn audio_strips_can_start_inside_a_line_and_leave_padding() {
    const WIDTH: usize = 51;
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
            AudioCache::write_heads(
                std::slice::from_mut(&mut cache),
                COUNT,
                compute.pool(),
                HEADS,
                Cancel::never(),
                |dst| {
                    assert_eq!(dst.layer, 0);
                    let h = dst.head;
                    for (position, row) in rows.as_chunks::<{ 2 * STATE }>().0.iter().enumerate() {
                        for (offset, key) in [(0, true), (STATE, false)] {
                            let head = &row[offset + h * WIDTH..][..WIDTH];
                            dst.write(position, 0, key, &head[..7]);
                            dst.write(position, 7, key, &head[7..]);
                        }
                    }
                },
            )
            .expect("finite");
            let run = cache.all(1);
            let get = |line: usize, lane: usize| match run.source {
                Source::Rows(_) => panic!("expected panels"),
                Source::Floats(data) => data[line].0[lane],
                Source::Bf16(data) => f32::from(data[line].get(lane)),
            };
            for (position, row) in kept(format, &rows)
                .as_chunks::<{ 2 * STATE }>()
                .0
                .iter()
                .enumerate()
            {
                for h in 0..HEADS {
                    let lane = position % LINE;
                    let keys = run.shape.key_lines(h, position - lane);
                    for col in 0..WIDTH {
                        let value = run.shape.value_line(h, position, col / LINE);
                        assert_eq!(value, keys.end + (col / LINE) * LINE + lane);
                        assert_eq!(
                            get(keys.start + col, lane).to_bits(),
                            row[h * WIDTH + col].to_bits()
                        );
                        assert_eq!(
                            get(value, col % LINE).to_bits(),
                            row[STATE + h * WIDTH + col].to_bits()
                        );
                    }
                }
            }
        }
    }
}
