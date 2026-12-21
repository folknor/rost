//! Thread count and region scheduling may change task boundaries only.
use super::*;

pub(crate) fn independent(name: &str, run: impl Fn(&Compute) -> Vec<f32>) {
    for isa in Isa::all() {
        let expected = bits(&run(&compute(isa, 1)));
        for threads in [1, 2, 3, 5, 7] {
            let team = compute(isa, threads);
            for region in [false, true] {
                let actual = if region {
                    team.pool().region(|| run(&team))
                } else {
                    run(&team)
                };
                let context = format!("{name}, {isa:?}, {threads} threads, region={region}");
                assert_eq!(expected.len(), actual.len(), "{context}");
                for (i, (&want, got)) in expected.iter().zip(actual).enumerate() {
                    assert_eq!(want, got.to_bits(), "{context}, value {i}");
                }
            }
        }
    }
}

#[test]
fn products_and_norm() {
    // 16 rows split into blocks of 8 with one thread and 4 with two.
    // This crosses the five-row cutoff for multiplying packed q5_0 directly.
    let data = noise(16 * 1056, 91);
    independent("products and norm", |team| {
        let input = Rows::dense(&data, 1056);
        let mut result = vec![0.; data.len()];
        let norm = LayerNorm {
            gain: noise(1056, 92),
            bias: noise(1056, 93),
        };
        team.layer_norm(&norm, &data, &mut result);
        for make in LAYERS {
            let layer = make(team, 35, 1056);
            if let Some(product) = team.vector_product(&layer) {
                let mut tiles = [vec![0.; 16 * 16], vec![0.; 16 * 19]];
                product.logits(input, &mut tiles, |i, tile, write| write(i * 16, tile));
                result.extend(tiles.into_iter().flatten());
            }
            for op in [Epilogue::Store, Epilogue::Gelu, Epilogue::Add] {
                let mut out = vec![0.25; 16 * 35];
                team.linear(&layer, input, &mut out, op);
                result.extend_from_slice(&out);
                team.window_linear(&layer, input, &mut out, op);
                result.extend(out);
            }
        }
        result
    });
}

#[test]
fn attention() {
    let shape = CacheShape {
        heads: 2,
        state: 40,
        capacity: 289,
    };
    let data = noise(53 * shape.state, 94);
    let kv = noise(2 * shape.capacity * shape.state, 95);
    let queries = Rows::dense(&data, shape.state);
    let rows = Rows::dense(&kv, 2 * shape.state);
    independent("attention", |team| {
        let mut result = vec![0.; data.len()];
        let mut window = team.window_cache(shape);
        window.store(team.pool(), rows);
        team.window_attention(queries, &window, &mut result);
        let mut text = team.text_cache(shape);
        text.store(0, rows);
        let mut out = vec![0.; data.len()];
        // Cross the 256-position boundary and change how partial sums are scheduled.
        team.attention(
            queries,
            &[text.causal(shape.capacity - queries.count(), queries.count())],
            &mut out,
        );
        result.extend_from_slice(&out);
        let mut beams = team.beam_cache(2, 1, shape);
        beams.reset();
        beams.layer(0, rows.slice(0, 270));
        beams.commit(270);
        let mut pair = [0.; 80];
        for step in 0..18 {
            beams.begin(if step == 0 { &[0, 0] } else { &[1, 0] });
            let run = beams.layer(0, rows.slice(270 + step, 2));
            team.attention(queries.slice(0, 2), &[run], &mut pair);
            beams.commit(1);
            result.extend(pair);
        }
        for format in [CacheFormat::F32, CacheFormat::Bf16] {
            let mut audio = team.audio_cache(shape, format);
            audio.store(0, rows);
            team.attention(queries, &[audio.all(queries.count())], &mut out);
            result.extend_from_slice(&out);
        }
        result
    });
}
