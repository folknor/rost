//! Thread count and region scheduling may change task boundaries only.
use super::*;

pub(crate) fn independent(name: &str, run: impl Fn(&Compute) -> Vec<f32> + Sync) {
    for isa in Isa::all() {
        let expected = bits(&run(&compute(isa, 1)));
        let defaults = [1, 2, 3, 5, 7].map(|n| (n, false));
        for (threads, small) in defaults.into_iter().chain([(3, true)]) {
            let mut team = compute(isa, threads);
            if small {
                team.schedule = &Schedule::SMALL;
            }
            for region in [false, true] {
                let actual = if region {
                    team.pool().region(|| run(&team))
                } else {
                    run(&team)
                };
                let context =
                    format!("{name}, {isa:?}, {threads} threads, region={region}, small={small}");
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
    let cols = (Schedule::DEFAULT.decoder_blocks + 1) * Q5_0_BLOCK;
    let width = 2 * PANEL + 3;
    let data = noise(16 * cols, 91);
    independent("products and norm", |team| {
        let input = Rows::dense(&data, cols);
        let mut result = vec![0.; data.len()];
        let norm = LayerNorm {
            gain: noise(cols, 92),
            bias: noise(cols, 93),
        };
        team.layer_norm(&norm, BlockShape::new(16, cols), &data, &mut result);
        for make in LAYERS {
            let layer = make(team, width, cols);
            if let Some(product) = team.vector_product(&layer) {
                let mut tiles = [vec![0.; 16 * PANEL], vec![0.; 16 * (width - PANEL)]];
                product.logits(input, &mut tiles, |i, tile, write| write(i * PANEL, tile));
                result.extend(tiles.into_iter().flatten());
            }
            for op in [Epilogue::Store, Epilogue::Gelu, Epilogue::Add] {
                let mut out = vec![0.25; 16 * width];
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
    let count = 2 * Schedule::DEFAULT
        .window_queries
        .max(Schedule::DEFAULT.decoder_queries)
        + 1;
    let prefix = WHOLE + HISTORY - 2;
    let steps = HISTORY + 2;
    let shape = CacheShape {
        heads: 2,
        state: 40,
        capacity: (prefix + steps + 1).max(count),
    };
    let data = noise(count * shape.state, 94);
    let kv = noise(2 * shape.capacity * shape.state, 95);
    let queries = Rows::dense(&data, shape.state);
    let rows = Rows::dense(&kv, 2 * shape.state);
    let qkv = noise(3 * shape.capacity * shape.state, 96);
    independent("attention", |team| {
        let mut result = vec![0.; shape.capacity * shape.state];
        let mut window = team.window_heads(shape);
        window.store(Rows::dense(&qkv, 3 * shape.state));
        team.window_attention(&window, &mut result);
        let mut text = team.text_cache(shape);
        text.store(0, rows);
        let mut out = vec![0.; data.len()];
        // Cross the split boundary and change how partial sums are scheduled.
        team.attention(
            queries,
            &[text.causal(shape.capacity - queries.count(), queries.count())],
            &mut out,
        );
        result.extend_from_slice(&out);
        let mut storage = crate::beams::BeamStorage::default();
        let mut beams = storage.texts(team, 2, 1, shape);
        let mut prompt = beams.prompt(prefix);
        prompt.layer(0, rows.slice(0, prefix));
        prompt.finish().publish();
        let mut pair = [0.; 80];
        for step in 0..steps {
            let mut open = beams.begin(team, if step == 0 { &[0, 0] } else { &[1, 0] });
            let run = open.layer(0, rows.slice(prefix + step, 2));
            team.attention(queries.slice(0, 2), &[run], &mut pair);
            open.finish().publish();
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
