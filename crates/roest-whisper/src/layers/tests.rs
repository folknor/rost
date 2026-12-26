use super::*;
use crate::Cancel;
use crate::kernels::tests::*;
use crate::kernels::*;
use crate::model::{AudioProjection, AudioStack, EncoderLayer, FeedForward, SelfAttention};

const HEADS: usize = 2;
const STATE: usize = 64;

fn block(count: usize) -> BlockShape {
    BlockShape::new(count, STATE)
}

fn norm() -> LayerNorm {
    LayerNorm {
        gain: noise(STATE, 21),
        bias: noise(STATE, 22),
    }
}

fn uncancelled(compute: &Compute, shape: BlockShape) -> WindowContext<'_> {
    WindowContext {
        compute,
        shape,
        cancel: Cancel::never(),
    }
}

/// Calls `check` with numbers of rows that are cut into blocks in different ways.
fn joined(check: impl Fn(&Compute, fn(&Compute, usize, usize) -> Linear, usize)) {
    for isa in Isa::all() {
        for threads in [1, 4] {
            let compute = compute(isa, threads);
            for layer in LAYERS {
                for count in [1, 5, 13, 31, 33, 100, 200] {
                    check(&compute, layer, count);
                }
            }
        }
    }
}

#[test]
fn an_overflow_in_one_hidden_unit_survives_gelu_and_quantization() {
    const WIDTH: usize = 32;
    const HIDDEN: usize = 128;
    for isa in Isa::all() {
        let compute = compute(isa, 2);
        let norm = LayerNorm {
            gain: vec![1.0; WIDTH],
            bias: vec![2.0; WIDTH],
        };
        let mut weights = vec![0.0; HIDDEN * WIDTH];
        weights[0] = f32::MAX;
        let layer = FeedForward {
            expand: Linear {
                weight: compute.matrix_f32(HIDDEN, WIDTH, &weights).expect("expand"),
                bias: None,
            },
            contract: quantized(&compute, WIDTH, HIDDEN),
        };
        let mut rows = [0.0; WIDTH];
        let shape = BlockShape::new(1, WIDTH);
        EncoderScratch::default()
            .feed_forward(uncancelled(&compute, shape), &norm, &layer, &mut rows)
            .expect("not cancelled");
        assert!(rows.iter().all(|x| x.is_nan()));
        rows.fill(0.0);
        ProductScratch::default().feed_forward(&compute, &norm, shape, &layer, &mut rows);
        assert!(rows.iter().all(|x| x.is_nan()));
    }
}

#[test]
fn feed_forward_is_its_steps_one_by_one() {
    joined(|compute, layer, count| {
        let expand = layer(compute, 160, STATE);
        let contract = layer(compute, STATE, 160);
        let before = noise(count * STATE, 23);
        let mut normed = before.clone();
        compute.layer_norm(&norm(), block(count), &before, &mut normed);
        let mut wide = vec![0.0; count * 160];
        let input = Rows::dense(&normed, STATE);
        compute.linear(&expand, input, &mut wide, Epilogue::Gelu);
        let mut expected = before.clone();
        let input = Rows::dense(&wide, 160);
        compute.linear(&contract, input, &mut expected, Epilogue::Add);

        let mut got = before;
        ProductScratch::default().feed_forward(
            compute,
            &norm(),
            BlockShape {
                hidden: 160,
                ..block(count)
            },
            &FeedForward { expand, contract },
            &mut got,
        );
        assert_eq!(bits(&got), bits(&expected));
    });
}

#[test]
fn split_heads_feed_a_quantized_projection_in_position_order() {
    for isa in Isa::all() {
        for threads in [2, 3] {
            let team = compute(isa, threads);
            let out = quantized(&team, STATE, STATE);
            let count = 5;
            let positions = WHOLE + 37;
            let queries = noise(count * STATE, 33);
            let queries = Rows::dense(&queries, STATE);
            for heads in [2, 4] {
                let mut cache = team.text_cache(CacheShape {
                    heads,
                    state: STATE,
                    capacity: positions,
                });
                let keys = noise(positions * 2 * STATE, 34);
                cache.store(0, Rows::dense(&keys, 2 * STATE));
                let runs = [cache.first(positions, 3), cache.first(17, 2)];
                let mut found = vec![0.; count * STATE];
                team.attention(queries, &runs, &mut found);
                let mut expected = noise(count * STATE, 35);
                let mut got = expected.clone();
                team.linear(
                    &out,
                    Rows::dense(&found, STATE),
                    &mut expected,
                    Epilogue::Add,
                );
                team.pool()
                    .region(|| team.add_attention(queries, &runs, &out, &mut got));
                assert_eq!(bits(&got), bits(&expected));
            }
        }
    }
}

#[test]
fn projection_and_attention_are_their_steps_one_by_one() {
    joined(|compute, layer, count| {
        let wide = layer(compute, 3 * STATE, STATE);
        let out = layer(compute, STATE, STATE);
        let before = noise(count * STATE, 23);
        // The caches begin with three rows, so the new ones start in the middle of a chunk.
        let old = noise(3 * 2 * STATE, 24);
        let [mut plain, mut joined] = [(); 2].map(|()| {
            let mut cache = compute.text_cache(CacheShape {
                heads: HEADS,
                state: STATE,
                capacity: 203,
            });
            cache.store(0, Rows::dense(&old, 2 * STATE));
            cache
        });

        let mut normed = before.clone();
        compute.layer_norm(&norm(), block(count), &before, &mut normed);
        let mut products = vec![0.0; count * 3 * STATE];
        let input = Rows::dense(&normed, STATE);
        compute.linear(&wide, input, &mut products, Epilogue::Store);
        let products = Rows::dense(&products, 3 * STATE);
        plain.store(3, products.columns(STATE, 2 * STATE));

        let mut found = vec![0.0; count * STATE];
        compute.attention(
            products.columns(0, STATE),
            &[plain.causal(3, count)],
            &mut found,
        );
        let mut expected = before.clone();
        let input = Rows::dense(&found, STATE);
        compute.linear(&out, input, &mut expected, Epilogue::Add);

        let mut stacked = vec![0.; 3 * count * STATE];
        let qkv = ProductScratch::default().project(
            compute,
            &norm(),
            block(count),
            &wide,
            &before,
            &mut stacked,
        );
        joined.store(3, qkv.keys_values);
        let mut got = before;
        let queries = qkv.queries;
        compute.add_attention(queries, &[joined.causal(3, count)], &out, &mut got);
        assert_eq!(bits(&got), bits(&expected));
    });
}

/// Rows of several texts whose caches all start in the middle of a chunk, in batches that end inside
/// a text and between two.
#[test]
fn projections_go_to_the_right_text_and_leave_old_positions() {
    let before = noise(5 * 21 * STATE, 25);
    for isa in Isa::all() {
        for each in [1, 7, 16, 21] {
            let layer = quantized(&compute(isa, 1), 3 * STATE, STATE);
            let input = &before[..5 * each * STATE];
            let compute = compute(isa, 3);
            let mut caches = [0, 1, 2, 3, 4].map(|text| {
                let mut cache = compute.text_cache(CacheShape {
                    heads: HEADS,
                    state: STATE,
                    capacity: 40,
                });
                let old = noise(17 * 2 * STATE, 30 + text);
                cache.store(0, Rows::dense(&old, 2 * STATE));
                cache
            });
            let mut stacked = vec![0.; 3 * 5 * each * STATE];
            let qkv = ProductScratch::default().project(
                &compute,
                &norm(),
                block(5 * each),
                &layer,
                input,
                &mut stacked,
            );
            for (i, cache) in caches.iter_mut().enumerate() {
                cache.store(17, qkv.keys_values.slice(i * each, each));
            }
            let look = |cache: &TextCache| {
                let run = cache.causal(0, 17 + each);
                // Queries so large that each gets little but the position it likes best.
                let probes: Vec<f32> = noise((17 + each) * STATE, 26)
                    .iter()
                    .map(|x| 40.0 * x)
                    .collect();
                let mut out = vec![0.0; probes.len()];
                compute.attention(Rows::dense(&probes, STATE), &[run], &mut out);
                bits(&out)
            };
            let found = caches.each_ref().map(look);

            let mut normed = vec![0.0; 5 * each * STATE];
            compute.layer_norm(
                &norm(),
                block(5 * each),
                &before[..5 * each * STATE],
                &mut normed,
            );
            let mut products = vec![0.0; 5 * each * 3 * STATE];
            let normed = Rows::dense(&normed, STATE);
            compute.linear(&layer, normed, &mut products, Epilogue::Store);
            let products = Rows::dense(&products, 3 * STATE);
            for (text, found) in found.iter().enumerate() {
                let mut cache = compute.text_cache(CacheShape {
                    heads: HEADS,
                    state: STATE,
                    capacity: 40,
                });
                let seed = 30 + u32::try_from(text).expect("small");
                cache.store(0, Rows::dense(&noise(17 * 2 * STATE, seed), 2 * STATE));
                let rows = products.slice(text * each, each);
                cache.store(17, rows.columns(STATE, 2 * STATE));
                assert_eq!(*found, look(&cache), "text {text}");
                for i in 0..each {
                    assert_eq!(
                        bits(qkv.queries.row(text * each + i)),
                        bits(&rows.row(i)[..STATE])
                    );
                }
            }
        }
    }
}

/// With norms and biases of its own, so that no layer can stand in for another, nor one norm for the
/// other.
fn encoder_layer(
    compute: &Compute,
    first: fn(&Compute, usize, usize) -> Linear,
    second: fn(&Compute, usize, usize) -> Linear,
    seed: u32,
) -> EncoderLayer {
    let norm = |seed| LayerNorm {
        gain: noise(STATE, seed),
        bias: noise(STATE, seed + 1),
    };
    let linear = |make: fn(&Compute, usize, usize) -> Linear, rows, cols, seed| Linear {
        bias: Some(noise(rows, seed)),
        ..make(compute, rows, cols)
    };
    EncoderLayer {
        attention_norm: norm(seed),
        attention: SelfAttention {
            query_key_value: linear(first, 3 * STATE, STATE, seed + 2),
            out: linear(second, STATE, STATE, seed + 3),
        },
        feed_forward_norm: norm(seed + 4),
        feed_forward: FeedForward {
            expand: linear(first, 544, STATE, seed + 6),
            contract: linear(second, STATE, 544, seed + 7),
        },
    }
}

/// Bands take their positions through several products in a row. The reference does one operation after
/// another over the whole window, with the decoder's products.
#[test]
fn layers_in_bands_are_their_steps_one_by_one() {
    const COUNTS: [usize; 5] = [601, 1, 2 * POSITIONS + 1, 31, 65];
    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let teams = [compute(isa, 1), compute(isa, 5), finely_cut(isa, 3)];
        let mut scratch = [(); 3].map(|()| EncoderScratch::default());
        for first in LAYERS {
            for second in LAYERS {
                // The one in the middle has its formats the other way round.
                let layers = [
                    encoder_layer(&serial, first, second, 101),
                    encoder_layer(&serial, second, first, 111),
                    encoder_layer(&serial, first, second, 121),
                ];
                for count in COUNTS {
                    let shape = BlockShape {
                        hidden: 544,
                        ..block(count)
                    };
                    let mut heads = serial.window_heads(CacheShape {
                        heads: HEADS,
                        state: STATE,
                        capacity: 601,
                    });
                    let before = noise(count * STATE, 33);
                    let mut expected = before.clone();
                    let mut normed = vec![0.0; before.len()];
                    let mut found = vec![0.0; before.len()];
                    let mut products = vec![0.0; 3 * before.len()];
                    for layer in &layers {
                        let EncoderLayer {
                            attention,
                            feed_forward: ff,
                            ..
                        } = layer;
                        serial.layer_norm(&layer.attention_norm, shape, &expected, &mut normed);
                        let input = Rows::dense(&normed, STATE);
                        let qkv = &attention.query_key_value;
                        serial.linear(qkv, input, &mut products, Epilogue::Store);
                        heads.store(Rows::dense(&products, 3 * STATE));
                        serial.window_attention(&heads, &mut found);
                        let input = Rows::dense(&found, STATE);
                        serial.linear(&attention.out, input, &mut expected, Epilogue::Add);
                        ProductScratch::default().feed_forward(
                            &serial,
                            &layer.feed_forward_norm,
                            shape,
                            ff,
                            &mut expected,
                        );
                    }
                    for (team, scratch) in teams.iter().zip(&mut scratch) {
                        let mut got = before.clone();
                        scratch
                            .layers(uncancelled(team, shape), &layers, &mut got, &mut heads)
                            .expect("not cancelled");
                        assert_eq!(bits(&got), bits(&expected), "{isa:?}, {count} positions");
                    }
                }
            }
        }
    }
}

/// Adjacent matrices can have different weight formats. Include heads
/// narrower than a quantization block. With one tile even the softmax
/// rounds as in the decoder. Longer windows are checked separately.
#[test]
fn single_tile_window_layers_match_the_decoder_operations_bit_for_bit() {
    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 4);
        let mut window = EncoderScratch::default();
        for first in LAYERS {
            for second in LAYERS {
                let layer = encoder_layer(&serial, first, second, 101);
                for heads in [1, 4] {
                    let mut cache = serial.window_heads(CacheShape {
                        heads,
                        state: STATE,
                        capacity: POSITIONS,
                    });
                    for count in [POSITIONS - 1, 1, HISTORY + 1] {
                        let before = noise(count * STATE, 33);
                        let mut expected = before.clone();
                        let mut stacked = vec![0.; 3 * before.len()];
                        let mut old = serial.text_cache(CacheShape {
                            heads,
                            state: STATE,
                            capacity: count,
                        });
                        let qkv = ProductScratch::default().project(
                            &serial,
                            &layer.attention_norm,
                            block(count),
                            &layer.attention.query_key_value,
                            &before,
                            &mut stacked,
                        );
                        old.store(0, qkv.keys_values);
                        let run = old.first(count, count);
                        serial.add_attention(
                            qkv.queries,
                            &[run],
                            &layer.attention.out,
                            &mut expected,
                        );
                        let shape = BlockShape {
                            hidden: 544,
                            ..block(count)
                        };
                        let ff = &layer.feed_forward;
                        ProductScratch::default().feed_forward(
                            &serial,
                            &layer.feed_forward_norm,
                            shape,
                            ff,
                            &mut expected,
                        );
                        let mut got = before;
                        let context = uncancelled(&parallel, shape);
                        let layers = std::slice::from_ref(&layer);
                        window
                            .layers(context, layers, &mut got, &mut cache)
                            .expect("not cancelled");
                        assert_eq!(cache.len(), count);
                        assert_eq!(bits(&got), bits(&expected));
                    }
                }
            }
        }
    }
}

#[test]
fn stacked_audio_matches_independent_products_bit_for_bit() {
    let count = 51;
    let rows = noise(count * STATE, 43);
    for isa in Isa::all() {
        let serial = compute(isa, 1);
        let parallel = compute(isa, 5);
        let mut normalized = vec![0.0; rows.len()];
        serial.layer_norm(&norm(), block(count), &rows, &mut normalized);
        let input = Rows::dense(&normalized, STATE);
        for mixed in [false, true] {
            let mut stacks = vec![AudioStack {
                layers: 2,
                projection: quantized(&serial, 4 * STATE, STATE),
            }];
            if mixed {
                stacks.push(AudioStack {
                    layers: 1,
                    projection: floats(&serial, 2 * STATE, STATE),
                });
                stacks.push(AudioStack {
                    layers: 1,
                    projection: quantized(&serial, 2 * STATE, STATE),
                });
            }
            let projection = AudioProjection {
                norm: norm(),
                stacks,
            };
            for format in [CacheFormat::F32, CacheFormat::Bf16] {
                for heads in [1, 2, 4] {
                    let cache = || {
                        serial.audio_cache(
                            CacheShape {
                                heads,
                                state: STATE,
                                capacity: count,
                            },
                            format,
                        )
                    };
                    let mut expected = Vec::new();
                    for stack in &projection.stacks {
                        let stack = &stack.projection;
                        let width = stack.weight.rows();
                        let mut out = vec![0.0; count * width];
                        serial.linear(stack, input, &mut out, Epilogue::Store);
                        for offset in (0..width).step_by(2 * STATE) {
                            let mut layer = cache();
                            layer.store(0, Rows::dense(&out, width).columns(offset, 2 * STATE));
                            expected.push(layer);
                        }
                    }
                    let mut got: Vec<_> = expected.iter().map(|_| cache()).collect();
                    let mut inputs = Inputs::default();
                    for compute in [&serial, &parallel] {
                        let mut window = AudioCache::begin(&mut got, count);
                        audio(
                            &mut inputs,
                            uncancelled(compute, block(count)),
                            &projection,
                            &rows,
                            &mut window,
                        )
                        .expect("finite");
                        window.publish();
                        for (actual, reference) in got.iter().zip(&expected) {
                            assert_eq!(actual.len(), count);
                            assert_eq!(actual.bits(), reference.bits());
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn layers_across_threads() {
    independent("layers", |team| {
        let mut result = Vec::new();
        let mut scratch = EncoderScratch::default();
        let mut inputs = Inputs::default();
        for make in LAYERS {
            let layers = [101, 111].map(|seed| encoder_layer(team, make, make, seed));
            let EncoderLayer {
                attention,
                feed_forward: ff,
                ..
            } = &layers[0];
            for heads in [1, 4] {
                let shape = CacheShape {
                    heads,
                    state: STATE,
                    capacity: WHOLE + HISTORY + 1,
                };
                let mut cache = team.window_heads(shape);
                for count in [shape.capacity, POSITIONS + 1] {
                    let mut rows = noise(count * STATE, 33);
                    let block = BlockShape {
                        hidden: 544,
                        ..block(count)
                    };
                    scratch
                        .layers(uncancelled(team, block), &layers, &mut rows, &mut cache)
                        .expect("not cancelled");
                    result.extend(rows);
                }
                let projection = AudioProjection {
                    norm: norm(),
                    stacks: vec![AudioStack {
                        layers: 1,
                        projection: make(team, 2 * STATE, STATE),
                    }],
                };
                let mut audio_cache = team.audio_cache(shape, CacheFormat::Bf16);
                let before = noise(51 * STATE, 43);
                let caches = std::slice::from_mut(&mut audio_cache);
                let mut window = AudioCache::begin(caches, 51);
                audio(
                    &mut inputs,
                    uncancelled(team, block(51)),
                    &projection,
                    &before,
                    &mut window,
                )
                .expect("finite");
                window.publish();
                result.extend(audio_cache.bits().into_iter().map(f32::from_bits));

                let mut text = team.text_cache(shape);
                let mut rows = noise(31 * STATE, 25);
                let mut stacked = vec![0.; 3 * rows.len()];
                let qkv = ProductScratch::default().project(
                    team,
                    &norm(),
                    block(31),
                    &attention.query_key_value,
                    &rows,
                    &mut stacked,
                );
                text.store(0, qkv.keys_values);
                for i in 0..qkv.queries.count() {
                    result.extend_from_slice(qkv.queries.row(i));
                }
                team.add_attention(
                    qkv.queries,
                    &[text.causal(0, 31)],
                    &attention.out,
                    &mut rows,
                );
                result.extend_from_slice(&rows);
                ProductScratch::default().feed_forward(
                    team,
                    &norm(),
                    BlockShape {
                        hidden: 544,
                        ..block(31)
                    },
                    ff,
                    &mut rows,
                );
                result.extend(rows);
            }
        }
        result
    });
}
