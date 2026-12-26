use super::*;
use crate::wake::fixtures::{JARVIS, model, model_dir};

// A graph with one FLOAT input [batch, 16, 96] and a symbolic batch axis.
const HEADER: &[u8] = &[
    0x42, 2, 0x10, 13, // opset
    0x3a, 27, 0x5a, 25, 0x0a, 1, b'x', // graph, input, name
    0x12, 20, 0x0a, 18, 0x08, 1, 0x12, 14, // type, tensor, element, shape
    0x0a, 4, 0x12, 2, b'b', b's', 0x0a, 2, 8, 16, 0x0a, 2, 8, 96,
];

#[test]
fn word_only_batch_can_be_dynamic() {
    let mut model = Model::read(HEADER).expect("typed graph");
    assert_eq!(
        export::interface(&model).expect("interface"),
        ("x", 16 * DIM)
    );
    let tensor = model.graph.inputs[0].tensor.as_mut().expect("tensor");
    tensor.shape.as_mut().expect("shape")[1] = None;
    assert!(export::interface(&model).is_err());
}

#[test]
fn word_wrong_element_type() {
    let mut file = HEADER.to_vec();
    file[16] = 7;
    let model = Model::read(&file).expect("INT64 graph");
    assert!(export::interface(&model).is_err());
}

#[test]
fn word_missing_opset() {
    let model = Model::read(&HEADER[4..]).expect("graph");
    assert!(export::interface(&model).is_err());
}

#[test]
fn word_unknown_opset() {
    let mut model = Model::read(HEADER).expect("graph");
    model.opsets[0].version = 18;
    assert!(export::interface(&model).is_err());
}

#[test]
fn word_repeated_opset() {
    let mut model = Model::read(HEADER).expect("graph");
    model.opsets.push(model.opsets[0]);
    assert!(export::interface(&model).is_err());
}

fn rejects(change: impl FnOnce(&mut Model<'_>)) {
    let bytes = model(&model_dir(), JARVIS);
    let mut model = Model::read(&bytes).expect("model");
    assert_eq!(Classifier::from_model(&model).expect("Jarvis").window(), 16);
    change(&mut model);
    assert!(Classifier::from_model(&model).is_err());
}

fn shape<'a>(info: &'a mut crate::onnx::ValueInfo<'_>) -> &'a mut [Option<i64>] {
    info.tensor
        .as_mut()
        .expect("tensor")
        .shape
        .as_mut()
        .expect("shape")
}

fn node<'a, 'b>(graph: &'a mut Graph<'b>, op: &str) -> &'a mut Node<'b> {
    graph.nodes.iter_mut().find(|n| n.op == op).expect("node")
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_wrong_window() {
    rejects(|m| shape(&mut m.graph.inputs[0])[1] = Some(15));
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_swapped_axes() {
    rejects(|m| shape(&mut m.graph.inputs[0]).swap(1, 2));
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_wrong_score_shape() {
    rejects(|m| shape(&mut m.graph.outputs[0])[1] = Some(2));
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_foreign_constant() {
    rejects(|m| node(&mut m.graph, "Constant").domain = "foreign");
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_repeated_attribute() {
    rejects(|m| {
        let attrs = &mut node(&mut m.graph, "Gemm").attributes;
        attrs.push(attrs[0].clone());
    });
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_unexpected_attribute() {
    rejects(|m| {
        let attr = node(&mut m.graph, "Flatten").attributes[0].clone();
        node(&mut m.graph, "Relu").attributes.push(attr);
    });
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_initializer_cannot_hide_input() {
    rejects(|m| {
        let mut tensor = m.graph.initializers[0].clone();
        tensor.name = m.graph.inputs[0].name;
        m.graph.initializers.push(tensor);
    });
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_branch_cannot_hide_outer_weight() {
    rejects(|m| {
        let tensor = m.graph.initializers[0].clone();
        let branch = node(&mut m.graph, "If")
            .attributes
            .iter_mut()
            .find(|a| a.name == "then_branch")
            .expect("then");
        let Value::Graph(graph) = &mut branch.value else {
            panic!("expected verifier graph")
        };
        graph.initializers.push(tensor);
    });
}

#[test]
fn word_panels_preserve_every_sum_in_both_matrix_orders() {
    let input: Vec<_> = (0..97).map(|i| (i as f32 * 0.37).sin()).collect();
    for width in [1, 7, PANEL - 1, PANEL, PANEL + 1, 2 * PANEL, 3 * PANEL + 7] {
        let weight = |i: usize, j: usize| ((i * width + j) as f32 * 0.13).cos();
        let bias: Vec<_> = (0..width).map(|j| j as f32 / 7.0).collect();
        let mut expected = bias.clone();
        for (j, y) in expected.iter_mut().enumerate() {
            for (i, x) in input.iter().enumerate() {
                *y += weight(i, j) * x;
            }
        }
        for transpose in [false, true] {
            let n = input.len();
            let raw = (0..n * width)
                .map(|k| {
                    if transpose {
                        weight(k % n, k / n)
                    } else {
                        weight(k / width, k % width)
                    }
                })
                .collect();
            let weights = pack(raw, n, width, transpose).expect("packed");
            let mut actual = bias.clone();
            super::super::accumulate(&mut actual, &input, &weights);
            assert!(
                actual
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            );
        }
    }
}
