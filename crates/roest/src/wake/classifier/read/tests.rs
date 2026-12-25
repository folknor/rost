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
    let Some(bytes) = model(&model_dir(), JARVIS) else {
        return;
    };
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
