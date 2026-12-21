//! Gets the network out of an ONNX file.

use rost_onnx::{Data, Graph, Model, Tensor, data_type};

use crate::network::{BASIS, Network};
use crate::{Error, Result};

/// The ends of the names of all weights. Each file has them twice, under different beginnings: for
/// 16 kHz audio and for 8 kHz.
const WEIGHTS: [&str; 15] = [
    BASIS.0,
    "encoder.0.reparam_conv.weight",
    "encoder.0.reparam_conv.bias",
    "encoder.1.reparam_conv.weight",
    "encoder.1.reparam_conv.bias",
    "encoder.2.reparam_conv.weight",
    "encoder.2.reparam_conv.bias",
    "encoder.3.reparam_conv.weight",
    "encoder.3.reparam_conv.bias",
    "decoder.rnn.weight_ih",
    "decoder.rnn.weight_hh",
    "decoder.rnn.bias_ih",
    "decoder.rnn.bias_hh",
    "decoder.decoder.2.weight",
    "decoder.decoder.2.bias",
];

/// The [`fingerprint`]s of the files whose network is the one in [`crate::network`].
///
/// Before one is added, its probabilities and states have to be compared with ONNX Runtime's, frame
/// by frame, over recordings and signals at many levels. These have been. The test
/// `silero_gives_what_onnx_runtime_gave` says how far apart they were.
pub(super) const KNOWN: [(u64, &str); 4] = [
    (0x3034_e8f2_c62d_cdfb, "5.0"),
    (0xf1f5_d315_aa77_10fb, "5.1 to 6.2.1"),
    (0x629d_23fe_cdda_7b72, "6.3"),
    (0x9e10_29bf_5210_1007, "6.3 (silero_vad_16k_op15.onnx)"),
];

/// Reads a network whose file has one of the fingerprints in `known`.
pub fn read(file: &[u8], known: &[(u64, &str)]) -> Result<Network> {
    let model = Model::read(file).map_err(|e| Error::Model(e.to_string()))?;
    let graphs = model.graph.all();
    let found = fingerprint(file, &graphs);
    if !known.iter().any(|&(fingerprint, _)| fingerprint == found) {
        let versions = known
            .iter()
            .map(|&(_, label)| label)
            .collect::<Vec<_>>()
            .join(", ");
        return Err(Error::Model(format!(
            "this is not a Silero VAD file that is known to work. Supported versions: {versions}. The file's network has the fingerprint {found:#018x}"
        )));
    }

    let graph = graphs
        .into_iter()
        .find(|graph| weight(graph, BASIS.0).is_ok_and(|basis| basis.shape == BASIS.1));
    let Some(graph) = graph else {
        return Err(Error::Model("it has no network for 16 kHz audio".into()));
    };
    Network::load(|name, shape| {
        let tensor = weight(graph, name)?;
        if tensor.shape != shape {
            return Err(Error::Model(format!(
                "{name} has the shape {:?}, not {shape:?}",
                tensor.shape
            )));
        }
        let values = tensor.floats().map_err(|e| Error::Model(e.to_string()))?;
        if values.iter().copied().all(f32::is_finite) {
            Ok(values)
        } else {
            Err(Error::Model(format!(
                "{name} has values that are not finite"
            )))
        }
    })
}

/// The one constant of a graph whose name ends like this.
fn weight<'g, 'a>(graph: &'g Graph<'a>, name: &str) -> Result<&'g Tensor<'a>> {
    let mut found = graph
        .tensors()
        .filter_map(|(full, tensor)| full.ends_with(name).then_some(tensor));
    match (found.next(), found.next()) {
        (Some(tensor), None) => Ok(tensor),
        (None, _) => Err(Error::Model(format!("{name} is missing"))),
        _ => Err(Error::Model(format!("it has more than one {name}"))),
    }
}

/// A number for everything in a file but the values of its weights.
///
/// The names and shapes of the weights say nothing about how they are used. So everything else in the
/// file has to be what it is in a file that has been tried: the operators, how they are connected,
/// their settings, and which network is for which sample rate. With another training of the same
/// network it stays the same.
///
/// The weights are taken to be zeros and not left out, so it also says where they are. A file with
/// another fingerprint may work just as well, but nobody has checked. It guards against mistakes, not
/// against files made to deceive.
fn fingerprint(file: &[u8], graphs: &[&Graph<'_>]) -> u64 {
    let mut blank = file.to_vec();
    for (name, tensor) in graphs.iter().flat_map(|graph| graph.tensors()) {
        let is_weight = WEIGHTS.iter().any(|weight| name.ends_with(weight));
        if let Data::Raw(values) = tensor.data
            && is_weight
            && tensor.data_type == data_type::FLOAT
        {
            let start = values.as_ptr().addr() - file.as_ptr().addr();
            blank[start..start + values.len()].fill(0);
        }
    }
    // FNV-1a.
    blank.iter().fold(0xcbf2_9ce4_8422_2325, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::FRAME_SAMPLES;
    use crate::network::State;

    fn low_byte(value: u64) -> u8 {
        value.to_le_bytes()[0]
    }

    fn field(number: u64, content: &[u8]) -> Vec<u8> {
        let mut bytes = Vec::new();
        for mut value in [number << 3 | 2, content.len() as u64] {
            while value > 127 {
                bytes.push(low_byte(value) | 0x80);
                value /= 128;
            }
            bytes.push(low_byte(value));
        }
        bytes.extend(content);
        bytes
    }

    /// Only as much of a graph as the reader looks at: the weights, and one node that stands for
    /// how they are used.
    fn graph(prefix: &str, basis: &[usize], mode: &str, value: f32) -> Vec<u8> {
        let mut shapes = vec![(BASIS.0.to_owned(), basis.to_vec())];
        // The network says itself what else it wants.
        let asked = Network::load(|name, shape| {
            if name != BASIS.0 {
                shapes.push((name.to_owned(), shape.to_vec()));
            }
            Ok(vec![0.0; shape.iter().product()])
        });
        assert!(asked.is_ok());
        assert!(shapes.iter().map(|(name, _)| name).eq(WEIGHTS.iter()));
        let mut graph = field(1, &[field(4, b"Pad"), field(3, mode.as_bytes())].concat());
        for (name, shape) in shapes {
            let len = shape.iter().product::<usize>();
            let mut tensor: Vec<u8> = shape
                .iter()
                .flat_map(|&d| [0x08, low_byte(d as u64) | 0x80, low_byte(d as u64 / 128)])
                .collect();
            tensor.extend([0x10, 1]);
            tensor.extend(field(8, format!("{prefix}{name}").as_bytes()));
            let values = value.to_le_bytes().repeat(len);
            tensor.extend(field(9, &values));
            graph.extend(field(5, &tensor));
        }
        graph
    }

    /// A file with one network for each sample rate, in the branches of a node.
    fn file(mode: &str, branches: [&str; 2], value: f32) -> Vec<u8> {
        let attributes = [
            (branches[0], graph("8k/", &[130, 1, 128], mode, value)),
            (branches[1], graph("16k/", BASIS.1, mode, value)),
        ];
        let attributes = attributes.map(|(name, graph)| {
            let parts = [
                field(1, name.as_bytes()),
                field(6, &graph),
                vec![0xa0, 1, 5],
            ];
            field(5, &parts.concat())
        });
        let node = [field(4, b"If"), attributes.concat()].concat();
        field(7, &field(1, &node))
    }

    const BRANCHES: [&str; 2] = ["else_branch", "then_branch"];

    fn fingerprint_of(file: &[u8]) -> u64 {
        fingerprint(file, &Model::read(file).expect("a model").graph.all())
    }

    #[test]
    fn other_weights_load_but_another_network_does_not() {
        let original = file("reflect", BRANCHES, 0.0);
        let known = [(1, "unused"), (fingerprint_of(&original), "test model")];
        let trained = file("reflect", BRANCHES, 0.001);
        let [before, after] = [&original, &trained].map(|file| {
            let mut state = State::START;
            let network = read(file, &known).expect("the same network");
            network
                .run(&mut state, &[0.0; FRAME_SAMPLES])
                .expect("a probability")
        });
        assert!((before - after).abs() > 1e-5);

        let [a, b] = BRANCHES;
        for other in [
            file("constant", BRANCHES, 0.0),
            file("reflect", [b, a], 0.0),
        ] {
            let error = read(&other, &known).err().expect("unknown").to_string();
            assert!(
                error.contains("Supported versions: unused, test model"),
                "{error}"
            );
        }
    }

    #[test]
    fn weights_that_cannot_work_are_refused() {
        let file = file("reflect", BRANCHES, f32::NAN);
        let error = read(&file, &[(fingerprint_of(&file), "test model")])
            .err()
            .expect("not finite");
        assert!(error.to_string().contains("not finite"), "{error}");
    }

    #[test]
    fn damaged_and_unrelated_files_are_refused() {
        let good = file("reflect", BRANCHES, 0.0);
        let known = [(fingerprint_of(&good), "test model")];
        assert!(read(&good[..good.len() - 1], &known).is_err());
        assert!(read(&[], &known).is_err());
        assert!(
            read(
                &field(7, &[]),
                &[(fingerprint_of(&field(7, &[])), "test model")]
            )
            .is_err()
        );
    }
}
