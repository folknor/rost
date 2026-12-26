//! Gets the network out of an ONNX file.

use crate::onnx::recognize::{Recognize, finite_weight, suffix_weight};
use crate::onnx::{Tensor, data_type};

use crate::vad::network::{BASIS, Network, WEIGHTS};
use crate::vad::{Fingerprint, KnownNetwork, ModelError};

/// Export fingerprints for [`crate::vad::network`], excluding selected raw weights.
///
/// Before one is added, its probabilities and states have to be compared with ONNX Runtime's, frame
/// by frame, over recordings and signals at many levels. These have been. The test
/// `silero_gives_what_onnx_runtime_gave` says how far apart they were.
pub(super) const KNOWN: [KnownNetwork; 4] = [
    KnownNetwork::new(0x3034_e8f2_c62d_cdfb, "5.0"),
    KnownNetwork::new(0xf1f5_d315_aa77_10fb, "5.1 to 6.2.1"),
    KnownNetwork::new(0x629d_23fe_cdda_7b72, "6.3"),
    KnownNetwork::new(0x9e10_29bf_5210_1007, "6.3 (silero_vad_16k_op15.onnx)"),
];

/// Reads a network whose export has one of the fingerprints in `known`.
pub fn read(file: &[u8], known: &[KnownNetwork]) -> Result<(Network, Fingerprint), ModelError> {
    let (model, found) = Recognize {
        network: "Silero VAD",
        nested: true,
        known,
        blank,
    }
    .read(file)?;
    let graph = model
        .graph
        .all()
        .into_iter()
        .find(|graph| suffix_weight(graph, BASIS.0).is_ok_and(|basis| basis.shape == BASIS.1))
        .ok_or(ModelError::Missing16KhzGraph)?;
    Network::load(|name, shape| finite_weight(suffix_weight(graph, name)?, name, shape))
        .map(|network| (network, found))
}

/// Keep both sample-rate branches and their framing, omitting only the raw FLOAT weight payloads.
fn blank(name: &str, tensor: &Tensor<'_>) -> bool {
    tensor.data_type == data_type::FLOAT
        && WEIGHTS.iter().any(|&(suffix, _)| name.ends_with(suffix))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::Model;
    use crate::vad::FRAME_SAMPLES;
    use crate::vad::network::State;
    use crate::vad::silero::FileFingerprint;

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
        let shapes =
            WEIGHTS.map(|(name, shape)| (name, if name == BASIS.0 { basis } else { shape }));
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
        Model::read(file)
            .expect("a model")
            .fingerprint(true, blank)
            .expect("a fingerprint")
            .0
    }

    #[test]
    fn other_weights_load_but_another_network_does_not() {
        let original = file("reflect", BRANCHES, 0.0);
        let known = [
            KnownNetwork::new(1, "unused"),
            KnownNetwork::new(fingerprint_of(&original), "test model"),
        ];
        let trained = file("reflect", BRANCHES, 0.001);
        assert_ne!(
            FileFingerprint::of(&original),
            FileFingerprint::of(&trained)
        );
        let [before, after] = [&original, &trained].map(|file| {
            let mut state = State::START;
            let (network, fingerprint) = read(file, &known).expect("the same network");
            assert_eq!(fingerprint, known[1].fingerprint);
            network
                .run(&mut state, &[0.0; FRAME_SAMPLES])
                .expect("a probability")
        });
        assert!((before.get() - after.get()).abs() > 1e-5);

        let [a, b] = BRANCHES;
        for other in [
            file("constant", BRANCHES, 0.0),
            file("reflect", [b, a], 0.0),
        ] {
            let error = read(&other, &known).err().expect("unknown").to_string();
            assert!(
                error.contains("Supported versions: unused (0000000000000001), test model"),
                "{error}"
            );
        }
    }

    #[test]
    fn weights_that_cannot_work_are_refused() {
        let file = file("reflect", BRANCHES, f32::NAN);
        let error = read(
            &file,
            &[KnownNetwork::new(fingerprint_of(&file), "test model")],
        )
        .err()
        .expect("not finite");
        assert!(
            matches!(error, ModelError::NonFiniteWeight { .. }),
            "{error}"
        );
    }

    #[test]
    fn damaged_and_unrelated_files_are_refused() {
        let good = file("reflect", BRANCHES, 0.0);
        let known = [KnownNetwork::new(fingerprint_of(&good), "test model")];
        let error = read(&good[..good.len() - 1], &known)
            .err()
            .expect("damaged file");
        assert!(matches!(error, ModelError::Damaged(_)), "{error}");
        let text = format!("{error:#}");
        assert!(text.starts_with("damaged ONNX model: "), "{text}");
        assert!(text.contains(" at byte 0 (protobuf fields [7])"), "{text}");
        let cause = std::error::Error::source(&error).expect("parser error");
        assert!(cause.is::<crate::onnx::Error>());
        assert_eq!(text, format!("{error}: {cause}"));
        assert!(read(&[], &known).is_err());
        assert!(
            read(
                &field(7, &[]),
                &[KnownNetwork::new(
                    fingerprint_of(&field(7, &[])),
                    "test model"
                )]
            )
            .is_err()
        );
    }
}
