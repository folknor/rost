//! Gets the network out of an ONNX file.

use crate::onnx::recognize::{Recognize, basis_digest, finite_weight, suffix_weight};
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

/// The digest of the 16 kHz Fourier basis, which is the same in every file of [`KNOWN`]. The test
/// `the_transform_is_the_product_with_the_basis_in_the_file` compares the two.
pub(super) const KNOWN_BASIS: u64 = 0x9bb3_1584_3a4c_8e60;

/// Reads a network whose export has one of the fingerprints in `known`, and whose Fourier basis has
/// the digest `known_basis`.
pub fn read(
    file: &[u8],
    known: &[KnownNetwork],
    known_basis: u64,
) -> Result<(Network, Fingerprint), ModelError> {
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
    Network::load(|name, shape| {
        let values = finite_weight(suffix_weight(graph, name)?, name, shape)?;
        if name == BASIS.0 && basis_digest(&[&values]) != known_basis {
            return Err(ModelError::UnknownBasis(name.to_owned()));
        }
        Ok(values)
    })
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
    use crate::onnx::{Model, field, low_byte};
    use crate::vad::FRAME_SAMPLES;
    use crate::vad::network::State;
    use crate::vad::silero::FileFingerprint;

    /// Only as much of a graph as the reader looks at: the weights, and one node that stands for
    /// how they are used. The basis has a value of its own.
    fn graph(prefix: &str, basis: &[usize], mode: &str, [wave, value]: [f32; 2]) -> Vec<u8> {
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
            let value = if name == BASIS.0 { wave } else { value };
            let values = value.to_le_bytes().repeat(len);
            tensor.extend(field(9, &values));
            graph.extend(field(5, &tensor));
        }
        graph
    }

    /// A file with one network for each sample rate, in the branches of a node.
    fn file(mode: &str, branches: [&str; 2], values: [f32; 2]) -> Vec<u8> {
        let attributes = [
            (branches[0], graph("8k/", &[130, 1, 128], mode, values)),
            (branches[1], graph("16k/", BASIS.1, mode, values)),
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

    /// What [`read`] is to take for the Fourier basis: the same number everywhere.
    const WAVE: f32 = 0.25;

    fn basis() -> u64 {
        basis_digest(&[&vec![WAVE; BASIS.1.iter().product()]])
    }

    fn fingerprint_of(file: &[u8]) -> u64 {
        Model::read(file)
            .expect("a model")
            .fingerprint(true, blank)
            .expect("a fingerprint")
            .0
    }

    #[test]
    fn other_weights_load_but_another_network_does_not() {
        let original = file("reflect", BRANCHES, [WAVE, 0.0]);
        let known = [
            KnownNetwork::new(1, "unused"),
            KnownNetwork::new(fingerprint_of(&original), "test model"),
        ];
        let trained = file("reflect", BRANCHES, [WAVE, 0.001]);
        assert_ne!(
            FileFingerprint::of(&original),
            FileFingerprint::of(&trained)
        );
        let [before, after] = [&original, &trained].map(|file| {
            let mut state = State::START;
            let (network, fingerprint) = read(file, &known, basis()).expect("the same network");
            assert_eq!(fingerprint, known[1].fingerprint);
            network
                .run(&mut state, &[0.0; FRAME_SAMPLES])
                .expect("a probability")
        });
        assert!((before.get() - after.get()).abs() > 1e-5);
        let bent = file("reflect", BRANCHES, [0.5, 0.0]);
        let error = read(&bent, &known, basis()).err().expect("another basis");
        assert!(matches!(error, ModelError::UnknownBasis(_)), "{error}");

        let [a, b] = BRANCHES;
        for other in [
            file("constant", BRANCHES, [WAVE, 0.0]),
            file("reflect", [b, a], [WAVE, 0.0]),
        ] {
            let error = read(&other, &known, basis())
                .err()
                .expect("unknown")
                .to_string();
            assert!(
                error.contains("Supported versions: unused (0000000000000001), test model"),
                "{error}"
            );
        }
    }

    #[test]
    fn every_number_of_the_basis_counts_but_only_for_16_khz() {
        let good = file("reflect", BRANCHES, [WAVE, 0.0]);
        let known = [KnownNetwork::new(fingerprint_of(&good), "test model")];
        for (shape, refused) in [(BASIS.1, true), (&[130, 1, 128], false)] {
            let start = {
                let model = Model::read(&good).expect("a model");
                let graphs = model.graph.all();
                let mut tensors = graphs.iter().flat_map(|graph| graph.tensors());
                let basis =
                    tensors.find(|(name, tensor)| name.ends_with(BASIS.0) && tensor.shape == shape);
                let Some(crate::onnx::Data::Raw(raw)) = basis.map(|(_, tensor)| &tensor.data)
                else {
                    panic!("no raw basis");
                };
                raw.as_ptr().addr() - good.as_ptr().addr()
            };
            let len = 4 * shape.iter().product::<usize>();
            for at in [start, start + len / 2, start + len - 4] {
                let mut other = good.clone();
                other[at] ^= 1;
                let error = read(&other, &known, basis()).err();
                assert_eq!(matches!(error, Some(ModelError::UnknownBasis(_))), refused);
                assert_eq!(error.is_some(), refused);
            }
        }
    }

    #[test]
    fn weights_that_cannot_work_are_refused() {
        let file = file("reflect", BRANCHES, [WAVE, f32::NAN]);
        let error = read(
            &file,
            &[KnownNetwork::new(fingerprint_of(&file), "test model")],
            basis(),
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
        let good = file("reflect", BRANCHES, [WAVE, 0.0]);
        let known = [KnownNetwork::new(fingerprint_of(&good), "test model")];
        let error = read(&good[..good.len() - 1], &known, basis())
            .err()
            .expect("damaged file");
        assert!(matches!(error, ModelError::Damaged(_)), "{error}");
        let text = format!("{error:#}");
        assert!(text.starts_with("damaged ONNX model: "), "{text}");
        assert!(text.contains(" at byte 0 (protobuf fields [7])"), "{text}");
        let cause = std::error::Error::source(&error).expect("parser error");
        assert!(cause.is::<crate::onnx::Error>());
        assert_eq!(text, format!("{error}: {cause}"));
        assert!(read(&[], &known, basis()).is_err());
        assert!(
            read(
                &field(7, &[]),
                &[KnownNetwork::new(
                    fingerprint_of(&field(7, &[])),
                    "test model"
                )],
                basis()
            )
            .is_err()
        );
    }
}
