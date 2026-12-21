use super::*;
use std::{
    env, fs,
    io::ErrorKind,
    path::{Path, PathBuf},
};

// This crate is also used without the app environment helper.
#[allow(clippy::disallowed_methods)]
fn model_dir() -> PathBuf {
    env::var_os("ROST_TEST_WAKE_MODEL_DIR")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/wake_word"),
            PathBuf::from,
        )
}

fn model(dir: &Path, name: &str) -> Option<Vec<u8>> {
    let path = dir.join(name);
    match fs::read(&path) {
        Ok(bytes) => Some(bytes),
        Err(err) if err.kind() == ErrorKind::NotFound => {
            eprintln!("skipping: {path:?} is missing (set ROST_TEST_WAKE_MODEL_DIR)");
            None
        }
        Err(err) => panic!("{path:?}: {err}"),
    }
}

#[test]
fn unrelated_files_are_refused() {
    for file in [&b"RIFF"[..], &[], &[0x3a, 0]] {
        assert!(Mel::read(file).is_err());
        assert!(Encoder::read(file).is_err());
        assert!(Classifier::read(file).is_err());
    }
}

#[test]
#[ignore = "requires the installed ONNX files"]
fn all_installed_words_give_a_score() {
    let mut count = 0;
    let dir = model_dir();
    let entries = match fs::read_dir(&dir) {
        Ok(entries) => entries,
        Err(err) if err.kind() == ErrorKind::NotFound => {
            eprintln!("skipping: {dir:?} is missing (set ROST_TEST_WAKE_MODEL_DIR)");
            return;
        }
        Err(err) => panic!("{dir:?}: {err}"),
    };
    for entry in entries {
        let path = entry.expect("directory entry").path();
        if path.extension().is_none_or(|ext| ext != "onnx")
            || matches!(
                path.file_stem().and_then(|name| name.to_str()),
                Some("melspectrogram" | "embedding_model")
            )
        {
            continue;
        }
        let file = fs::read(&path).expect("model");
        let mut word = Classifier::read(&file).unwrap_or_else(|err| panic!("{path:?}: {err}"));
        let score = word.score(&vec![0.0; word.window() * DIM]).expect("score");
        assert!((0.0..=1.0).contains(&score));
        count += 1;
    }
    if count == 0 {
        eprintln!("skipping: no classifier ONNX files in {dir:?} (set ROST_TEST_WAKE_MODEL_DIR)");
    }
}

/// Outputs from ONNX Runtime on deterministic PCM16 noise after a short
/// silence. The first hop exercises clipping across frames. Check the first
/// two embeddings and a later window after every buffer has turned over.
#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn wake_word_matches_onnx_runtime() {
    let dir = model_dir();
    let Some(mel) = model(&dir, "melspectrogram.onnx") else {
        return;
    };
    let Some(embedding) = model(&dir, "embedding_model.onnx") else {
        return;
    };
    let Some(jarvis) = model(&dir, "hey_jarvis_v0.1.onnx") else {
        return;
    };
    let mel = Mel::read(&mel).expect("mel");
    let mut encoder = Encoder::read(&embedding).expect("embedding");
    let mut jarvis = Classifier::read(&jarvis).expect("classifier");
    let golden: Vec<Vec<f32>> = include_str!("golden.txt")
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|x| x.parse().expect("number"))
                .collect()
        })
        .collect();
    let compare = |values: &[f32], index: usize, tolerance: f32| {
        assert_eq!(values.len(), golden[index].len());
        for (&value, &expected) in values.iter().zip(&golden[index]) {
            assert!(
                (value - expected).abs() < tolerance,
                "row {index}: {value} vs {expected}"
            );
        }
    };
    let audio: Vec<_> = (0..480 + 27 * 1280u32)
        .map(|i| {
            let noise =
                (i.wrapping_mul(2_654_435_761) ^ i.wrapping_mul(i).wrapping_mul(987_654_321)) >> 16;
            if i < 640 { 0.0 } else { noise as f32 - 32768.0 }
        })
        .collect();
    let mut embeddings = Vec::new();
    for (hop, input) in audio.array_windows::<SAMPLES>().step_by(HOP).enumerate() {
        let frames = mel.compute(input).expect("frames");
        if hop == 0 {
            compare(frames.as_flattened(), 0, 1e-3);
        }
        let next = encoder.push_hop(&frames).expect("encoder");
        assert_eq!(next.is_some(), hop >= 9);
        embeddings.extend(next);
    }
    compare(&embeddings[0], 1, 1e-3);
    compare(&embeddings[1], 2, 1e-3);
    compare(&embeddings[17], 3, 1e-3);
    assert_eq!(jarvis.window(), 16);
    let scores: Vec<_> = embeddings
        .windows(16)
        .map(|w| jarvis.score(w.as_flattened()).expect("score"))
        .collect();
    compare(&scores, 4, 1e-5);
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_loader_distinguishes_weights_from_operations() {
    let Some(mut file) = model(&model_dir(), "hey_jarvis_v0.1.onnx") else {
        return;
    };
    let graph = crate::onnx::Model::read(&file).expect("model").graph;
    let dense = graph.nodes.iter().find(|n| n.op == "Gemm").expect("dense");
    let weight = graph.tensor(dense.inputs[1]).expect("weights");
    let crate::onnx::Data::Raw(bytes) = weight.data else {
        panic!("expected raw weights")
    };
    let start = bytes.as_ptr().addr() - file.as_ptr().addr();
    let relu = graph
        .nodes
        .iter()
        .find(|n| n.op == "Relu")
        .expect("activation");
    let op = relu.op.as_ptr().addr() - file.as_ptr().addr();
    file[start..start + 4].copy_from_slice(&1.0f32.to_le_bytes());
    assert!(Classifier::read(&file).is_ok());
    file[start..start + 4].copy_from_slice(&f32::NAN.to_le_bytes());
    assert!(Classifier::read(&file).is_err());
    file[start..start + 4].copy_from_slice(&1.0f32.to_le_bytes());
    file[op..op + 4].copy_from_slice(b"Tanh");
    assert!(Classifier::read(&file).is_err());
}
