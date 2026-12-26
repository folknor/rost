use super::embedding::Encoder;
use super::fixtures::{JARVIS, front_end, model, model_dir};
use super::mel::Mel;
use super::*;
use crate::audio::from_pcm16;
use std::fs;

#[test]
fn exported_mel_grid_and_embedding_clock() {
    assert_eq!((WINDOW, STRIDE, FRAMES), (512, 160, 8));
    assert_eq!((HISTORY, HOP, SAMPLES), (480, 1280, 1760));
    assert_eq!(FrontEnd::FIRST_EMBEDDING_SAMPLES, 13_280);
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
#[ignore = "requires the openWakeWord mel model"]
fn word_loader_names_the_failed_model() {
    let err = FrontEnd::from_bytes(&[], &[]).err().expect("invalid mel");
    assert!(err.to_string().contains(MEL_FILE));
    let mel = model(&model_dir(), MEL_FILE);
    let err = FrontEnd::from_bytes(&mel, &[])
        .err()
        .expect("invalid encoder");
    assert!(err.to_string().contains(ENCODER_FILE));
}

#[test]
#[ignore = "requires the installed ONNX files"]
fn all_installed_words_give_a_score() {
    let mut count = 0;
    let dir = model_dir();
    let entries = fs::read_dir(&dir).unwrap_or_else(|err| panic!("{dir:?}: {err}"));
    for entry in entries {
        let path = entry.expect("directory entry").path();
        if path.extension().is_none_or(|ext| ext != "onnx")
            || matches!(
                path.file_name().and_then(|name| name.to_str()),
                Some(MEL_FILE | ENCODER_FILE)
            )
        {
            continue;
        }
        let mut word = Classifier::load(&path).expect("classifier");
        let score = word.score(&vec![[0.0; DIM]; word.window()]).expect("score");
        assert!((0.0..=1.0).contains(&score.get()));
        count += 1;
    }
    assert!(count > 0, "no classifier ONNX files in {dir:?}");
}

/// Outputs from ONNX Runtime on deterministic PCM16 noise after a short
/// silence. The first hop exercises clipping across frames. Check the first
/// two embeddings and a later window after every buffer has turned over.
#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn wake_word_matches_onnx_runtime() {
    let dir = model_dir();
    let mel = model(&dir, MEL_FILE);
    let embedding = model(&dir, ENCODER_FILE);
    let jarvis = model(&dir, JARVIS);
    let mut front_end = FrontEnd::from_bytes(&mel, &embedding).expect("front end");
    let mut jarvis = Detector::new(
        Word::from_bytes("jarvis", &jarvis, ThresholdSource::Default.value()).expect("classifier"),
    );
    let golden: Vec<Vec<f32>> = include_str!("golden.txt")
        .lines()
        .map(|line| {
            line.split_whitespace()
                .map(|x| x.parse().expect("number"))
                .collect()
        })
        .collect();
    assert_eq!(golden.len(), 5);
    let compare = |values: &[f32], index: usize, tolerance: f32| {
        assert_eq!(values.len(), golden[index].len());
        for (&value, &expected) in values.iter().zip(&golden[index]) {
            assert!(
                (value - expected).abs() < tolerance,
                "row {index}: {value} vs {expected}"
            );
        }
    };
    let samples = SAMPLES + 26 * HOP;
    let pcm: Vec<i16> = (0..u32::try_from(samples).expect("sample count"))
        .map(|i| {
            let noise =
                (i.wrapping_mul(2_654_435_761) ^ i.wrapping_mul(i).wrapping_mul(987_654_321)) >> 16;
            if i < 640 {
                0
            } else {
                i16::try_from(noise.cast_signed() - 32768).expect("a signed word")
            }
        })
        .collect();
    let audio: Vec<_> = pcm.iter().copied().map(f32::from).collect();
    let frames = Mel::read(&mel)
        .expect("mel")
        .compute(audio.first_chunk().expect("first hop"))
        .expect("frames");
    compare(frames.as_flattened(), 0, 1e-3);
    let normalized: Vec<_> = pcm.iter().copied().map(from_pcm16).collect();
    let embeddings = front_end.process(&normalized).expect("embeddings");
    assert_eq!(embeddings.len(), 18);
    for (index, (end, _)) in embeddings.iter().enumerate() {
        assert_eq!(*end, FrontEnd::FIRST_EMBEDDING_SAMPLES + index * HOP);
    }
    compare(&embeddings[0].1, 1, 1e-3);
    compare(&embeddings[1].1, 2, 1e-3);
    compare(&embeddings[17].1, 3, 1e-3);
    assert_eq!(jarvis.word().window(), 16);
    let scores: Vec<_> = embeddings
        .iter()
        .filter_map(|(_, embedding)| jarvis.push(embedding).expect("score"))
        .map(|score| score.confidence.get())
        .collect();
    compare(&scores, 4, 1e-5);
}

#[test]
#[ignore = "requires the two openWakeWord base models"]
fn wake_word_chunking_and_reset_preserve_the_embedding_windows() {
    let mut front_end = front_end(&model_dir());
    let first = FrontEnd::FIRST_EMBEDDING_SAMPLES;
    let audio: Vec<_> = (0..first + 4 * HOP + 17)
        .map(|i| (i % 179) as f32 / 90.0 - 1.0)
        .collect();
    let expected = front_end.process(&audio).expect("all at once");
    assert_eq!(expected.len(), 5);
    for chunk_size in [1, 341, HOP, 3 * HOP] {
        front_end.reset();
        let mut found = Vec::new();
        for (index, chunk) in audio.chunks(chunk_size).enumerate() {
            for (end, embedding) in front_end.process(chunk).expect("chunk") {
                assert!((1..=chunk.len()).contains(&end));
                let position = index * chunk_size + end;
                assert_eq!(position, first + found.len() * HOP);
                found.push((position, embedding));
            }
        }
        assert_eq!(found, expected);
    }
    for bad in crate::audio::values::NOT_AUDIO {
        front_end.process(&audio[..500]).expect("some audio");
        assert!(front_end.process(&[0.0, bad]).is_err());
        assert_eq!(front_end.process(&audio).expect("after gap"), expected);
    }
    // Past full scale the models hear the largest value they know.
    let loud: Vec<_> = audio.iter().map(|x| x * 90.0).collect();
    let full: Vec<_> = loud.iter().map(|x| x.clamp(-1.0, 1.0)).collect();
    front_end.reset();
    let expected = front_end.process(&full).expect("full scale");
    front_end.reset();
    assert_eq!(front_end.process(&loud).expect("overs"), expected);
}

#[test]
#[ignore = "requires the openWakeWord v0.5.1 files"]
fn word_loader_distinguishes_weights_from_operations() {
    let mut file = model(&model_dir(), JARVIS);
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
