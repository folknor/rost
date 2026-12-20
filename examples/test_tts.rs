use std::time::Instant;

use ort::session::Session;
use ort::value::Tensor;

fn main() {
    // Step 1: Phonemize
    let t0 = Instant::now();
    let mut child = std::process::Command::new("./bin/piper_phonemize")
        .arg("-l")
        .arg("nb")
        .arg("--espeak_data")
        .arg("./bin/espeak-ng-data")
        .env("LD_LIBRARY_PATH", "./bin")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("Failed to spawn piper_phonemize");

    {
        use std::io::Write;
        let stdin = child.stdin.as_mut().expect("No stdin");
        stdin
            .write_all(b"Hei, dette er en test av den nye talesyntesen.")
            .expect("Failed to write to stdin");
    }
    let output = child.wait_with_output().expect("Failed to wait");
    let stdout = String::from_utf8_lossy(&output.stdout);
    let json: serde_json::Value = serde_json::from_str(&stdout).expect("Failed to parse JSON");
    let ids: Vec<i64> = json["phoneme_ids"]
        .as_array()
        .expect("No phoneme_ids array")
        .iter()
        .filter_map(serde_json::Value::as_i64)
        .collect();
    println!("Phonemize: {:?} ({} IDs)", t0.elapsed(), ids.len());

    // Step 2: Load ONNX model
    let t1 = Instant::now();
    let env = ort::init()
        .build()
        .expect("ONNX Runtime environment failed");
    let mut session = Session::builder(&env)
        .expect("Session builder failed")
        .with_intra_threads(4)
        .expect("Failed to set threads")
        .commit_from_file("models/tts/no_NO-talesyntese-medium.onnx")
        .expect("Failed to load ONNX model");
    println!("Model load: {:?}", t1.elapsed());

    // Step 3: Inference
    let t2 = Instant::now();
    let n = ids.len();
    let input =
        Tensor::from_array(([1usize, n], ids.into_boxed_slice())).expect("Failed to create input");
    let lengths = Tensor::from_array((
        [1usize],
        vec![i64::try_from(n).expect("phoneme count overflows i64")].into_boxed_slice(),
    ))
    .expect("Failed to create lengths");
    let scales = Tensor::from_array(([3usize], vec![0.667f32, 1.0, 0.8].into_boxed_slice()))
        .expect("Failed to create scales");

    let outputs = session
        .run(ort::inputs![input, lengths, scales])
        .expect("Inference failed");
    let audio = outputs[0]
        .try_extract_array::<f32>()
        .expect("Failed to extract audio");
    let samples: Vec<f32> = audio.iter().copied().collect();
    println!(
        "Inference: {:?} ({} samples = {:.2}s audio at 22050 Hz)",
        t2.elapsed(),
        samples.len(),
        samples.len() as f32 / 22050.0
    );

    let max_val = samples.iter().map(|s| s.abs()).fold(0.0f32, f32::max);
    println!("Max amplitude: {max_val:.4}");
    assert!(max_val > 0.01, "Audio output is silent!");
    println!("Total: {:?}", t0.elapsed());
}
