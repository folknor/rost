use anyhow::{Context, Result, ensure};
use ort::session::Session;
use ort::value::Tensor;
use tracing::info;

use crate::config::VadConfig;

/// Frame size in samples: 512 at 16kHz = 32ms per frame.
pub const FRAME_SAMPLES: usize = 512;

/// Milliseconds of audio in a frame.
pub const FRAME_MS: u32 = 32;

/// Silero v5 feeds the model 64 samples of trailing context from the previous
/// frame concatenated with the current frame, for a total input of 576 samples.
/// Without this prepended context the model returns near-zero probabilities for
/// every input.
const CONTEXT_SAMPLES: usize = 64;

/// Silero VAD v5 combined LSTM state dimensions: [2, 1, 128].
/// One tensor replaces the v4 (h, c) pair.
const STATE_DIM_0: usize = 2;
const STATE_DIM_1: usize = 1;
const STATE_DIM_2: usize = 128;
const STATE_SIZE: usize = STATE_DIM_0 * STATE_DIM_1 * STATE_DIM_2;

/// Sample rate the VAD model is configured for, passed as int64 scalar.
const VAD_SAMPLE_RATE: i64 = 16_000;

/// Silero VAD v5 voice activity detector via ONNX Runtime.
///
/// Processes 512-sample frames (32ms at 16kHz) and returns speech probability.
/// What the probabilities mean for a recording is up to `Endpointer`.
/// Maintains LSTM hidden/cell state between frames for temporal context.
pub struct SileroVad {
    session: Session,
    /// Silero v5 combined LSTM state [2, 1, 128], carried between frames.
    state: Vec<f32>,
    /// Trailing 64 samples of the previous frame, prepended to the next input.
    context: Vec<f32>,
    /// Diagnostics: rolling stats since last info log.
    diag_max_prob: f32,
    diag_min_prob: f32,
    diag_frames: u32,
    diag_last_log: std::time::Instant,
}

impl SileroVad {
    /// Load the Silero VAD ONNX model and check that it has the v5 interface.
    ///
    /// A v4 file, such as the one openWakeWord publishes, loads without error
    /// and only fails when it is run. Without this check no dictation would work.
    pub fn new(config: &VadConfig) -> Result<Self> {
        let model_path = &config.model_path;
        // At 0 everything is speech, and above 1 nothing is.
        ensure!(
            config.speech_threshold > 0.0 && config.speech_threshold <= 1.0,
            "speech_threshold is {}, but must be above 0 and at most 1",
            config.speech_threshold
        );
        info!("Loading Silero VAD model from {model_path}");

        let mut builder = Session::builder(crate::onnx_env::get()?)
            .map_err(|e| anyhow::anyhow!("Failed to create VAD session builder: {e}"))?;
        builder = builder
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("Failed to set VAD intra threads: {e}"))?;
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load Silero VAD model: {e}"))?;

        let mut vad = Self {
            session,
            state: vec![0.0; STATE_SIZE],
            context: vec![0.0; CONTEXT_SAMPLES],
            diag_max_prob: 0.0,
            diag_min_prob: 1.0,
            diag_frames: 0,
            diag_last_log: std::time::Instant::now(),
        };
        // Twice, so that the second run takes the state the first one returned.
        for _ in 0..2 {
            vad.infer_frame(&[0.0; FRAME_SAMPLES]).with_context(|| {
                format!(
                    "{model_path} does not work as a Silero VAD model of version 5 or later. \
                     Version 6.2.1 is known to work; README.md has the download command"
                )
            })?;
        }
        vad.reset();

        info!("Silero VAD loaded");

        Ok(vad)
    }

    /// Returns the probability (0.0-1.0) that the next frame is speech.
    ///
    /// On error the model forgets the earlier audio, so that a bad state cannot
    /// make every later frame fail too.
    pub fn process(&mut self, frame: &[f32]) -> Result<f32> {
        let result = self.infer_frame(frame);
        if result.is_err() {
            self.reset();
        }
        let prob = result?;

        self.diag_frames += 1;
        self.diag_max_prob = self.diag_max_prob.max(prob);
        self.diag_min_prob = self.diag_min_prob.min(prob);
        if self.diag_last_log.elapsed() >= std::time::Duration::from_secs(3) {
            info!(
                max_prob = self.diag_max_prob,
                min_prob = self.diag_min_prob,
                frames = self.diag_frames,
                "VAD diag (3s window)"
            );
            self.diag_max_prob = 0.0;
            self.diag_min_prob = 1.0;
            self.diag_frames = 0;
            self.diag_last_log = std::time::Instant::now();
        }
        Ok(prob)
    }

    /// Run Silero VAD inference on a single 512-sample frame.
    /// Returns speech probability 0.0-1.0.
    ///
    /// Silero v5 signature: inputs (input f32 [1, T], state f32 [2, 1, 128],
    /// sr i64 [1]) -> outputs (probability f32 [1, 1], stateN f32 [2, 1, 128]).
    fn infer_frame(&mut self, frame: &[f32]) -> Result<f32> {
        // Prepend the trailing 64 samples from the previous frame.
        let mut input_buf = Vec::with_capacity(CONTEXT_SAMPLES + FRAME_SAMPLES);
        input_buf.extend_from_slice(&self.context);
        input_buf.extend_from_slice(frame);

        // Update context to the trailing 64 samples of this frame for next call.
        self.context
            .copy_from_slice(&frame[FRAME_SAMPLES - CONTEXT_SAMPLES..]);

        let input_tensor = Tensor::from_array((
            [1usize, CONTEXT_SAMPLES + FRAME_SAMPLES],
            input_buf.into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create VAD input tensor: {e}"))?;

        let state_tensor = Tensor::from_array((
            [STATE_DIM_0, STATE_DIM_1, STATE_DIM_2],
            self.state.clone().into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create VAD state tensor: {e}"))?;

        let sr_tensor = Tensor::from_array(([1usize], vec![VAD_SAMPLE_RATE].into_boxed_slice()))
            .map_err(|e| anyhow::anyhow!("Failed to create VAD sr tensor: {e}"))?;

        let outputs = self
            .session
            .run(ort::inputs![
                "input" => input_tensor,
                "state" => state_tensor,
                "sr" => sr_tensor,
            ])
            .map_err(|e| anyhow::anyhow!("Silero VAD inference failed: {e}"))?;

        ensure!(
            outputs.len() == 2,
            "Expected 2 VAD outputs, got {}",
            outputs.len()
        );
        let prob_view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract VAD probability: {e}"))?;
        ensure!(
            prob_view.shape() == [1, 1],
            "Unexpected VAD probability shape {:?}",
            prob_view.shape()
        );
        let prob = prob_view[[0, 0]];
        ensure!(
            (0.0..=1.0).contains(&prob),
            "VAD probability {prob} is out of range"
        );

        let state_view = outputs[1]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract VAD state: {e}"))?;
        ensure!(
            state_view.shape() == [STATE_DIM_0, STATE_DIM_1, STATE_DIM_2],
            "Unexpected VAD state shape {:?}",
            state_view.shape()
        );
        ensure!(
            state_view.iter().all(|x| x.is_finite()),
            "VAD state is not finite"
        );
        self.state = state_view.iter().copied().collect();

        Ok(prob)
    }

    /// Run a few synthetic frames (silence, sine, noise) for sanity checking.
    pub fn synthetic_probe(&mut self) -> Result<()> {
        let silence = vec![0.0f32; FRAME_SAMPLES];
        let sine: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 16_000.0).sin() * 0.5)
            .collect();
        let noise: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| {
                let x = (i as f32 * 12.9898).sin() * 43758.547;
                (x - x.floor()) * 0.6 - 0.3
            })
            .collect();
        for (label, frame) in [("silence", &silence), ("sine440", &sine), ("noise", &noise)] {
            self.reset();
            let mut last = 0.0;
            for _ in 0..30 {
                last = self.infer_frame(frame)?;
            }
            info!("synthetic {label}: prob after 30 frames = {last:.4}");
        }
        Ok(())
    }

    /// Feed audio and return raw per-frame probabilities. Offline analysis only.
    pub fn probe(&mut self, audio: &[f32]) -> Result<Vec<f32>> {
        let (frames, _rest) = audio.as_chunks::<FRAME_SAMPLES>();
        frames.iter().map(|f| self.infer_frame(f)).collect()
    }

    /// Forget all earlier audio.
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
    }
}
