use anyhow::{Context, Result};
use ort::session::Session;
use ort::value::Tensor;
use std::collections::VecDeque;
use tracing::info;

use crate::config::VadConfig;

/// Frame size in samples: 512 at 16kHz = 32ms per frame.
const FRAME_SAMPLES: usize = 512;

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
    /// Accumulator for incoming audio until we have a full frame
    audio_accumulator: Vec<f32>,
    /// Speech threshold (probability above = speech)
    speech_threshold: f32,
    /// Number of consecutive silence frames to end speech
    silence_frame_limit: u32,
    /// Minimum speech frames before allowing silence to end
    min_speech_frames: u32,
    // Running state
    in_speech: bool,
    silence_frames: u32,
    speech_frames: u32,
    /// Transitions detected within a single `process()` call are queued here
    /// so callers that consume one transition per call do not miss any.
    pending: VecDeque<bool>,
}

impl SileroVad {
    /// Load the Silero VAD ONNX model and check that it has the v5 interface.
    ///
    /// A v4 file, such as the one openWakeWord publishes, loads without error
    /// and only fails when it is run. The main loop logs VAD errors and carries
    /// on, so a recording left to end on silence would run to its length limit.
    pub fn new(model_path: &str, config: &VadConfig) -> Result<Self> {
        info!("Loading Silero VAD model from {model_path}");

        let mut builder = Session::builder(crate::onnx_env::get()?)
            .map_err(|e| anyhow::anyhow!("Failed to create VAD session builder: {e}"))?;
        builder = builder
            .with_intra_threads(1)
            .map_err(|e| anyhow::anyhow!("Failed to set VAD intra threads: {e}"))?;
        let session = builder
            .commit_from_file(model_path)
            .map_err(|e| anyhow::anyhow!("Failed to load Silero VAD model: {e}"))?;

        // silence_duration_ms / 32ms per frame (min 1 so small ms values still
        // require an actual silent frame instead of ending speech immediately)
        let silence_frame_limit = (config.silence_duration_ms / 32).max(1);
        let min_speech_frames = (config.min_speech_duration_ms / 32).max(1);

        let mut vad = Self {
            session,
            state: vec![0.0; STATE_SIZE],
            context: vec![0.0; CONTEXT_SAMPLES],
            diag_max_prob: 0.0,
            diag_min_prob: 1.0,
            diag_frames: 0,
            diag_last_log: std::time::Instant::now(),
            audio_accumulator: Vec::with_capacity(FRAME_SAMPLES),
            speech_threshold: config.speech_threshold,
            silence_frame_limit,
            min_speech_frames,
            in_speech: false,
            silence_frames: 0,
            speech_frames: 0,
            pending: VecDeque::new(),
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

        info!(
            speech_threshold = config.speech_threshold,
            silence_frame_limit, min_speech_frames, "Silero VAD loaded"
        );

        Ok(vad)
    }

    /// Feed audio samples and detect speech/silence transitions.
    ///
    /// Returns `Some(true)` when speech just started (transition to speech),
    /// `Some(false)` when speech just ended (transition to silence after enough
    /// silence frames), or `None` if no transition occurred.
    pub fn process(&mut self, audio: &[f32]) -> Result<Option<bool>> {
        // Drain any transition queued from a previous multi-frame call first
        // so callers that consume one transition per call never miss one.
        if let Some(t) = self.pending.pop_front() {
            // Still feed the new audio so we don't fall behind.
            self.audio_accumulator.extend_from_slice(audio);
            return Ok(Some(t));
        }

        self.audio_accumulator.extend_from_slice(audio);

        while self.audio_accumulator.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.audio_accumulator.drain(..FRAME_SAMPLES).collect();
            let prob = self.infer_frame(&frame)?;

            self.diag_frames += 1;
            if prob > self.diag_max_prob {
                self.diag_max_prob = prob;
            }
            if prob < self.diag_min_prob {
                self.diag_min_prob = prob;
            }

            if prob >= self.speech_threshold {
                self.silence_frames = 0;
                self.speech_frames += 1;

                if !self.in_speech {
                    self.in_speech = true;
                    info!(prob, "VAD: speech started");
                    self.pending.push_back(true);
                }
            } else if self.in_speech {
                self.silence_frames += 1;

                // Only end speech if we've had enough speech AND enough silence
                if self.silence_frames >= self.silence_frame_limit
                    && self.speech_frames >= self.min_speech_frames
                {
                    self.in_speech = false;
                    info!(
                        prob,
                        speech_frames = self.speech_frames,
                        silence_frames = self.silence_frames,
                        silence_frame_limit = self.silence_frame_limit,
                        "VAD: speech ended"
                    );
                    self.speech_frames = 0;
                    self.silence_frames = 0;
                    self.pending.push_back(false);
                }
            }
        }

        if self.diag_last_log.elapsed() >= std::time::Duration::from_secs(3) {
            info!(
                max_prob = self.diag_max_prob,
                min_prob = self.diag_min_prob,
                frames = self.diag_frames,
                in_speech = self.in_speech,
                speech_frames = self.speech_frames,
                silence_frames = self.silence_frames,
                threshold = self.speech_threshold,
                "VAD diag (3s window)"
            );
            self.diag_max_prob = 0.0;
            self.diag_min_prob = 1.0;
            self.diag_frames = 0;
            self.diag_last_log = std::time::Instant::now();
        }

        Ok(self.pending.pop_front())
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

        anyhow::ensure!(
            outputs.len() == 2,
            "Expected 2 VAD outputs, got {}",
            outputs.len()
        );
        let prob_view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract VAD probability: {e}"))?;
        anyhow::ensure!(
            prob_view.shape() == [1, 1],
            "Unexpected VAD probability shape {:?}",
            prob_view.shape()
        );
        let prob = prob_view[[0, 0]];
        anyhow::ensure!(
            (0.0..=1.0).contains(&prob),
            "VAD probability {prob} is out of range"
        );

        let state_view = outputs[1]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract VAD state: {e}"))?;
        anyhow::ensure!(
            state_view.shape() == [STATE_DIM_0, STATE_DIM_1, STATE_DIM_2],
            "Unexpected VAD state shape {:?}",
            state_view.shape()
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
        self.audio_accumulator.extend_from_slice(audio);
        let mut probs = Vec::new();
        while self.audio_accumulator.len() >= FRAME_SAMPLES {
            let frame: Vec<f32> = self.audio_accumulator.drain(..FRAME_SAMPLES).collect();
            probs.push(self.infer_frame(&frame)?);
        }
        Ok(probs)
    }

    /// Reset all state (call after processing a segment or on errors).
    pub fn reset(&mut self) {
        self.state.fill(0.0);
        self.context.fill(0.0);
        self.audio_accumulator.clear();
        self.in_speech = false;
        self.silence_frames = 0;
        self.speech_frames = 0;
        self.pending.clear();
    }
}
