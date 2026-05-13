use anyhow::Result;
use ort::session::Session;
use ort::value::Tensor;
use std::collections::VecDeque;
use tracing::{debug, info};

use crate::config::VadConfig;

/// Frame size in samples: 512 at 16kHz = 32ms per frame.
const FRAME_SAMPLES: usize = 512;

/// Silero VAD hidden/cell state dimensions: [2, 1, 128].
const STATE_DIM_0: usize = 2;
const STATE_DIM_1: usize = 1;
const STATE_DIM_2: usize = 128;
const STATE_SIZE: usize = STATE_DIM_0 * STATE_DIM_1 * STATE_DIM_2;

/// Silero VAD v5 voice activity detector via ONNX Runtime.
///
/// Processes 512-sample frames (32ms at 16kHz) and returns speech probability.
/// Maintains LSTM hidden/cell state between frames for temporal context.
pub struct SileroVad {
    session: Session,
    /// LSTM hidden state, carried between frames
    h: Vec<f32>,
    /// LSTM cell state, carried between frames
    c: Vec<f32>,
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
    /// Load the Silero VAD ONNX model.
    pub fn new(model_path: &str, config: &VadConfig) -> Result<Self> {
        info!("Loading Silero VAD model from {model_path}");

        let mut builder = Session::builder()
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

        info!(
            speech_threshold = config.speech_threshold,
            silence_frame_limit,
            min_speech_frames,
            "Silero VAD loaded"
        );

        Ok(Self {
            session,
            h: vec![0.0; STATE_SIZE],
            c: vec![0.0; STATE_SIZE],
            audio_accumulator: Vec::with_capacity(FRAME_SAMPLES),
            speech_threshold: config.speech_threshold,
            silence_frame_limit,
            min_speech_frames,
            in_speech: false,
            silence_frames: 0,
            speech_frames: 0,
            pending: VecDeque::new(),
        })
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

            if prob >= self.speech_threshold {
                self.silence_frames = 0;
                self.speech_frames += 1;

                if !self.in_speech {
                    self.in_speech = true;
                    debug!(prob, "VAD: speech started");
                    self.pending.push_back(true);
                }
            } else if self.in_speech {
                self.silence_frames += 1;

                // Only end speech if we've had enough speech AND enough silence
                if self.silence_frames >= self.silence_frame_limit
                    && self.speech_frames >= self.min_speech_frames
                {
                    self.in_speech = false;
                    debug!(
                        prob,
                        speech_frames = self.speech_frames,
                        "VAD: speech ended"
                    );
                    self.speech_frames = 0;
                    self.silence_frames = 0;
                    self.pending.push_back(false);
                }
            }
        }

        Ok(self.pending.pop_front())
    }

    /// Run Silero VAD inference on a single 512-sample frame.
    /// Returns speech probability 0.0-1.0.
    fn infer_frame(&mut self, frame: &[f32]) -> Result<f32> {
        // Input: [1, 512]
        let input_tensor =
            Tensor::from_array(([1usize, FRAME_SAMPLES], frame.to_vec().into_boxed_slice()))
                .map_err(|e| anyhow::anyhow!("Failed to create VAD input tensor: {e}"))?;

        // Hidden state: [2, 1, 128]
        let h_tensor = Tensor::from_array((
            [STATE_DIM_0, STATE_DIM_1, STATE_DIM_2],
            self.h.clone().into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create VAD h tensor: {e}"))?;

        // Cell state: [2, 1, 128]
        let c_tensor = Tensor::from_array((
            [STATE_DIM_0, STATE_DIM_1, STATE_DIM_2],
            self.c.clone().into_boxed_slice(),
        ))
        .map_err(|e| anyhow::anyhow!("Failed to create VAD c tensor: {e}"))?;

        // Silero VAD expects inputs in order: input, h, c
        let outputs = self
            .session
            .run(ort::inputs![input_tensor, h_tensor, c_tensor])
            .map_err(|e| anyhow::anyhow!("Silero VAD inference failed: {e}"))?;

        // Output order: probability [1], h_out [2,1,128], c_out [2,1,128]
        let prob_view = outputs[0]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract VAD probability: {e}"))?;
        let prob = prob_view.iter().copied().next().unwrap_or(0.0);

        // Update hidden state
        let h_view = outputs[1]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract VAD h state: {e}"))?;
        self.h = h_view.iter().copied().collect();

        let c_view = outputs[2]
            .try_extract_array::<f32>()
            .map_err(|e| anyhow::anyhow!("Failed to extract VAD c state: {e}"))?;
        self.c = c_view.iter().copied().collect();

        Ok(prob)
    }

    /// Reset all state (call after processing a segment or on errors).
    pub fn reset(&mut self) {
        self.h.fill(0.0);
        self.c.fill(0.0);
        self.audio_accumulator.clear();
        self.in_speech = false;
        self.silence_frames = 0;
        self.speech_frames = 0;
        self.pending.clear();
    }
}
