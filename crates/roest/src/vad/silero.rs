use std::fmt;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use crate::Probability;
use crate::vad::network::{Network, State};
use crate::vad::{
    ClipOptions, Error, FRAME_SAMPLES, Fingerprint, FrameBuffer, FrameError, ModelError, Score,
    file, policy,
};

/// No audio with a full scale of 1 has samples beyond this. Far beyond it the network's numbers
/// overflow. Loud audio in whole numbers of 16 bits, not scaled down, also ends up here.
const MAX_SAMPLE: f32 = 100.0;

/// FNV-1a over every byte of an ONNX file, including the trained weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FileFingerprint(pub u64);

impl FileFingerprint {
    pub(super) fn of(bytes: &[u8]) -> Self {
        Self(crate::fnv1a(bytes.iter().copied()))
    }
}

/// Written as [`Fingerprint`] is.
impl fmt::Display for FileFingerprint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

/// A loaded Silero VAD network. Clones share its weights.
///
/// The golden test `silero_gives_what_onnx_runtime_gave` checks numerical
/// agreement with ONNX Runtime.
#[derive(Clone)]
pub struct Silero {
    network: Arc<Network>,
    network_fingerprint: Fingerprint,
    file_fingerprint: FileFingerprint,
}

impl Silero {
    /// Loads a supported Silero VAD ONNX file and tries it on silence.
    ///
    /// Only regular files up to 16 MiB with a known network are accepted.
    pub fn load(path: &Path) -> crate::vad::Result<Self> {
        let bytes =
            crate::input::read(path, crate::onnx::MAX_BYTES).map_err(|source| Error::Io {
                path: path.to_owned(),
                source,
            })?;
        Self::from_bytes(&bytes).map_err(|source| Error::Model {
            path: path.to_owned(),
            source,
        })
    }

    /// Loads a supported Silero VAD ONNX model (up to 16 MiB) from memory and tries it on silence.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ModelError> {
        let (network, network_fingerprint) = file::read(bytes, &file::KNOWN)?;
        let silero = Self {
            network: Arc::new(network),
            network_fingerprint,
            file_fingerprint: FileFingerprint::of(bytes),
        };
        // Twice, so that the second frame follows another.
        let mut stream = silero.stream();
        for _ in 0..2 {
            stream
                .push(&[0.0; FRAME_SAMPLES])
                .map_err(|_| ModelError::FailedSilenceCheck)?;
        }
        Ok(silero)
    }

    /// Digest of the complete file, including the trained weights.
    pub fn file_fingerprint(&self) -> FileFingerprint {
        self.file_fingerprint
    }

    /// Fingerprint used to recognize the supported ONNX network. Selected
    /// weight payloads are excluded, so different weights can share it.
    pub fn network_fingerprint(&self) -> Fingerprint {
        self.network_fingerprint
    }

    /// Starts on new audio.
    pub fn stream(&self) -> Stream {
        Stream {
            network: Arc::clone(&self.network),
            state: State::START,
        }
    }

    /// The probability of speech in every frame of a clip. Silence is added to fill the last one.
    pub fn probabilities(&self, clip: &[f32]) -> crate::vad::Result<Vec<f32>> {
        self.map_frames(clip, Probability::get).map_err(Error::from)
    }

    fn map_frames<T>(&self, clip: &[f32], map: fn(Probability) -> T) -> Result<Vec<T>, FrameError> {
        let mut stream = self.stream();
        let mut samples = clip;
        let mut frames = FrameBuffer::default();
        let mut probabilities = Vec::with_capacity(clip.len().div_ceil(FRAME_SAMPLES));
        while let Some(frame) = frames.next(&mut samples) {
            probabilities.push(map(stream.push(frame)?));
        }
        let rest = frames.tail();
        if !rest.is_empty() {
            let mut last = [0.0; FRAME_SAMPLES];
            last[..rest.len()].copy_from_slice(rest);
            probabilities.push(map(stream.push(&last)?));
        }
        Ok(probabilities)
    }

    /// The ranges of samples in a clip where someone speaks, in order. Returns an empty
    /// vector if nobody speaks.
    ///
    /// Very quiet speech is not found either: with test sentences scaled to 1% (40 dB
    /// down) the network mostly stayed below 0.5, while at 10% it heard them almost as at
    /// full level. ONNX Runtime gives the same scores. Raising the level of a quiet clip
    /// first is up to the caller.
    pub fn speech(
        &self,
        clip: &[f32],
        options: &ClipOptions,
    ) -> crate::vad::Result<Vec<Range<usize>>> {
        let scores = self.map_frames(clip, Score::Heard)?;
        policy::scored_ranges(&scores, clip.len(), options).map_err(Error::Options)
    }
}

impl fmt::Debug for Silero {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Silero").finish_non_exhaustive()
    }
}

/// Audio that the network listens to, one frame after the other.
#[derive(Clone)]
pub struct Stream {
    network: Arc<Network>,
    state: State,
}

impl Stream {
    /// The probability, from 0 to 1, that someone speaks in the next frame.
    ///
    /// On an error it forgets the earlier audio, so that one bad frame cannot spoil the later ones.
    pub fn push(&mut self, frame: &[f32; FRAME_SAMPLES]) -> Result<Probability, FrameError> {
        // Not a number is not in any range.
        let is_audio = frame.iter().all(|s| (-MAX_SAMPLE..=MAX_SAMPLE).contains(s));
        let result = if is_audio {
            self.network.run(&mut self.state, frame)
        } else {
            Err(FrameError::Audio)
        };
        if result.is_err() {
            self.reset();
        }
        result
    }

    /// Forgets all earlier audio.
    pub fn reset(&mut self) {
        self.state = State::START;
    }
}

impl fmt::Debug for Stream {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Stream").finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // This crate is also used without the app environment helper.
    #[allow(clippy::disallowed_methods)]
    fn model() -> Option<Vec<u8>> {
        let dir = std::env::var_os("ROST_TEST_VAD_MODEL_DIR")
            .filter(|value| !value.is_empty())
            .map_or_else(
                || Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/vad"),
                std::path::PathBuf::from,
            );
        let path = dir.join("silero_vad.onnx");
        match crate::input::read(&path, crate::onnx::MAX_BYTES) {
            Ok(bytes) => Some(bytes),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                eprintln!("skipping: {path:?} is missing (set ROST_TEST_VAD_MODEL_DIR)");
                None
            }
            Err(err) => panic!("{path:?}: {err}"),
        }
    }

    #[test]
    fn a_failed_load_names_the_file_and_leaves_the_cause_to_its_source() {
        use std::error::Error as _;

        let missing = Silero::load(Path::new("no such file.onnx")).expect_err("no file");
        assert!(matches!(missing, Error::Io { .. }));
        assert_eq!(missing.to_string(), "cannot read no such file.onnx");
        assert!(missing.source().expect("a cause").is::<std::io::Error>());

        // This source file is there, but is no model.
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("src/vad/silero.rs");
        let other = Silero::load(&path).expect_err("no model");
        assert!(matches!(other, Error::Model { .. }));
        assert_eq!(
            other.to_string(),
            format!("cannot use {}", crate::diagnostic::path(&path))
        );
        let model = other.source().expect("a cause");
        assert!(model.is::<ModelError>());
        let parser = model.source().expect("parser");
        assert!(parser.is::<crate::onnx::Error>());
        assert_eq!(format!("{other:#}"), format!("{other}: {model}: {parser}"));
        assert_eq!(
            crate::diagnostic::chain(&other).to_string(),
            format!("{other:#}")
        );
    }

    /// How far a probability may be from ONNX Runtime's. See `silero_gives_what_onnx_runtime_gave`.
    const TOLERANCE: f32 = 1e-4;

    /// About two seconds that sound a little like speech: a buzz through moving resonances, in syllables,
    /// with hiss, a start of hiss alone and a silent part. Made with whole numbers, so that it is the
    /// same on every machine.
    fn signal() -> Vec<f32> {
        let mut noise = 0x2545_f491u32;
        let mut phases = [0u32; 3];
        let frame = u32::try_from(FRAME_SAMPLES).expect("frame size");
        (0..60 * frame)
            .map(|i| {
                noise ^= noise << 13;
                noise ^= noise >> 17;
                noise ^= noise << 5;
                let syllable = i / 2400;
                let steps = [
                    38 + syllable % 5 * 3,
                    190 + syllable % 3 * 70,
                    420 - syllable % 4 * 40,
                ];
                for (phase, step) in phases.iter_mut().zip(steps) {
                    *phase = (*phase + step) % 4096;
                }
                let wave = |phase: u32| i64::from(phase.min(4096 - phase)) - 1024;
                let buzz = i64::from(4096 - phases[0]).pow(2) / 4096;
                let voice = buzz * (wave(phases[1]) * 2 + wave(phases[2])) / 1024;
                let loudness = i64::from((i % 2400).min(2400 - i % 2400));
                let hiss = i64::from(noise >> 16) - 32768;
                let value = match i / (10 * frame) {
                    0 => hiss / 64,
                    5 => 0,
                    _ => voice * loudness / 1200 + hiss / 128,
                };
                value as f32 / 32768.0
            })
            .collect()
    }

    fn numbers(line: &str) -> Vec<f32> {
        let numbers = line.split(' ').map(str::parse);
        numbers
            .collect::<std::result::Result<_, _>>()
            .expect("numbers")
    }

    /// `golden.txt` has what ONNX Runtime 1.31 gave for the installed file, version 6.2.1: the
    /// probabilities of all frames, and the whole state after some of them.
    ///
    /// The differences come from adding the same products in another order. Over 1.6 million frames of
    /// recordings and test signals, at levels from -60 dB to far too loud, the largest was 0.000025.
    /// That is far below what a probability can mean: rounding a recording to 16 bits already moves
    /// some by 0.01 and more. With version 6.3 and audio at -60 dB they were up to 0.0007 apart.
    #[test]
    #[ignore = "requires an external Silero VAD ONNX file"]
    fn silero_gives_what_onnx_runtime_gave() {
        let Some(bytes) = model() else { return };
        let silero = Silero::from_bytes(&bytes).expect("a supported Silero model");
        assert_eq!(
            silero.file_fingerprint(),
            FileFingerprint(0x8b52_97d0_7884_c62c),
            "golden.txt requires the Silero VAD 6.2.1 export in ROST_TEST_VAD_MODEL_DIR"
        );
        let mut golden = include_str!("golden.txt").lines();
        let probabilities = numbers(golden.next().expect("a line"));
        let states: Vec<_> = golden
            .map(|line| line.split_once(' ').expect("a frame and its state"))
            .map(|(frame, state)| (frame.parse::<usize>().expect("a number"), numbers(state)))
            .collect();
        assert_eq!((probabilities.len(), states.len()), (60, 5));
        let near = |a: &f32, b: &f32| (a - b).abs() < TOLERANCE;

        let signal = signal();
        let mut stream = silero.stream();
        let mut compared = 0;
        for (i, frame) in signal.as_chunks().0.iter().enumerate() {
            let found = stream.push(frame).expect("a probability").get();
            assert!(near(&found, &probabilities[i]), "frame {i}: {found}");
            for (_, state) in states.iter().filter(|(at, _)| *at == i) {
                let State { hidden, cell, .. } = &stream.state;
                assert!(
                    hidden
                        .iter()
                        .chain(cell)
                        .zip(state)
                        .all(|(a, b)| near(a, b))
                );
                compared += hidden.len() + cell.len();
            }
        }
        assert_eq!(compared, 5 * state_len());
        // It has to tell some of it from the rest, or this shows little.
        let spoken = probabilities.iter().filter(|&&p| p > 0.5).count();
        assert!((10..50).contains(&spoken), "{spoken}");
    }

    fn state_len() -> usize {
        let State { hidden, cell, .. } = State::START;
        hidden.len() + cell.len()
    }

    #[test]
    #[ignore = "requires an external Silero VAD ONNX file"]
    fn streams_do_not_affect_each_other_and_forget_bad_audio() {
        let Some(bytes) = model() else { return };
        let silero = Silero::from_bytes(&bytes).expect("the model");
        let signal = signal();
        let alone = silero.probabilities(&signal).expect("probabilities");
        let options = ClipOptions::new(std::time::Duration::from_secs(1));
        assert_eq!(
            silero.speech(&signal, &options).expect("speech"),
            crate::vad::speech_ranges(&alone, signal.len(), &options).expect("ranges")
        );
        assert_eq!(
            silero.file_fingerprint(),
            FileFingerprint(crate::fnv1a(bytes.iter().copied()))
        );
        let (mut one, mut two) = (silero.stream(), silero.stream());
        for (i, frame) in signal.as_chunks().0.iter().enumerate() {
            assert_eq!(one.push(frame).ok().map(Probability::get), Some(alone[i]));
            if i == 7 {
                for bad in [f32::NAN, f32::INFINITY, -32768.0] {
                    let mut frame = *frame;
                    frame[300] = bad;
                    assert!(matches!(two.push(&frame), Err(FrameError::Audio)));
                }
            }
            // From frame 8 the second has heard nothing before, so it is at the start of the signal.
            let frame = &signal.as_chunks().0[if i < 8 { i } else { i - 8 }];
            let expected = if i < 8 { alone[i] } else { alone[i - 8] };
            if i != 7 {
                assert_eq!(two.push(frame).ok().map(Probability::get), Some(expected));
            }
        }
        // A last frame that is not full counts as followed by silence.
        let short = silero
            .probabilities(&signal[..1000])
            .expect("probabilities");
        let mut filled = signal[..1000].to_vec();
        filled.resize(1024, 0.0);
        assert_eq!(Some(short), silero.probabilities(&filled).ok());
    }
}
