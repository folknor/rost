use std::time::Duration;

/// What was said in a clip.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Transcript {
    pub segments: Vec<Segment>,
}

impl Transcript {
    /// The text of all segments, without space at either end.
    pub fn text(&self) -> String {
        let all: String = self.segments.iter().map(|s| s.text.as_str()).collect();
        all.trim().to_owned()
    }
}

/// A stretch of text between two timestamps.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// From the start of the clip.
    pub start: Duration,
    pub end: Duration,
    /// As the model wrote it, so usually with a space in front.
    pub text: String,
    /// The probability that the segment's window holds no speech, from the model's output at the
    /// start of the transcript. All segments of a window share it.
    pub no_speech_prob: f32,
    /// The average log-probability per token of the segment's window.
    pub avg_logprob: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_joins_segments_as_the_model_spaced_them() {
        let segment = |text: &str| Segment {
            start: Duration::ZERO,
            end: Duration::ZERO,
            text: text.to_owned(),
            no_speech_prob: 0.0,
            avg_logprob: 0.0,
        };
        let transcript = Transcript {
            segments: vec![segment(" Hei."), segment(" Ha det.")],
        };
        assert_eq!(transcript.text(), "Hei. Ha det.");
        assert_eq!(Transcript::default().text(), "");
    }
}
