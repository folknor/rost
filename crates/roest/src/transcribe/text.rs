use std::sync::Arc;

use roest_whisper::Error;

/// The text of one piece of a finished recording.
#[derive(Clone)]
pub enum PieceText {
    Text(String),
    /// The final of the piece failed for good.
    Failed(Arc<Error>),
}

/// The length of the text, never what was said. A failure is given in full.
impl std::fmt::Debug for PieceText {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Text(text) => f.debug_struct("Text").field("bytes", &text.len()).finish(),
            Self::Failed(error) => f.debug_tuple("Failed").field(error).finish(),
        }
    }
}

/// The final text of a recording, piece by piece.
#[derive(Clone, Debug, Default)]
pub struct FinalText {
    pub pieces: Vec<PieceText>,
}

impl FinalText {
    /// The zero-based piece index and cause of each gap, in order.
    pub fn failures(&self) -> impl Iterator<Item = (usize, &Error)> {
        self.pieces
            .iter()
            .enumerate()
            .filter_map(|(i, piece)| match piece {
                PieceText::Failed(error) => Some((i, error.as_ref())),
                PieceText::Text(_) => None,
            })
    }

    /// Whether any piece has text. A recording whose every piece failed or
    /// came back empty has nothing to type.
    pub fn has_text(&self) -> bool {
        self.pieces
            .iter()
            .any(|piece| matches!(piece, PieceText::Text(text) if !text.is_empty()))
    }

    /// The texts joined with one space, with `mark` where a piece failed.
    pub fn render(&self, mark: &str) -> String {
        let mut text = String::new();
        for piece in &self.pieces {
            match piece {
                PieceText::Text(piece) => join(&mut text, piece),
                PieceText::Failed(_) => join(&mut text, mark),
            }
        }
        text
    }
}

/// Add `more` to `text` with one space between them, or none if either is empty. The rule for
/// the texts of pieces, and for the two parts of a live text. Each piece was decoded and trimmed
/// on its own, so none has a space of the model's left at its ends. Segments of one transcript
/// do, and are joined by [`roest_whisper::transcript::join`].
pub fn join(text: &mut String, more: &str) {
    if more.is_empty() {
        return;
    }
    if !text.is_empty() {
        text.push(' ');
    }
    text.push_str(more);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_pieces_are_silent_and_failed_pieces_leave_marks() {
        use PieceText::{Failed, Text};
        let failed = || {
            Failed(Arc::new(Error::Scores {
                window_start: roest_whisper::Frames::ZERO,
                step: 0,
                row: 0,
            }))
        };
        let mut text = FinalText {
            pieces: vec![failed(), Text(String::new()), failed()],
        };
        assert!(!text.has_text());
        assert_eq!(text.failures().map(|(i, _)| i).collect::<Vec<_>>(), [0, 2]);
        assert_eq!(text.render("[...]"), "[...] [...]");
        text.pieces.push(Text("Hei".into()));
        text.pieces.push(failed());
        assert!(text.has_text());
        assert_eq!(text.render("[...]"), "[...] [...] Hei [...]");
        assert_eq!(text.render(""), "Hei");
    }
}
