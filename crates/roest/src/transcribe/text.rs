/// The text of one piece of a finished recording.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PieceText {
    Text(String),
    /// The final of the piece failed for good.
    Failed,
}

/// The final text of a recording, piece by piece.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct FinalText {
    pub pieces: Vec<PieceText>,
}

impl FinalText {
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
                PieceText::Failed => join(&mut text, mark),
            }
        }
        text
    }
}

/// Join nonempty pieces with one space. Each was decoded and trimmed on its own, so none has a
/// space of the model's left at its ends. Segments of one transcript do, and are joined by
/// [`roest_whisper::transcript::join`].
pub(crate) fn join(text: &mut String, more: &str) {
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
        let mut text = FinalText {
            pieces: vec![Failed, Text(String::new()), Failed],
        };
        assert!(!text.has_text());
        assert_eq!(text.render("[...]"), "[...] [...]");
        text.pieces.push(Text("Hei".into()));
        text.pieces.push(Failed);
        assert!(text.has_text());
        assert_eq!(text.render("[...]"), "[...] [...] Hei [...]");
        assert_eq!(text.render(""), "Hei");
    }
}
