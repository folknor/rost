//! Token ids, and the text they stand for.

use crate::error::{Error, Result};
use crate::language::Language;

/// The ids of the tokens that are not text. Every id from `end_of_text` up is special, and every id
/// from `timestamp_begin` up is a time in the window, in steps of 20 ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokens {
    pub end_of_text: u32,
    pub start_of_transcript: u32,
    /// Language tokens, directly after `start_of_transcript`. None in English-only models.
    pub languages: u32,
    pub translate: u32,
    pub transcribe: u32,
    pub start_of_lm: u32,
    pub previous_text: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
}

impl SpecialTokens {
    /// The special tokens of a model with `vocab` tokens. They follow from that number alone, and
    /// only the three sizes that Whisper models have are known.
    pub fn for_vocab_size(vocab: usize) -> Result<Self> {
        let (end_of_text, languages) = match vocab {
            51_864 => (50_256, 0),
            51_865 => (50_257, 99),
            51_866 => (50_257, 100),
            _ => {
                return Err(Error::Model(format!(
                    "a vocabulary of {vocab} tokens, which no Whisper model has"
                )));
            }
        };
        let start_of_transcript = end_of_text + 1;
        // English-only models have ids for 99 languages too, but were not trained to use them.
        let language_ids = if languages == 0 { 99 } else { languages };
        let translate = start_of_transcript + 1 + language_ids;
        Ok(Self {
            end_of_text,
            start_of_transcript,
            languages,
            translate,
            transcribe: translate + 1,
            start_of_lm: translate + 2,
            previous_text: translate + 3,
            no_speech: translate + 4,
            no_timestamps: translate + 5,
            timestamp_begin: translate + 6,
        })
    }

    /// English-only models take no language and no task token in their prompt.
    pub fn is_multilingual(&self) -> bool {
        self.languages > 0
    }

    /// The token that selects `language`, or `None` if the model only knows English and that is
    /// the language asked for.
    pub fn language(&self, language: Language) -> Result<Option<u32>> {
        if !self.is_multilingual() && language == Language::ENGLISH {
            return Ok(None);
        }
        if language.index() < self.languages {
            return Ok(Some(self.start_of_transcript + 1 + language.index()));
        }
        Err(Error::Options(format!(
            "language {language}, which the model does not know"
        )))
    }
}

/// The text of each token, and which tokens are special.
#[derive(Clone, Debug)]
pub struct Vocab {
    pieces: Vec<Vec<u8>>,
    special: SpecialTokens,
}

impl Vocab {
    /// `pieces[id]` is the text of token `id`. Pieces are bytes, since a character can be split
    /// over several tokens. Files can leave out special tokens at the end, which then have no text.
    pub fn new(pieces: Vec<Vec<u8>>, special: SpecialTokens) -> Self {
        Self { pieces, special }
    }

    pub fn special(&self) -> &SpecialTokens {
        &self.special
    }

    /// The bytes of a text token, or nothing for a special one.
    pub fn piece(&self, id: u32) -> &[u8] {
        if id >= self.special.end_of_text {
            return &[];
        }
        usize::try_from(id)
            .ok()
            .and_then(|i| self.pieces.get(i))
            .map_or(&[], Vec::as_slice)
    }

    /// The text token with exactly these bytes. It searches the whole vocabulary, so look tokens up
    /// once and keep the ids.
    pub fn find(&self, piece: &[u8]) -> Option<u32> {
        (0..self.special.end_of_text)
            .zip(&self.pieces)
            .find(|(_, known)| known.as_slice() == piece)
            .map(|(id, _)| id)
    }

    /// The text of `ids`, skipping special tokens. The bytes are joined first, so that characters
    /// split over tokens come out whole.
    pub fn text(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.piece(id)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPECIAL: SpecialTokens = SpecialTokens {
        end_of_text: 4,
        start_of_transcript: 5,
        languages: 30,
        translate: 36,
        transcribe: 37,
        start_of_lm: 38,
        previous_text: 39,
        no_speech: 40,
        no_timestamps: 41,
        timestamp_begin: 42,
    };

    #[test]
    fn text_joins_split_characters_and_skips_special_tokens() {
        let pieces = [&b" r"[..], b"\xc3", b"\xb8", b"st", b"<|endoftext|>"];
        let vocab = Vocab::new(pieces.map(<[u8]>::to_vec).to_vec(), SPECIAL);
        assert_eq!(vocab.text(&[0, 1, 2, 3, 4, 45]), " røst");
        assert_eq!(vocab.find(b"st"), Some(3));
        assert_eq!(vocab.find(b"<|endoftext|>"), None);
        assert_eq!(vocab.piece(1000), b"");
    }

    #[test]
    fn special_tokens_follow_from_the_vocabulary_size() {
        let ids = |vocab| {
            let special = SpecialTokens::for_vocab_size(vocab).expect("a Whisper size");
            // Timestamps from 0 to 30 s in steps of 20 ms fill the rest.
            assert_eq!(special.timestamp_begin as usize + 1501, vocab);
            [
                special.end_of_text,
                special.start_of_transcript,
                special.languages,
                special.translate,
                special.transcribe,
                special.no_speech,
                special.no_timestamps,
                special.timestamp_begin,
            ]
        };
        assert_eq!(
            ids(51_864),
            [50_256, 50_257, 0, 50_357, 50_358, 50_361, 50_362, 50_363]
        );
        assert_eq!(
            ids(51_865),
            [50_257, 50_258, 99, 50_358, 50_359, 50_362, 50_363, 50_364]
        );
        assert_eq!(
            ids(51_866),
            [50_257, 50_258, 100, 50_359, 50_360, 50_363, 50_364, 50_365]
        );
        for vocab in [0, 51_863, 51_867] {
            assert!(SpecialTokens::for_vocab_size(vocab).is_err());
        }
    }

    #[test]
    fn languages_the_model_lacks_are_refused() {
        assert_eq!(SPECIAL.language(Language::NORWEGIAN).ok(), Some(Some(35)));
        assert!(SPECIAL.language(Language::NYNORSK).is_err());
        let english = SpecialTokens {
            languages: 0,
            ..SPECIAL
        };
        assert_eq!(english.language(Language::ENGLISH).ok(), Some(None));
        assert!(english.language(Language::NORWEGIAN).is_err());
    }
}
