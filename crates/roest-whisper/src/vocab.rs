//! Token ids, and the text they stand for.
//!
//! An id is a plain `u32`, also in the search, where that type means nothing else. A type of its own
//! would have no rule to hold: any id can index the scores, and what one stands for depends on the
//! vocabulary, which [`SpecialTokens::classify`] answers. No id crosses the engine's interface.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use crate::Positions;
use crate::error::{Error, ModelError, OptionError, Result};
use crate::language::Language;

/// The ids of the tokens that are not text, as far as the engine uses them. Every id from
/// `end_of_text` up is special, and every id from `timestamp_begin` up is a time in the window, in
/// steps of 20 ms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokens {
    pub end_of_text: u32,
    pub start_of_transcript: u32,
    /// Language tokens, directly after `start_of_transcript`. None in English-only models.
    pub languages: u32,
    pub transcribe: u32,
    pub previous_text: u32,
    pub no_speech: u32,
    pub no_timestamps: u32,
    pub timestamp_begin: u32,
}

/// Classification of an id in this vocabulary. A timestamp counts from the start of its window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Token {
    Text,
    EndOfText,
    Timestamp(Positions),
    Other,
}

impl SpecialTokens {
    /// Some GGML conversions leave the old English end token empty.
    fn placeholder(&self, id: u32, piece: &[u8]) -> bool {
        self.is_multilingual() && id == 50_256 && piece.is_empty()
    }

    fn text_ids(&self) -> std::ops::Range<u32> {
        0..self.end_of_text
    }

    pub(crate) fn is_text(&self, id: u32) -> bool {
        self.text_ids().contains(&id)
    }

    pub(crate) fn classify(&self, id: u32) -> Token {
        if self.is_text(id) {
            Token::Text
        } else if id == self.end_of_text {
            Token::EndOfText
        } else if let Some(step) = id.checked_sub(self.timestamp_begin) {
            Token::Timestamp(Positions::new(step as usize))
        } else {
            Token::Other
        }
    }

    /// The special tokens of a model with `vocab` tokens. They follow from that number alone, and
    /// only the three sizes that Whisper models have are known.
    pub fn for_vocab_size(vocab: usize) -> Result<Self, ModelError> {
        let (end_of_text, languages) = match vocab {
            51_864 => (50_256, 0),
            51_865 => (50_257, 99),
            51_866 => (50_257, 100),
            _ => return Err(ModelError::VocabularySize { size: vocab }),
        };
        let start_of_transcript = end_of_text + 1;
        // English-only models have ids for 99 languages too, but were not trained to use them.
        let language_ids = if languages == 0 { 99 } else { languages };
        let translate = start_of_transcript + 1 + language_ids;
        Ok(Self {
            end_of_text,
            start_of_transcript,
            languages,
            transcribe: translate + 1,
            // The one between is `<|startoflm|>`, which the engine has no use for.
            previous_text: translate + 3,
            no_speech: translate + 4,
            no_timestamps: translate + 5,
            timestamp_begin: translate + 6,
        })
    }

    pub(crate) fn transcription_prompt(
        &self,
        language: Language,
        timestamps: bool,
    ) -> Result<impl Iterator<Item = u32>> {
        let language = self.language(language)?;
        Ok(std::iter::once(self.start_of_transcript)
            .chain(language.into_iter().flat_map(|id| [id, self.transcribe]))
            .chain((!timestamps).then_some(self.no_timestamps)))
    }

    /// Reserve the longer prefix so the same text works with and without timestamps.
    pub(crate) fn prefix_len(&self) -> usize {
        self.transcription_prompt(Language::ENGLISH, false)
            .expect("all supported vocabularies accept English")
            .count()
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
        Err(Error::Options(OptionError::LanguageUnavailable(language)))
    }
}

/// What only describes sounds, on its own or after a space. This is OpenAI's list, which
/// whisper.cpp has too, in the form kjarni gives it. See `THIRD-PARTY-NOTICES.md`.
const SYMBOLS: &[&str] = &[
    "\"",
    "#",
    "(",
    ")",
    "*",
    "+",
    "/",
    ":",
    ";",
    "<",
    "=",
    ">",
    "@",
    "[",
    "\\",
    "]",
    "^",
    "_",
    "`",
    "{",
    "|",
    "}",
    "~",
    "「",
    "」",
    "『",
    "』",
    "<<",
    ">>",
    "<<<",
    ">>>",
    "--",
    "---",
    "-(",
    "-[",
    "('",
    "(\"",
    "((",
    "))",
    "(((",
    ")))",
    "[[",
    "]]",
    "{{",
    "}}",
    "\u{266a}\u{266a}",
    "\u{266a}\u{266a}\u{266a}",
    "\u{2669}",
    "\u{266a}",
    "\u{266b}",
    "\u{266c}",
    "\u{266d}",
    "\u{266e}",
    "\u{266f}",
];

/// Music notes can be split over two tokens, and this is the first of them. OpenAI suppresses it,
/// whisper.cpp does not.
const HALF_A_NOTE: &[u8] = b"\xe2\x99";

fn is_non_speech(piece: &[u8]) -> bool {
    // These two are fine inside a word, but not at the start of one.
    if piece == b" -" || piece == b" '" {
        return true;
    }
    let symbol = piece.strip_prefix(b" ").unwrap_or(piece);
    // Nearly every piece is a word, and needs no search.
    !symbol.first().is_none_or(u8::is_ascii_alphanumeric)
        && (symbol == HALF_A_NOTE || SYMBOLS.iter().any(|known| known.as_bytes() == symbol))
}

/// The text of each token, and which tokens are special.
#[derive(Clone, Debug)]
pub struct Vocab {
    pieces: Vec<Vec<u8>>,
    blank: Option<u32>,
    suppressed: Vec<u32>,
    special: SpecialTokens,
    /// Multilingual GGML files may leave GPT-2's old end slot empty.
    /// Never score that placeholder, even with non-speech suppression off.
    placeholder: Option<u32>,
    /// The id of each text piece that is not empty, with one for every single byte.
    ids: HashMap<Vec<u8>, u32>,
    /// The bytes of the longest text piece.
    longest: usize,
}

impl Vocab {
    /// `pieces[id]` is the text of token `id`. Pieces are bytes, since a character can be split
    /// over several tokens. Files can leave out special tokens at the end, which then have no text.
    ///
    /// Refused if the pieces cannot be used to encode text: one is there twice, or a single byte
    /// has no piece of its own.
    pub fn new(pieces: Vec<Vec<u8>>, special: SpecialTokens) -> Result<Self, ModelError> {
        let ids = encoder(&pieces, special)?;
        Ok(Self::with_ids(pieces, special, ids))
    }

    /// A vocabulary of just these pieces, for tests of what comes out of a model. It has no table
    /// to encode text with.
    #[cfg(test)]
    pub fn scripted(pieces: Vec<Vec<u8>>, special: SpecialTokens) -> Self {
        Self::with_ids(pieces, special, HashMap::new())
    }

    fn with_ids(pieces: Vec<Vec<u8>>, special: SpecialTokens, ids: HashMap<Vec<u8>, u32>) -> Self {
        let mut blank = None;
        let mut suppressed = Vec::new();
        let mut placeholder = None;
        let mut longest = 1;
        for (id, piece) in special.text_ids().zip(&pieces) {
            longest = longest.max(piece.len());
            if piece == b" " {
                blank = Some(id);
            } else if special.placeholder(id, piece) {
                placeholder = Some(id);
                suppressed.push(id);
            } else if is_non_speech(piece) {
                suppressed.push(id);
            }
        }
        Self {
            placeholder,
            pieces,
            blank,
            suppressed,
            special,
            ids,
            longest,
        }
    }

    /// No encoding of `text` has fewer tokens. Costs nothing, however long the text is.
    pub(crate) fn fewest_tokens(&self, text: &str) -> usize {
        text.len().div_ceil(self.longest)
    }

    /// Approximate OpenAI's tokenizer. Rust Alphabetic includes marks such as U+05B0 that GPT-2's
    /// letter category excludes, so merges can cross those boundaries. Each part is encoded by
    /// byte-pair merges. Whisper's tokens are numbered in the order of their merges, so the id is the
    /// rank of a merge, and the file needs no list of merges. Special tokens are never produced:
    /// text that looks like one is encoded as ordinary text.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut tokens = Vec::new();
        for part in split(text) {
            merge(part.as_bytes(), &self.ids, &mut tokens);
        }
        tokens
    }

    pub(crate) fn blank(&self) -> Option<u32> {
        self.blank
    }

    pub(crate) fn suppressed(&self, enabled: bool) -> &[u32] {
        if enabled {
            &self.suppressed
        } else {
            self.placeholder.as_slice()
        }
    }

    pub fn special(&self) -> &SpecialTokens {
        &self.special
    }

    /// The bytes of a text token, or nothing for a special one.
    pub fn piece(&self, id: u32) -> &[u8] {
        if !self.special.is_text(id) {
            return &[];
        }
        usize::try_from(id)
            .ok()
            .and_then(|i| self.pieces.get(i))
            .map_or(&[], Vec::as_slice)
    }

    /// The text token with exactly these bytes. It searches the whole vocabulary, so look tokens up
    /// once and keep the ids.
    #[cfg(test)]
    pub fn find(&self, piece: &[u8]) -> Option<u32> {
        self.special
            .text_ids()
            .zip(&self.pieces)
            .find(|(_, known)| known.as_slice() == piece)
            .map(|(id, _)| id)
    }

    /// The text of `ids`, skipping special tokens. The bytes are joined first, so that characters
    /// split over tokens come out whole. The search has a stricter reading of its own, in
    /// `decoding::segments`, that knows where each segment ends.
    #[cfg(test)]
    pub fn text(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.piece(id)).copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// The id of every text piece, if they are all different and every byte is one. Empty pieces are
/// left out: multilingual models have one, where GPT-2's end token was.
fn encoder(
    pieces: &[Vec<u8>],
    special: SpecialTokens,
) -> Result<HashMap<Vec<u8>, u32>, ModelError> {
    let mut ids = HashMap::new();
    ids.try_reserve(pieces.len())
        .map_err(|_| ModelError::Allocation)?;
    for (id, piece) in special.text_ids().zip(pieces) {
        if piece.is_empty() {
            if special.placeholder(id, piece) {
                continue;
            }
            return Err(ModelError::Vocabulary);
        }
        let mut key = Vec::new();
        key.try_reserve_exact(piece.len())
            .map_err(|_| ModelError::Allocation)?;
        key.extend_from_slice(piece);
        if ids.insert(key, id).is_some() {
            return Err(ModelError::Vocabulary);
        }
    }
    (0..=u8::MAX)
        .all(|byte| ids.contains_key(&[byte][..]))
        .then_some(ids)
        .ok_or(ModelError::Vocabulary)
}

/// Adds the tokens of one part of a text: its bytes, merged pair by pair, always the pair whose
/// joined bytes are the token with the lowest id, as in OpenAI's tokenizer.
fn merge(part: &[u8], ids: &HashMap<Vec<u8>, u32>, tokens: &mut Vec<u32>) {
    if let Some(&id) = ids.get(part) {
        tokens.push(id);
        return;
    }
    // Link surviving boundaries in both directions. Only neighbours of a merge
    // need new ranks. Original byte offsets break ties leftmost first.
    let mut next: Vec<_> = (1..=part.len()).collect();
    let mut previous: Vec<_> = (0..part.len()).map(|i| i.saturating_sub(1)).collect();
    let candidate = |start: usize, next: &[usize]| {
        let end = *next.get(next[start])?;
        ids.get(&part[start..end])
            .map(|&id| Reverse((id, start, end)))
    };
    let mut pairs: BinaryHeap<_> = (0..part.len())
        .filter_map(|i| candidate(i, &next))
        .collect();
    while let Some(Reverse((_, start, end))) = pairs.pop() {
        let middle = next[start];
        // A neighbour may have absorbed either half since this pair was queued.
        if middle == start || next.get(middle) != Some(&end) {
            continue;
        }
        next[middle] = middle;
        next[start] = end;
        if end < part.len() {
            previous[end] = start;
        }
        if start > 0 {
            pairs.extend(candidate(previous[start], &next));
        }
        pairs.extend(candidate(start, &next));
    }
    let mut start = 0;
    while start < part.len() {
        let end = next[start];
        tokens.push(ids[&part[start..end]]);
        start = end;
    }
}

/// What a character is to GPT-2's split.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Class {
    Letter,
    Number,
    Blank,
    Other,
}

fn class(c: char) -> Class {
    // Letter numbers also satisfy Alphabetic. GPT-2 groups them with digits.
    if c.is_numeric() {
        Class::Number
    } else if c.is_alphabetic() {
        Class::Letter
    } else if c.is_whitespace() {
        Class::Blank
    } else {
        Class::Other
    }
}

/// Approximate GPT-2's split, see
/// `THIRD-PARTY-NOTICES.md`:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
fn split(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let at = |i: usize| chars.get(i).map_or(text.len(), |&(byte, _)| byte);
    let mut parts = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let start = i;
        let c = chars[i].1;
        if c == '\'' {
            let rest = &text[at(i + 1)..];
            let suffix = ["s", "t", "re", "ve", "m", "ll", "d"]
                .into_iter()
                .find(|s| rest.starts_with(s));
            if let Some(suffix) = suffix {
                i += 1 + suffix.len();
                parts.push(&text[at(start)..at(i)]);
                continue;
            }
        }
        // A space joins the word, number or other characters that follow it.
        let first = if c == ' ' {
            chars.get(i + 1).map(|&(_, next)| class(next))
        } else {
            Some(class(c))
        };
        match first {
            Some(kind @ (Class::Letter | Class::Number | Class::Other)) => {
                i += usize::from(c == ' ') + 1;
                while i < chars.len() && class(chars[i].1) == kind {
                    i += 1;
                }
            }
            _ => {
                while i < chars.len() && class(chars[i].1) == Class::Blank {
                    i += 1;
                }
                // Leave the last blank to what follows, unless it is alone.
                if i < chars.len() && i - start > 1 {
                    i -= 1;
                }
            }
        }
        parts.push(&text[at(start)..at(i)]);
    }
    parts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_is_split_at_prompt_boundaries() {
        let cases: [(&str, &[&str]); 8] = [
            (" A\u{2160}B", &[" A", "\u{2160}", "B"]),
            ("A\u{05b0}B", &["A\u{05b0}B"]),
            (
                " Horpestad, Pollestad.",
                &[" Horpestad", ",", " Pollestad", "."],
            ),
            ("Det er'ke 12 kr", &["Det", " er", "'", "ke", " 12", " kr"]),
            (
                "it's  two\n\nlines ",
                &["it", "'s", " ", " two", "\n", "\n", "lines", " "],
            ),
            ("Jæren  ", &["Jæren", "  "]),
            ("<|endoftext|>", &["<|", "endoftext", "|>"]),
            ("a\tb", &["a", "\t", "b"]),
        ];
        for (text, parts) in cases {
            assert_eq!(split(text), parts, "{text:?}");
        }
    }

    #[test]
    fn merges_go_by_the_lowest_id() {
        let mut pieces: Vec<Vec<u8>> = (0..=u8::MAX).map(|b| vec![b]).collect();
        // "ab" ranks before "bc", so "abc" is "ab" + "c" even though "bc" exists.
        pieces.extend([b"ab".to_vec(), b"bc".to_vec(), b" ab".to_vec()]);
        let special = SpecialTokens {
            end_of_text: 259,
            ..SPECIAL
        };
        let vocab = Vocab::new(pieces, special).expect("it can encode");
        let encode = |text| vocab.encode(text);
        assert_eq!(encode("abc"), [256, u32::from(b'c')]);
        assert_eq!(encode("xbc"), [u32::from(b'x'), 257]);
        assert_eq!(encode(" abc"), [258, u32::from(b'c')]);
        assert_eq!(vocab.text(&encode(" æ, bc!")), " æ, bc!");
    }

    #[test]
    fn repeated_pairs_merge_leftmost_and_discard_stale_neighbours() {
        let mut pieces: Vec<Vec<u8>> = (0..=u8::MAX).map(|b| vec![b]).collect();
        pieces.extend([b"aa".to_vec(), b"aaaa".to_vec(), b"baaaa".to_vec()]);
        let special = SpecialTokens {
            end_of_text: 259,
            ..SPECIAL
        };
        let vocab = Vocab::new(pieces, special).expect("it can encode");
        assert_eq!(vocab.encode("baaaaaaa"), [258, 256, 97]);
        for (text, fewest) in [("", 0), ("baaaa", 1), ("baaaab", 2), ("baaaaaaa", 2)] {
            assert_eq!(vocab.fewest_tokens(text), fewest);
            assert!(vocab.encode(text).len() >= fewest);
        }
        assert_eq!(vocab.encode(&"a".repeat(65_536)), vec![257; 16_384]);
    }

    #[test]
    fn the_multilingual_placeholder_is_never_a_word() {
        let special = SpecialTokens::for_vocab_size(51_865).expect("multilingual");
        let mut pieces: Vec<_> = (0..special.end_of_text)
            .map(|id| id.to_le_bytes().to_vec())
            .collect();
        for byte in 0..=u8::MAX {
            pieces[usize::from(byte)] = vec![byte];
        }
        pieces[50_256].clear();
        let vocab = Vocab::new(pieces, special).expect("legacy placeholder");
        for enabled in [false, true] {
            assert!(vocab.suppressed(enabled).binary_search(&50_256).is_ok());
        }
    }

    #[test]
    fn only_pieces_that_can_encode_any_text_are_a_vocabulary() {
        let bytes: Vec<Vec<u8>> = (0..=u8::MAX).map(|b| vec![b]).collect();
        let accepts = |pieces: &[Vec<u8>]| {
            let special = SpecialTokens {
                end_of_text: 258,
                ..SPECIAL
            };
            match Vocab::new(pieces.to_vec(), special) {
                Ok(_) => true,
                Err(ModelError::Vocabulary) => false,
                Err(other) => panic!("the wrong error: {other}"),
            }
        };
        assert!(accepts(&bytes));
        // Only special tokens here can have empty names.
        let more =
            |a: &[u8], b: &[u8], c: &[u8]| [&bytes[..], &[a.into(), b.into(), c.into()]].concat();
        assert!(!accepts(&more(b"ab", b"", b"a")));
        assert!(accepts(&more(b"ab", b"cd", b"")));
        assert!(!accepts(&more(b"ab", b"ab", b"")));
        // A missing byte leaves nothing to fall back on.
        let mut missing = bytes.clone();
        missing[7] = b"qq".to_vec();
        assert!(!accepts(&missing));
    }

    const SPECIAL: SpecialTokens = SpecialTokens {
        end_of_text: 4,
        start_of_transcript: 5,
        languages: 30,
        transcribe: 37,
        previous_text: 39,
        no_speech: 40,
        no_timestamps: 41,
        timestamp_begin: 42,
    };

    #[test]
    fn text_joins_split_characters_and_skips_special_tokens() {
        let pieces = [&b" r"[..], b"\xc3", b"\xb8", b"st", b"<|endoftext|>"];
        let vocab = Vocab::scripted(pieces.map(<[u8]>::to_vec).to_vec(), SPECIAL);
        assert_eq!(vocab.text(&[0, 1, 2, 3, 4, 45]), " røst");
        assert_eq!(vocab.find(b"st"), Some(3));
        assert_eq!(vocab.find(b"<|endoftext|>"), None);
        assert_eq!(vocab.piece(1000), b"");
    }

    #[test]
    fn special_tokens_follow_from_the_vocabulary_size() {
        let ids = |vocab| {
            let special = SpecialTokens::for_vocab_size(vocab).expect("a Whisper size");
            assert_eq!(special.classify(special.end_of_text - 1), Token::Text);
            assert_eq!(special.classify(special.end_of_text), Token::EndOfText);
            assert_eq!(special.classify(special.no_timestamps), Token::Other);
            assert_eq!(
                special.classify(special.timestamp_begin),
                Token::Timestamp(Positions::new(0))
            );
            assert_eq!(
                special.classify(special.timestamp_begin + 1500),
                Token::Timestamp(Positions::new(1500))
            );
            // Timestamps from 0 to 30 s in steps of 20 ms fill the rest.
            assert_eq!(special.timestamp_begin as usize + 1501, vocab);
            [
                special.end_of_text,
                special.start_of_transcript,
                special.languages,
                special.transcribe,
                special.previous_text,
                special.no_speech,
                special.no_timestamps,
                special.timestamp_begin,
            ]
        };
        assert_eq!(
            ids(51_864),
            [50_256, 50_257, 0, 50_358, 50_360, 50_361, 50_362, 50_363]
        );
        assert_eq!(
            ids(51_865),
            [50_257, 50_258, 99, 50_359, 50_361, 50_362, 50_363, 50_364]
        );
        assert_eq!(
            ids(51_866),
            [50_257, 50_258, 100, 50_360, 50_362, 50_363, 50_364, 50_365]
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
