use std::fmt;
use std::str::FromStr;

use crate::error::{Error, Result};

/// Whisper's languages in the order of their tokens. Models have the first 99 or all 100. The list is
/// OpenAI's, see `THIRD-PARTY-NOTICES.md`.
const CODES: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it",
    "id", "hi", "fi", "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur",
    "hr", "bg", "lt", "la", "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk", "sq", "sw", "gl", "mr", "pa", "si",
    "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo",
    "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// A language Whisper can be told to transcribe. An unknown code is an error, never a default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Language(u8);

impl Language {
    pub const ENGLISH: Self = Self(0);
    /// Norwegian, which for nb-whisper means written Bokmål.
    pub const NORWEGIAN: Self = Self(29);
    pub const NYNORSK: Self = Self(83);

    /// From Whisper's code, such as `no`.
    pub fn from_code(code: &str) -> Result<Self> {
        (0u8..)
            .zip(CODES)
            .find(|&(_, known)| known == code)
            .map(|(index, _)| Self(index))
            .ok_or_else(|| Error::UnknownLanguage(code.to_owned()))
    }

    pub fn code(self) -> &'static str {
        CODES[usize::from(self.0)]
    }

    /// The position of the language's token among the language tokens.
    pub(crate) fn index(self) -> u32 {
        u32::from(self.0)
    }
}

impl FromStr for Language {
    type Err = Error;

    fn from_str(code: &str) -> Result<Self> {
        Self::from_code(code)
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_languages_have_their_codes() {
        assert_eq!(Language::ENGLISH.code(), "en");
        assert_eq!(Language::NORWEGIAN.code(), "no");
        assert_eq!(Language::NYNORSK.code(), "nn");
    }

    #[test]
    fn codes_round_trip_and_unknown_ones_fail() {
        for (index, code) in (0u32..).zip(CODES) {
            let language = Language::from_code(code).expect("a listed code");
            assert_eq!((language.index(), language.code()), (index, code));
        }
        assert!(matches!(
            Language::from_code("nb"),
            Err(Error::UnknownLanguage(_))
        ));
    }
}
