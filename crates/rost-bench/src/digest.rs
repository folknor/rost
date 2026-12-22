use std::fmt;

/// A 64-bit FNV-1a hash: enough to see that two results differ, and the same in every build.
/// Written as 16 lowercase hexadecimal digits, and read only in that form.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Deserialize)]
#[serde(try_from = "String")]
pub struct Digest(u64);

impl Digest {
    pub fn of(bytes: impl IntoIterator<Item = u8>) -> Self {
        Self(roest::fnv1a(bytes))
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:016x}", self.0)
    }
}

impl serde::Serialize for Digest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl TryFrom<String> for Digest {
    type Error = String;

    fn try_from(text: String) -> Result<Self, String> {
        // The parser would also take uppercase, a sign and fewer digits.
        let digits =
            text.len() == 16 && text.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'));
        u64::from_str_radix(&text, 16)
            .ok()
            .filter(|_| digits)
            .map(Self)
            .ok_or_else(|| {
                format!("expected a digest of 16 lowercase hexadecimal digits, got {text:?}")
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_published_values() {
        for (bytes, expected) in [
            (&b""[..], "cbf29ce484222325"),
            (b"a", "af63dc4c8601ec8c"),
            (b"foobar", "85944171f73967e8"),
        ] {
            assert_eq!(Digest::of(bytes.iter().copied()).to_string(), expected);
        }
    }

    #[test]
    fn json_has_the_one_spelling_and_takes_no_other() {
        let json = r#""000000000000ab01""#;
        assert_eq!(
            serde_json::from_str::<Digest>(json).ok(),
            Some(Digest(0xab01))
        );
        assert_eq!(
            serde_json::to_string(&Digest(0xab01)).ok().as_deref(),
            Some(json)
        );
        for other in [
            r#""000000000000AB01""#,
            r#""ab01""#,
            r#""+00000000000ab01""#,
            r#"" 00000000000ab01""#,
            r#""0000000000000ab01""#,
            r#""00000000000000g1""#,
            "43777",
        ] {
            assert!(serde_json::from_str::<Digest>(other).is_err(), "{other}");
        }
    }
}
