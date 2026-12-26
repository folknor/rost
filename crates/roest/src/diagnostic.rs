//! Rendering errors and names supplied by files and devices.

use std::error::Error;
use std::fmt;
use std::path::Path;

/// Plain display of each link, outermost first, including typed sources.
pub fn chain<'a>(error: &'a dyn Error) -> impl fmt::Display + 'a {
    fmt::from_fn(move |f| {
        write!(f, "{error}")?;
        sources(error, f)
    })
}

pub(crate) fn sources(error: &dyn Error, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let mut next = error.source();
    while let Some(cause) = next {
        write!(f, ": {cause}")?;
        next = cause.source();
    }
    Ok(())
}

/// Keep at most 256 characters of a foreign name and escape what would break
/// the line or change the direction of the text. Quotes and the like stay as
/// they are, so that a name can be copied from the message.
pub fn name(text: &str) -> String {
    let mut chars = text.chars();
    let mut out = String::new();
    for c in chars.by_ref().take(256) {
        if c.is_control() {
            out.extend(c.escape_debug());
        } else if matches!(c, '\u{2028}'..='\u{202e}' | '\u{2066}'..='\u{2069}') {
            out.extend(c.escape_unicode());
        } else {
            out.push(c);
        }
    }
    if chars.next().is_some() {
        out.push_str("...");
    }
    out
}

/// A path for one line of a diagnostic.
pub fn path(file: &Path) -> String {
    name(&file.to_string_lossy())
}

#[cfg(any(feature = "wav", feature = "vad"))]
pub(crate) fn file(
    f: &mut fmt::Formatter<'_>,
    file: &Path,
    cause: &(dyn Error + 'static),
) -> fmt::Result {
    let action = if cause.is::<std::io::Error>() {
        "read"
    } else {
        "use"
    };
    write!(f, "cannot {action} {}", path(file))?;
    if f.alternate() {
        write!(f, ": {}", chain(cause))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_short_and_stay_on_one_line() {
        assert_eq!(name("ø\n\r\t"), "ø\\n\\r\\t");
        assert_eq!(name("a\u{202e}b\u{2028}"), "a\\u{202e}b\\u{2028}");
        assert_eq!(name("Ola's \"mic\""), "Ola's \"mic\"");
        assert_eq!(name(&"x".repeat(257)), format!("{}...", "x".repeat(256)));
    }
}
