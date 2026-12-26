use std::fmt;
use std::path::{Component, Path, PathBuf};

use anyhow::{Context, Result, ensure};
use roest_whisper::Language;
use serde::{Deserialize, Deserializer, de::Error as _};

use crate::digest::Digest;
use crate::wav;

/// Two bytes a sample, for as many as the WAV reader takes, and room for the chunks around them.
const MAX_CLIP_BYTES: usize = (256 << 20) + (1 << 20);
/// Far above any key: a text and a few forms for each clip.
const MAX_KEY_BYTES: usize = 16 << 20;

/// What a folder's fasit.json says was spoken.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Key {
    #[serde(deserialize_with = "language")]
    pub language: Language,
    // We size the corpus ourselves. Keeping clips and joins in memory across
    // models and prompts costs little on our runs and avoids repeated reads.
    pub clips: Vec<Clip>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Clip {
    pub file: FileName,
    /// Of the complete WAV file. bench.toml pins some of the same files, but score reads
    /// any folder.
    pub digest: Digest,
    pub text: String,
    pub accept: Vec<Accept>,
    pub ignore: Vec<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Accept {
    pub span: String,
    pub forms: Vec<String>,
}

/// The name of a file beside fasit.json, never a path to somewhere else.
#[derive(Debug, Deserialize)]
#[serde(try_from = "PathBuf")]
pub struct FileName(PathBuf);

impl TryFrom<PathBuf> for FileName {
    type Error = String;

    fn try_from(name: PathBuf) -> Result<Self, String> {
        // The components leave out a slash or a dot at the end, so compare with the whole.
        let mut components = name.components();
        match (components.next(), components.next()) {
            (Some(Component::Normal(only)), None) if only == name.as_os_str() => Ok(Self(name)),
            _ => Err(format!("expected a bare file name, got {}", name.display())),
        }
    }
}

impl fmt::Display for FileName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.display().fmt(f)
    }
}

fn language<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Language, D::Error> {
    String::deserialize(deserializer)?
        .parse()
        .map_err(D::Error::custom)
}

pub fn load_clip(folder: &Path, clip: &Clip) -> Result<Vec<f32>> {
    let path = folder.join(&clip.file.0);
    let bytes = roest::input::read(&path, MAX_CLIP_BYTES)
        .with_context(|| format!("cannot read {}", path.display()))?;
    let actual = Digest::of(bytes.iter().copied());
    ensure!(
        actual == clip.digest,
        "digest mismatch for {}: expected {}, got {actual}",
        clip.file,
        clip.digest
    );
    wav::parse(&bytes).with_context(|| format!("cannot use {}", path.display()))
}

pub fn load(folder: &Path) -> Result<Key> {
    let path = folder.join("fasit.json");
    let bytes = roest::input::read(&path, MAX_KEY_BYTES)
        .with_context(|| format!("cannot read {}", path.display()))?;
    serde_json::from_slice(&bytes).with_context(|| format!("cannot parse {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_committed_clips_match_their_key() {
        let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../brokkr.d/speech");
        let key = load(&folder).expect("the key");
        assert_eq!(key.language, Language::NORWEGIAN);
        for clip in &key.clips {
            load_clip(&folder, clip).expect("the clip");
        }
    }

    #[test]
    fn only_a_bare_file_name_and_a_known_language_are_read() {
        let name = |name: &str| FileName::try_from(PathBuf::from(name));
        assert_eq!(name("a clip.wav").expect("bare").to_string(), "a clip.wav");
        for path in [
            "", ".", "..", "/a.wav", "../a.wav", "b/a.wav", "./a.wav", "a.wav/", "a.wav/.",
        ] {
            assert!(name(path).is_err(), "{path}");
        }
        assert!(serde_json::from_str::<Key>(r#"{"language":"nn","clips":[]}"#).is_ok());
        assert!(serde_json::from_str::<Key>(r#"{"language":"nb","clips":[]}"#).is_err());
    }
}
